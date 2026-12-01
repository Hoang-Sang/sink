"""CPU verification suite for entity_sink_af (Paper 2 v2.1)."""

from __future__ import annotations

import ast
import json
import re
import sys
import types
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from entity_sink.af_patch import EntitySinkRunner, _unwrap_wan_model
from entity_sink.config import EntitySinkConfig
from entity_sink.entity_bank import EntityBank
from entity_sink.rope_ragged import (
    apply_ragged_3d_rope,
    make_contiguous_frame_rope_indices,
    make_trimmed_local_rope_indices,
)
from entity_sink.text_entities import (
    align_spans_to_umt5_tokens,
    allocate_bounded_quotas,
    clean_prompt,
    compute_entity_lexical_persistence,
    compute_token_birth_weights,
    detect_coreference_and_presence,
    extract_noun_chunks,
)


def _reference_wan_causal_rope_apply(x: torch.Tensor, grid_sizes: torch.Tensor, freqs: torch.Tensor, start_frame: int = 0) -> torch.Tensor:
    """Exact copy of `Anchor-Forcing/wan/modules/causal_model.py::causal_rope_apply`."""
    n, c = x.size(2), x.size(3) // 2
    freqs_split = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs_split[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs_split[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs_split[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(seq_len, 1, -1)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output).type_as(x)


def _make_wan_freqs(max_seq_len: int = 1024, head_dim: int = 128) -> torch.Tensor:
    dim = head_dim // 2
    t_dim = dim - 2 * (dim // 3)
    h_dim = dim // 3
    w_dim = dim // 3

    def _p(d):
        f = torch.outer(
            torch.arange(max_seq_len, dtype=torch.float64),
            1.0 / torch.pow(10000.0, torch.arange(0, 2 * d, 2, dtype=torch.float64) / (2 * d)),
        )
        return torch.polar(torch.ones_like(f), f)

    return torch.cat([_p(t_dim), _p(h_dim), _p(w_dim)], dim=1)


class _MockTokenizerCommon:
    def __init__(self, is_fast: bool):
        self.is_fast = is_fast

    def _split_words(self, text: str):
        return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", text)]

    def __call__(self, texts, return_offsets_mapping=False, add_special_tokens=True, truncation=True, max_length=512, return_mask=False):
        if isinstance(texts, str):
            texts = [texts]
        words = self._split_words(texts[0])
        ids = list(range(10, 10 + len(words)))
        offsets = [(s, e) for _, s, e in words]
        self._last_tokens = ["\u2581" + w for w, _, _ in words]
        if add_special_tokens:
            ids.append(1)  # </s>
            offsets.append((0, 0))
            self._last_tokens.append("</s>")
        if return_mask:
            mask = torch.ones((1, len(ids)), dtype=torch.long)
            return torch.tensor([ids], dtype=torch.long), mask
        out = {"input_ids": [ids]}
        if return_offsets_mapping:
            if not self.is_fast:
                raise NotImplementedError("Slow tokenizer does not support offsets_mapping")
            out["offset_mapping"] = [offsets]
        return types.SimpleNamespace(
            input_ids=torch.tensor([ids], dtype=torch.long),
            attention_mask=torch.ones((1, len(ids)), dtype=torch.long),
            **{"__getitem__": lambda self_ns, k: out[k]},
        ) if False else out

    def convert_ids_to_tokens(self, ids):
        return self._last_tokens[: len(ids)]


class _MockTokenizerWrapper:
    def __init__(self, is_fast: bool = True):
        self.tokenizer = _MockTokenizerCommon(is_fast=is_fast)

    def __call__(self, texts, return_mask=True, add_special_tokens=True):
        if isinstance(texts, str):
            texts = [texts]
        cleaned = clean_prompt(texts[0])
        words = cleaned.split()
        ids = torch.arange(10, 10 + len(words) + 1, dtype=torch.long).unsqueeze(0)
        mask = torch.ones_like(ids)
        return (ids, mask) if return_mask else ids


class TestRagged3DRoPE(unittest.TestCase):
    def test_exact_parity_with_anchor_forcing_causal_rope(self):
        torch.manual_seed(42)
        freqs = _make_wan_freqs()
        grid = torch.tensor([[3, 30, 52]], dtype=torch.long)
        x = torch.randn(1, 3 * 1560, 12, 128, dtype=torch.bfloat16)

        ref = _reference_wan_causal_rope_apply(x, grid, freqs, start_frame=12)
        t_idx, s_idx = make_contiguous_frame_rope_indices(3, 12, 1560, x.device)
        got = apply_ragged_3d_rope(x, t_idx, s_idx, freqs, grid_w=52)

        max_diff = float((ref.float() - got.float()).abs().max().item())
        self.assertLess(max_diff, 1e-6)

    def test_ragged_subset_matches_full_frame_coords(self):
        torch.manual_seed(7)
        freqs = _make_wan_freqs()
        grid = torch.tensor([[1, 30, 52]], dtype=torch.long)
        full_frame = torch.randn(1, 1560, 12, 128, dtype=torch.float32)

        ref_full_t5 = _reference_wan_causal_rope_apply(full_frame, grid, freqs, start_frame=5)
        subset_idx = torch.tensor([0, 51, 52, 777, 1559], dtype=torch.long)
        t_rag = torch.full((subset_idx.numel(),), 5, dtype=torch.long)
        got_rag = apply_ragged_3d_rope(full_frame[:, subset_idx], t_rag, subset_idx, freqs, grid_w=52)

        max_diff = float((ref_full_t5[:, subset_idx] - got_rag).abs().max().item())
        self.assertLess(max_diff, 1e-6)

    def test_trimmed_local_window_partial_oldest_frame(self):
        # Steady state: K_local normally spans [12..20] (9 * 1560 = 14040 tokens).
        # After carving 300 tokens for K_entity^act, local keeps newest 13740 tokens.
        num_tokens = 9 * 1560 - 300
        t_idx, s_idx = make_trimmed_local_rope_indices(
            num_tokens=num_tokens,
            end_frame_exclusive=21,
            frame_seqlen=1560,
            device=torch.device("cpu"),
            min_temporal_frame=3,
        )
        self.assertEqual(int(t_idx[0].item()), 12)
        self.assertEqual(int(s_idx[0].item()), 300)
        self.assertEqual(int(t_idx[-1].item()), 20)
        self.assertEqual(int(s_idx[-1].item()), 1559)
        self.assertEqual(int((t_idx == 12).sum().item()), 1260)


class TestTextAndRouting(unittest.TestCase):
    def test_clean_and_fast_vs_slow_alignment_match(self):
        raw = "  A &amp;   dancing   woman   walks beside   a young   man.  "
        cleaned = clean_prompt(raw)
        self.assertEqual(cleaned, "A & dancing woman walks beside a young man.")

        spans = extract_noun_chunks(cleaned, EntitySinkConfig().boilerplate_nouns)
        fast_map = align_spans_to_umt5_tokens(cleaned, spans, _MockTokenizerWrapper(is_fast=True))
        slow_map = align_spans_to_umt5_tokens(cleaned, spans, _MockTokenizerWrapper(is_fast=False))
        self.assertEqual(fast_map, slow_map)
        self.assertGreater(len(fast_map), 0)
        # Ensure special EOS token index (last token = len(words)) is excluded
        eos_idx = len(cleaned.split())
        for idxs in fast_map.values():
            self.assertNotIn(eos_idx, idxs)

    def test_birth_dormant_reentry_and_mental_guard(self):
        # P1 embedding has dim-0..1 active; P2 introduces entity B orthogonal along dim-2;
        # P3 has C along dim-3 (entity B is dormant); P4 calls "the couple" (coreference recall!).
        d = 16
        e1 = torch.zeros(4, d)
        e1[:, 0] = 1.0

        e2 = torch.zeros(5, d)
        e2[:2, 0] = 1.0  # repeated from P1
        e2[2:4, 2] = 1.0  # newborn Dancing Woman

        bw = compute_token_birth_weights(e2, 4, [(e1, 4)], w_lo=0.15, w_hi=0.65)
        self.assertAlmostEqual(float(bw[0].item()), 0.0, places=4)
        self.assertAlmostEqual(float(bw[2].item()), 1.0, places=4)

        # P3: unrelated child only
        e3 = torch.zeros(4, d)
        e3[:, 3] = 1.0
        lex_p3 = compute_entity_lexical_persistence(e2[2:4], e3)
        cor_p3, shot_p3 = detect_coreference_and_presence("dancing woman", "woman", "A little child walks alone along the riverbank.", prev_was_active=True)
        self.assertEqual(lex_p3, 0.0)
        self.assertEqual(cor_p3, 0.0)
        self.assertTrue(shot_p3)

        # P4: collective noun coreference recall
        cor_p4, shot_p4 = detect_coreference_and_presence("dancing woman", "woman", "The child joins the couple and sings with them.", prev_was_active=False, w_coref=0.85)
        self.assertAlmostEqual(cor_p4, 0.85, places=5)
        self.assertTrue(shot_p4)

        # Mental off-screen reference guard
        cor_m, shot_m = detect_coreference_and_presence("violinist", "violinist", "The child walks alone, thinking about the violinist.", prev_was_active=True)
        self.assertGreater(cor_m, 0.0)
        self.assertFalse(shot_m)

    def test_bounded_quota_and_lru(self):
        # Capacity cap: b_ent=1560, m_min=400 -> max_keep = 3 (4th demoted)
        alloc, demoted = allocate_bounded_quotas(
            shot_entity_ids=[1, 2, 3, 4],
            relevance_scores={1: 0.9, 2: 0.8, 3: 0.7, 4: 0.2},
            last_active_segment={1: 2, 2: 1, 3: 0, 4: 0},
            b_ent=1560,
            m_min=400,
            m_max=600,
        )
        self.assertEqual(demoted, [4])
        self.assertLessEqual(sum(alloc.values()), 1560)
        self.assertTrue(all(400 <= v <= 600 for v in alloc.values()))

        # Zero-relevance fallback
        alloc0, dem0 = allocate_bounded_quotas([1, 2], {1: 0.0, 2: 0.0}, {1: 0, 2: 0}, 1560, 150, 600)
        self.assertEqual(alloc0, {})
        self.assertEqual(set(dem0), {1, 2})

        # LRU eviction check via EntityBank
        cfg = EntitySinkConfig(b_ent=600, b_dorm=400, k_max_dormant=2, m_min=150, m_max=200)
        bank = EntityBank(cfg, num_blocks=2)
        from entity_sink.entity_bank import EntityRecord
        for eid, seg in [(1, 1), (2, 2), (3, 3)]:
            bank.entities[eid] = EntityRecord(
                entity_id=eid,
                name=f"ent{eid}",
                head=f"ent{eid}",
                birth_segment=seg,
                token_embeds=torch.randn(1, 8),
                spatial_idx=torch.arange(200, dtype=torch.int16),
                k_blocks={0: torch.randn(1, 200, 12, 128), 1: torch.randn(1, 200, 12, 128)},
                v_blocks={0: torch.randn(1, 200, 12, 128), 1: torch.randn(1, 200, 12, 128)},
                last_active_segment=seg,
                status="dormant",
            )
        bank._route_entities_for_prompt(4, "An unrelated empty hillside.", torch.randn(3, 8))
        # Entity 1 was oldest (seg 1) and 200*3=600 > b_dorm=400 -> entity 1 must be LRU-evicted
        self.assertEqual(bank.entities[1].status, "evicted")
        self.assertEqual(bank.entities[2].status, "dormant")
        self.assertEqual(bank.entities[3].status, "dormant")
        self.assertLessEqual(bank.telemetry["max_dormant_tokens"], cfg.b_dorm)


class TestMockEndToEndPatch(unittest.TestCase):
    def test_streaming_argmax_peft_unwrap_iso_budget_and_p1_integrity(self):
        # Build tiny geometry matching Wan aspect structure: frame_seqlen = 24 (4x6), sink=3, local_attn_size=12 => c_max=288
        cfg = EntitySinkConfig(
            c_max=288,
            frame_seqlen=24,
            grid_h=4,
            grid_w=6,
            sink_frames=3,
            local_attn_size=12,
            b_ent=24,
            b_dorm=72,
            k_max_dormant=4,
            m_min=6,
            m_max=10,
            m_default=8,
            probe_layers=(0, 1),
            probe_step_idx=2,
            use_p1_sink_masking=True,
            disable_recache_after_switch=True,
        )

        # Deterministic keyword embeddings so tokens in different prompts have orthogonal embeddings unless shared
        vocab_dirs = {
            "violinist": 0, "violin": 0, "river": 1,
            "woman": 2, "dancing": 2,
            "child": 3, "riverbank": 1,
        }

        class _DetTextEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.tokenizer = _MockTokenizerWrapper(is_fast=True)

            def forward(self, text_prompts):
                cleaned = clean_prompt(text_prompts[0])
                words = cleaned.split()
                emb = torch.zeros(1, 32, 32, dtype=torch.float32)
                for idx, w in enumerate(words):
                    wl = w.strip(".,").lower()
                    dim = vocab_dirs.get(wl, 4 + (hash(wl) % 16))
                    emb[0, idx, dim] = 1.0
                return {"prompt_embeds": emb}

        class _MockCrossAttn(nn.Module):
            def __init__(self, dim=32, heads=2):
                super().__init__()
                self.num_heads = heads
                self.head_dim = dim // heads
                self.q = nn.Linear(dim, dim)
                self.k = nn.Linear(dim, dim)
                self.norm_q = nn.Identity()
                self.norm_k = nn.Identity()

            def forward(self, x, context, context_lens, crossattn_cache=None):
                return x * 0.0

        class _MockSelfAttn(nn.Module):
            def __init__(self, dim=32, heads=2):
                super().__init__()
                self.num_heads = heads
                self.head_dim = dim // heads
                self.sink_size = 3
                self.local_attn_size = 12
                self.max_attention_size = 288
                self.q = nn.Linear(dim, dim)
                self.k = nn.Linear(dim, dim)
                self.v = nn.Linear(dim, dim)
                self.o = nn.Linear(dim, dim)
                self.norm_q = nn.Identity()
                self.norm_k = nn.Identity()

            def forward(self, *a, **kw):
                raise RuntimeError("Should be patched")

        class _MockBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = _MockSelfAttn()
                self.cross_attn = _MockCrossAttn()

            def forward(self, x, grid_sizes, freqs, context, kv_cache, crossattn_cache, current_start):
                y, info = self.self_attn(
                    x, None, grid_sizes, freqs, None,
                    kv_cache=kv_cache, current_start=current_start, rope_enhance=True,
                )
                ca = self.cross_attn(x + y, context, None, crossattn_cache=crossattn_cache)
                return x + ca, info

        class _MockCausalModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([_MockBlock(), _MockBlock()])
                self.freqs = _make_wan_freqs(64, 16)
                self.local_attn_size = 12

            def forward(self, x, current_start, kv_cache, crossattn_cache, context):
                b, f, _, _, _ = x.shape
                grid = torch.tensor([[f, 4, 6]], dtype=torch.long)
                h = torch.randn(b, f * 24, 32)
                infos = []
                for bi, blk in enumerate(self.blocks):
                    h, inf = blk(h, grid, self.freqs, context, kv_cache[bi], crossattn_cache[bi], current_start)
                    infos.append((bi, inf))
                for bi, (cend, lend, uinfo) in infos:
                    c = kv_cache[bi]
                    if uinfo["action"] == "roll_and_insert":
                        st, nr, ne = uinfo["sink_tokens"], uinfo["num_rolled_tokens"], uinfo["num_evicted_tokens"]
                        c["k"][:, st:st + nr] = c["k"][:, st + ne:st + ne + nr].clone()
                        c["v"][:, st:st + nr] = c["v"][:, st + ne:st + ne + nr].clone()
                    ws, we = uinfo["write_start_index"], uinfo["write_end_index"]
                    c["k"][:, ws:we] = uinfo["new_k"]
                    c["v"][:, ws:we] = uinfo["new_v"]
                    c["global_end_index"].fill_(cend)
                    c["local_end_index"].fill_(lend)
                return h

        # Wrap inside a PEFT-like shell to test `_unwrap_wan_model`
        inner = _MockCausalModel()
        peft_shell = types.SimpleNamespace(base_model=types.SimpleNamespace(model=inner))
        self.assertIs(_unwrap_wan_model(peft_shell), inner)

        class _MockGenerator:
            def __init__(self):
                self.model = peft_shell

            def __call__(self, noisy_image_or_video, conditional_dict, timestep, kv_cache, crossattn_cache, current_start, **kw):
                out = inner(noisy_image_or_video, current_start, kv_cache, crossattn_cache, conditional_dict["prompt_embeds"])
                return out, noisy_image_or_video

        class _MockScheduler:
            def add_noise(self, x, n, t):
                return x

        class _MockVAE:
            def decode_to_pixel(self, lat, use_cache=False):
                return lat

        class _MockPipeline:
            def __init__(self):
                self.args = types.SimpleNamespace(
                    model_kwargs=types.SimpleNamespace(local_attn_size=12),
                    context_noise=0,
                )
                self.generator = _MockGenerator()
                self.text_encoder = _DetTextEncoder()
                self.vae = _MockVAE()
                self.scheduler = _MockScheduler()
                self.denoising_step_list = torch.tensor([1000, 750, 500, 250])
                self.num_frame_per_block = 3
                self.frame_seq_length = 24
                self.local_attn_size = 12
                self.kv_cache1 = None
                self.crossattn_cache = None

            def _initialize_kv_cache(self, batch_size, dtype, device, kv_cache_size_override):
                self.kv_cache1 = [
                    {
                        "k": torch.zeros(batch_size, kv_cache_size_override, 2, 16, dtype=dtype, device=device),
                        "v": torch.zeros(batch_size, kv_cache_size_override, 2, 16, dtype=dtype, device=device),
                        "global_end_index": torch.tensor([0]),
                        "local_end_index": torch.tensor([0]),
                    }
                    for _ in range(2)
                ]

            def _initialize_crossattn_cache(self, batch_size, dtype, device):
                self.crossattn_cache = [{"k": torch.zeros(1), "v": torch.zeros(1), "is_init": False} for _ in range(2)]

            def _set_all_modules_max_attention_size(self, val):
                pass

        def _mock_sdpa(q, k, v):
            return torch.zeros_like(q)

        pipe = _MockPipeline()
        runner = EntitySinkRunner(
            pipe, cfg, attn_fn=_mock_sdpa, causal_rope_fn=_reference_wan_causal_rope_apply
        )

        # 4 segments of 15 frames each (60 frames total > 12 cache -> exercises cache rolling & eviction!)
        prompts = [
            ["A young violinist plays violin by a river."],
            ["A dancing woman joins beside him."],
            ["A little child walks alone along the riverbank."],
            ["The child joins the couple together."],
        ]
        noise = torch.randn(1, 60, 4, 4, 6)
        _, telem = runner.generate_interactive(
            noise=noise,
            text_prompts_list=prompts,
            switch_frame_indices=[15, 30, 45],
        )

        # Assert strict iso-budget invariant on every single attention step
        self.assertLessEqual(telem["max_active_kv_tokens"], cfg.c_max)
        self.assertLessEqual(telem["max_dormant_tokens"], cfg.b_dorm)
        self.assertTrue(len(runner.bank.entities) >= 1)
        # Verify P2 woman was born pinned, went dormant in P3, and reactivated in P4!
        segs = telem["segments"]
        seg_p3 = [s for s in segs if s["segment"] == 2][0]
        seg_p4 = [s for s in segs if s["segment"] == 3][0]
        self.assertTrue(any("woman" in name for _, name in seg_p3["dormant_entities"]))
        self.assertTrue(any("woman" in name for _, name, _ in seg_p4["active_entities"]))

    def test_low_memory_cpu_t5_and_chunked_vae_decode(self):
        cfg = EntitySinkConfig(
            c_max=288, frame_seqlen=24, grid_h=4, grid_w=6,
            sink_frames=3, local_attn_size=12, b_ent=24, b_dorm=72,
            m_min=6, m_max=10, probe_layers=(0,), probe_step_idx=1,
            disable_recache_after_switch=True,
        )

        # Mock utils.memory to ensure move_model_to_device_with_memory_preservation is NEVER called for _keep_on_cpu=True
        move_calls = []
        mock_utils_mem = types.ModuleType("utils.memory")
        mock_utils_mem.gpu = torch.device("cpu")
        mock_utils_mem.get_cuda_free_memory_gb = lambda dev: 10.0
        mock_utils_mem.move_model_to_device_with_memory_preservation = lambda *a, **kw: move_calls.append(a)
        sys.modules["utils.memory"] = mock_utils_mem
        try:
            class _TinyEnc(nn.Module):
                def __init__(self):
                    super().__init__()
                    self._keep_on_cpu = True
                    self.tokenizer = _MockTokenizerWrapper(is_fast=True)
                def forward(self, text_prompts):
                    return {"prompt_embeds": torch.ones(1, 16, 16)}

            class _TinySA(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.num_heads, self.head_dim = 2, 8
                    self.sink_size, self.local_attn_size, self.max_attention_size = 3, 12, 288
                    self.q = nn.Linear(16, 16)
                    self.k = nn.Linear(16, 16)
                    self.v = nn.Linear(16, 16)
                    self.o = nn.Linear(16, 16)
                    self.norm_q = nn.Identity()
                    self.norm_k = nn.Identity()
                def forward(self, *a, **kw):
                    raise RuntimeError()

            class _TinyCA(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.num_heads, self.head_dim = 2, 8
                    self.q = nn.Linear(16, 16)
                    self.k = nn.Linear(16, 16)
                    self.norm_q = nn.Identity()
                    self.norm_k = nn.Identity()
                def forward(self, x, context, context_lens, crossattn_cache=None):
                    return x * 0.0

            class _TinyBlock(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.self_attn = _TinySA()
                    self.cross_attn = _TinyCA()
                def forward(self, x, grid, freqs, ctx, kv, ca, cs):
                    y, info = self.self_attn(x, None, grid, freqs, None, kv_cache=kv, current_start=cs, rope_enhance=True)
                    return x + self.cross_attn(x + y, ctx, None, crossattn_cache=ca), info

            class _TinyModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.blocks = nn.ModuleList([_TinyBlock()])
                    self.freqs = _make_wan_freqs(64, 8)
                    self.local_attn_size = 12
                def forward(self, x, current_start, kv_cache, crossattn_cache, context):
                    b, f, _, _, _ = x.shape
                    grid = torch.tensor([[f, 4, 6]], dtype=torch.long)
                    h = torch.randn(b, f * 24, 16)
                    h, (cend, lend, uinfo) = self.blocks[0](h, grid, self.freqs, context, kv_cache[0], crossattn_cache[0], current_start)
                    ws, we = uinfo["write_start_index"], uinfo["write_end_index"]
                    kv_cache[0]["k"][:, ws:we] = uinfo["new_k"]
                    kv_cache[0]["v"][:, ws:we] = uinfo["new_v"]
                    kv_cache[0]["global_end_index"].fill_(cend)
                    kv_cache[0]["local_end_index"].fill_(lend)
                    return h

            inner = _TinyModel()
            vae_calls = []

            class _TinyVAEModel:
                def __init__(self):
                    self.clear_count = 0
                def clear_cache(self):
                    self.clear_count += 1
                def cached_decode(self, *a, **kw):
                    pass

            class _TinyVAE:
                def __init__(self):
                    self.model = _TinyVAEModel()
                def to(self, *a, **kw):
                    return self
                def decode_to_pixel(self, lat, use_cache=False):
                    vae_calls.append((lat.shape[1], use_cache))
                    return lat

            class _TinyGen:
                def __init__(self):
                    self.model = inner
                def __call__(self, noisy_image_or_video, conditional_dict, timestep, kv_cache, crossattn_cache, current_start, **kw):
                    return (
                        inner(noisy_image_or_video, current_start, kv_cache, crossattn_cache, conditional_dict["prompt_embeds"]),
                        noisy_image_or_video,
                    )

            class _TinyPipe:
                def __init__(self):
                    self.args = types.SimpleNamespace(model_kwargs=types.SimpleNamespace(local_attn_size=12), context_noise=0)
                    self.generator = _TinyGen()
                    self.text_encoder = _TinyEnc()
                    self.vae = _TinyVAE()
                    self.scheduler = types.SimpleNamespace(add_noise=lambda x, n, t: x)
                    self.denoising_step_list = torch.tensor([1000, 500])
                    self.num_frame_per_block = 3
                    self.frame_seq_length = 24
                    self.local_attn_size = 12
                def _initialize_kv_cache(self, b, dtype, device, kv_cache_size_override):
                    self.kv_cache1 = [{
                        "k": torch.zeros(b, kv_cache_size_override, 2, 8, dtype=dtype, device=device),
                        "v": torch.zeros(b, kv_cache_size_override, 2, 8, dtype=dtype, device=device),
                        "global_end_index": torch.tensor([0]),
                        "local_end_index": torch.tensor([0]),
                    }]
                def _initialize_crossattn_cache(self, batch_size, dtype, device):
                    self.crossattn_cache = [{"k": torch.zeros(1), "v": torch.zeros(1), "is_init": False}]
                def _set_all_modules_max_attention_size(self, val):
                    pass

            pipe = _TinyPipe()
            runner = EntitySinkRunner(pipe, cfg, attn_fn=lambda q, k, v: torch.zeros_like(q), causal_rope_fn=_reference_wan_causal_rope_apply)
            video, _ = runner.generate_interactive(
                noise=torch.randn(1, 21, 4, 4, 6),
                text_prompts_list=[["A violinist plays."], ["A child enters."]],
                switch_frame_indices=[9],
                low_memory=True,
            )
            self.assertEqual(len(move_calls), 0)  # Never moves CPU-resident T5 to GPU
            self.assertIsNone(pipe.kv_cache1)    # Released before VAE decode
            self.assertEqual(pipe.vae.model.clear_count, 2)
            self.assertEqual(vae_calls, [(15, True), (6, True)])
            self.assertEqual(video.shape[1], 21)
        finally:
            sys.modules.pop("utils.memory", None)

    def test_fp16_dtype_preservation_through_patched_self_attn(self):
        from entity_sink.af_patch import patch_anchor_forcing_pipeline
        from entity_sink.loader import install_sdpa_dtype_safe_fallback

        # Simulate Anchor-Forcing/wan/modules/attention.py defaulting to bfloat16 on fp16 T4 input
        mock_attn_mod = types.ModuleType("wan.modules.attention")
        mock_attn_mod.FLASH_ATTN_2_AVAILABLE = False
        mock_attn_mod.FLASH_ATTN_3_AVAILABLE = False

        def _buggy_wan_attention(q, k, v, dtype=torch.bfloat16, **kw):
            return torch.zeros_like(q, dtype=dtype)

        mock_attn_mod.attention = _buggy_wan_attention
        mock_attn_mod.flash_attention = _buggy_wan_attention

        mock_wan_pkg = types.ModuleType("wan")
        mock_modules_pkg = types.ModuleType("wan.modules")
        mock_model_mod = types.ModuleType("wan.modules.model")
        mock_model_mod.flash_attention = _buggy_wan_attention

        saved = {k: sys.modules.get(k) for k in ("wan", "wan.modules", "wan.modules.attention", "wan.modules.model")}
        sys.modules["wan"] = mock_wan_pkg
        sys.modules["wan.modules"] = mock_modules_pkg
        sys.modules["wan.modules.attention"] = mock_attn_mod
        sys.modules["wan.modules.model"] = mock_model_mod
        try:
            class _HalfSA(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.num_heads, self.head_dim = 2, 8
                    self.sink_size, self.local_attn_size, self.max_attention_size = 3, 12, 288
                    self.q = nn.Linear(16, 16)
                    self.k = nn.Linear(16, 16)
                    self.v = nn.Linear(16, 16)
                    self.o = nn.Linear(16, 16)
                    self.norm_q = nn.Identity()
                    self.norm_k = nn.Identity()
                def forward(self, *a, **kw):
                    raise RuntimeError()

            class _HalfCA(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.num_heads, self.head_dim = 2, 8
                    self.q = nn.Linear(16, 16)
                    self.k = nn.Linear(16, 16)
                    self.norm_q = nn.Identity()
                    self.norm_k = nn.Identity()
                def forward(self, x, context, context_lens, crossattn_cache=None):
                    return mock_attn_mod.flash_attention(x.view(1, -1, 2, 8), context.view(1, -1, 2, 8), context.view(1, -1, 2, 8)).flatten(2)

            blk = types.SimpleNamespace(self_attn=_HalfSA().half(), cross_attn=_HalfCA().half())
            pipe = types.SimpleNamespace(generator=types.SimpleNamespace(model=types.SimpleNamespace(blocks=[blk])))
            cfg = EntitySinkConfig(c_max=288, frame_seqlen=24, grid_h=4, grid_w=6, sink_frames=3, local_attn_size=12, b_ent=24, b_dorm=72, m_min=6, m_max=10)

            # 1. Verify patch_anchor_forcing_pipeline preserves fp16 even before install_sdpa_dtype_safe_fallback
            patch_anchor_forcing_pipeline(pipe, cfg, causal_rope_fn=_reference_wan_causal_rope_apply)
            x_half = torch.randn(1, 72, 16, dtype=torch.float16)
            kv = {
                "k": torch.zeros(1, 288, 2, 8, dtype=torch.float16),
                "v": torch.zeros(1, 288, 2, 8, dtype=torch.float16),
                "global_end_index": torch.tensor([0]),
                "local_end_index": torch.tensor([0]),
            }
            out, _ = blk.self_attn(x_half, None, torch.tensor([[3, 4, 6]]), _make_wan_freqs(64, 8), None, kv_cache=kv, current_start=0)
            self.assertEqual(out.dtype, torch.float16)

            # 2. Verify install_sdpa_dtype_safe_fallback fixes flash_attention / attention too
            self.assertTrue(install_sdpa_dtype_safe_fallback(force_sdpa=True))
            ca_out = blk.cross_attn(x_half, torch.randn(1, 24, 16, dtype=torch.float16), None)
            self.assertEqual(ca_out.dtype, torch.float16)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class TestUnifiedRepoAndNotebooks(unittest.TestCase):
    def test_baseline_intact_structure(self):
        expected_baseline_files = [
            "configs/interactive_inference.yaml",
            "pipeline/interactive_causal_inference.py",
            "wan/modules/causal_model.py",
            "inference/interactive_inference.py",
            "utils/wan_wrapper.py",
            "train.py",
            "train.sh",
            "requirements.txt",
            "README_BASELINE.md",
        ]
        for rel in expected_baseline_files:
            self.assertTrue((ROOT / rel).exists(), msg=f"Missing baseline file: {rel}")
        self.assertTrue((ROOT / "entity_sink" / "configs" / "entity_sink_interactive.yaml").exists())
        self.assertTrue((ROOT / "entity_sink" / "run_interactive.py").exists())
        self.assertTrue((ROOT / "entity_sink" / "evaluate_interactive.py").exists())

    def _validate_notebook_common(self, nb_rel_path: str):
        nb_path = ROOT / nb_rel_path
        self.assertTrue(nb_path.exists(), msg=f"Missing notebook: {nb_path}")
        raw_text = nb_path.read_text(encoding="utf-8")
        self.assertNotIn("_EMBEDDED_ENTITY_SINK_B64", raw_text)
        nb = json.loads(raw_text)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 6)

        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")

        c0_src = "".join(code_cells[0]["source"])
        self.assertIn("https://github.com/Hoang-Sang/sink.git", c0_src)
        self.assertIn("REPO_BRANCH", c0_src)
        self.assertIn('"fetch"', c0_src)
        self.assertIn('"reset"', c0_src)
        self.assertIn('"--hard"', c0_src)
        self.assertNotIn("vivoCameraResearch/Anchor-Forcing", c0_src)

        c1_src = "".join(code_cells[1]["source"])
        self.assertIn("install_sdpa_dtype_safe_fallback", c1_src)

        c2_src = "".join(code_cells[2]["source"])
        self.assertIn("load_anchor_forcing_pipeline", c2_src)
        self.assertIn("EntitySinkRunner", c2_src)
        self.assertNotIn("run_baseline_interactive", c2_src)

        c3_src = "".join(code_cells[3]["source"])
        self.assertIn("START_IDX = 0", c3_src)
        self.assertIn("END_IDX = 5", c3_src)
        self.assertIn("runner.generate_interactive", c3_src)
        self.assertNotIn("run_baseline_interactive", c3_src)
        self.assertNotIn("pipeline.inference(", c3_src)

        c5_src = "".join(code_cells[5]["source"])
        self.assertIn("evaluate_interactive_directory", c5_src)
        return ["".join(c["source"]) for c in code_cells]

    def test_molab_notebook_integrity(self):
        cells = self._validate_notebook_common("entity_sink/notebooks/molab_5samples.ipynb")
        self.assertIn("find_molab_sandbox_dir", cells[2])
        self.assertIn("notebook.py", cells[2])
        self.assertIn("_mo.download", cells[4])
        self.assertIn("Download Any Individual Video", cells[4])
        self.assertIn("interactive_5_videos_", cells[5])
        self.assertIn("Download Individual MP4 Videos", cells[5])

        # Marimo single-assignment DAG & private-variable checks
        public_defs = {}
        for idx, src in enumerate(cells):
            tree = ast.parse(src)
            cell_public_defs = set()
            cell_all_defs = set()
            cell_loads = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for a in node.names:
                        n = a.asname or a.name.split(".")[0]
                        cell_all_defs.add(n)
                        if not n.startswith("_"):
                            cell_public_defs.add(n)
                elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    cell_all_defs.add(node.name)
                    if not node.name.startswith("_"):
                        cell_public_defs.add(node.name)
                elif isinstance(node, ast.arg):
                    cell_all_defs.add(node.arg)
                elif isinstance(node, ast.ExceptHandler) and node.name:
                    cell_all_defs.add(node.name)
                elif isinstance(node, ast.Name):
                    if isinstance(node.ctx, ast.Store):
                        cell_all_defs.add(node.id)
                        if not node.id.startswith("_"):
                            cell_public_defs.add(node.id)
                    elif isinstance(node.ctx, ast.Load):
                        cell_loads.add(node.id)

            for name in sorted(cell_public_defs):
                self.assertNotIn(
                    name,
                    public_defs,
                    msg=f"Marimo collision: '{name}' defined in cell {public_defs.get(name)} and cell {idx}",
                )
                public_defs[name] = idx

            private_leaks = sorted(n for n in (cell_loads - cell_all_defs) if n.startswith("_"))
            self.assertEqual(
                private_leaks,
                [],
                msg=f"Marimo private-var cross-cell leak in cell {idx}: {private_leaks}",
            )

    def test_colab_notebook_integrity(self):
        cells = self._validate_notebook_common("entity_sink/notebooks/colab_5samples.ipynb")
        self.assertIn("/content/drive/MyDrive/NCKH/generate_video", cells[0])
        self.assertIn("google.colab", cells[0])
        self.assertIn("[Reuse 2/3]", cells[0])
        self.assertIn('if "CODE_ROOT" not in globals():', cells[1])
        self.assertIn("MODEL_DTYPE", cells[2])
        self.assertIn("IPython.display", cells[4])
        self.assertIn("AUTO_DOWNLOAD_IN_BROWSER", cells[5])

    def test_kaggle_notebook_integrity(self):
        cells = self._validate_notebook_common("entity_sink/notebooks/kaggle_5samples.ipynb")
        self.assertIn("/tmp/kaggle_workspace", cells[0])
        self.assertIn("/kaggle/working/outputs_entity_sink_5samples", cells[0])
        self.assertIn("/kaggle/input", cells[0])
        self.assertIn("MODEL_DTYPE", cells[2])
        self.assertIn("FileLink", cells[4])
        self.assertIn("FileLink", cells[5])

    def test_evaluator_normalization_and_baseline_constants(self):
        from entity_sink.evaluate_interactive import ANCHOR_FORCING_BASELINE_5, _normalize_dim_score

        self.assertAlmostEqual(_normalize_dim_score("imaging_quality", 74.14), 0.7414, places=6)
        self.assertAlmostEqual(_normalize_dim_score("imaging_quality", 0.7414), 0.7414, places=6)
        self.assertAlmostEqual(_normalize_dim_score("subject_consistency", 0.6939), 0.6939, places=6)
        self.assertEqual(ANCHOR_FORCING_BASELINE_5["Interactive_Total_Avg"], 84.71)

    def test_run_baseline_interactive_restores_vae_decode(self):
        from entity_sink.loader import run_baseline_interactive

        decode_calls = []

        class _MockVAEModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.zeros(1))
                self.clear_count = 0

            def cached_decode(self, *a, **kw):
                pass

            def clear_cache(self):
                self.clear_count += 1

        class _MockVAE(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _MockVAEModel()

            def decode_to_pixel(self, latent, use_cache=False):
                decode_calls.append((int(latent.shape[1]), bool(use_cache)))
                return torch.zeros(1, int(latent.shape[1]), 3, 4, 6)

        vae = _MockVAE()
        orig_method = vae.decode_to_pixel

        class _MockPipe:
            def __init__(self):
                self.vae = vae
                self.generator = nn.Linear(4, 4)
                self.kv_cache1 = [{"k": torch.zeros(1)}]
                self.crossattn_cache = [{"k": torch.zeros(1)}]

            def inference(self, noise, text_prompts_list, switch_frame_indices, low_memory=False):
                return self.vae.decode_to_pixel(torch.zeros(1, 21, 4, 4, 6), use_cache=False)

        pipe = _MockPipe()
        out = run_baseline_interactive(
            pipe,
            noise=torch.zeros(1, 21, 4, 4, 6),
            text_prompts_list=[["A"], ["B"]],
            switch_frame_indices=[9],
            low_memory=True,
            vae_chunk_frames=15,
        )
        self.assertEqual(tuple(out.shape), (1, 21, 3, 4, 6))
        self.assertEqual(decode_calls, [(15, True), (6, True)])
        self.assertEqual(vae.model.clear_count, 2)
        self.assertIsNone(pipe.kv_cache1)
        self.assertEqual(vae.decode_to_pixel, orig_method)


if __name__ == "__main__":
    unittest.main()
