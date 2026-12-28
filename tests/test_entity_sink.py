"""Unit tests for core entity_sink modules (Ragged 3D-RoPE, EntityBank, Looped GRN Readiness, Region Guidance)."""

from __future__ import annotations

import re
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from entity_sink.config import EntitySinkConfig
from entity_sink.entity_bank import EntityBank, EntityRecord
from entity_sink.looped_readiness import (
    advect_map_2d,
    compute_prompt_diff_weights,
    compute_soft_centroid_2d,
    grn_2d_competition,
    looped_grn_propagate,
)
from entity_sink.region_guidance import (
    background_anchor_statistics,
    background_preservation_mask,
    stabilize_background_appearance,
)
from entity_sink.rope_ragged import (
    apply_ragged_3d_rope,
    build_region_gated_attn_mask,
    compute_spatial_box,
    make_contiguous_frame_rope_indices,
    make_trimmed_local_rope_indices,
    remap_spatial_indices,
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
from wan.modules.causal_model import causal_rope_apply
from wan.modules.model import rope_params


def _make_wan_freqs(max_seq_len: int = 256, head_dim: int = 48) -> torch.Tensor:
    d = head_dim
    return torch.cat(
        [
            rope_params(max_seq_len, d - 4 * (d // 6)),
            rope_params(max_seq_len, 2 * (d // 6)),
            rope_params(max_seq_len, 2 * (d // 6)),
        ],
        dim=1,
    )


class _MockTokenizer:
    def __init__(self):
        self.is_fast = True
        self.tokenizer = self

    def __call__(self, texts, return_offsets_mapping=False, add_special_tokens=True, truncation=True, max_length=512, return_mask=False):
        if isinstance(texts, str):
            texts = [texts]
        words = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", texts[0])]
        ids = list(range(10, 10 + len(words)))
        offsets = [(s, e) for _, s, e in words]
        if add_special_tokens:
            ids.append(1)
            offsets.append((0, 0))
        if return_mask:
            return torch.tensor([ids], dtype=torch.long), torch.ones((1, len(ids)), dtype=torch.long)
        out = {"input_ids": [ids]}
        if return_offsets_mapping:
            out["offset_mapping"] = [offsets]
        return out


class TestEntitySinkCore(unittest.TestCase):
    def test_ragged_rope_matches_wan_causal_rope_apply(self) -> None:
        torch.manual_seed(0)
        f, h, w = 3, 4, 6
        fs = h * w
        freqs = _make_wan_freqs(max_seq_len=64, head_dim=48)
        x = torch.randn(1, f * fs, 2, 48, dtype=torch.float32)
        grid = torch.tensor([[f, h, w]], dtype=torch.long)

        ref = causal_rope_apply(x, grid, freqs, start_frame=5)
        t_idx, s_idx = make_contiguous_frame_rope_indices(f, start_frame=5, frame_seqlen=fs, device=x.device)
        got = apply_ragged_3d_rope(x, t_idx, s_idx, freqs, grid_w=w)
        self.assertLess(float((ref - got).abs().max().item()), 1e-5)

    def test_trimmed_local_rope_indices_monotonic_and_bounded(self) -> None:
        fs = 16
        t_idx, s_idx = make_trimmed_local_rope_indices(
            num_tokens=40,
            end_frame_exclusive=12,
            frame_seqlen=fs,
            device=torch.device("cpu"),
            min_temporal_frame=3,
        )
        self.assertEqual(t_idx.numel(), 40)
        self.assertEqual(s_idx.numel(), 40)
        self.assertGreaterEqual(int(t_idx.min().item()), 3)
        self.assertLessEqual(int(t_idx.max().item()), 11)
        self.assertTrue(bool((t_idx[1:] >= t_idx[:-1]).all().item()))

    def test_spatial_remap_and_region_gated_mask(self) -> None:
        s_src = torch.tensor([0, 1, 4, 5], dtype=torch.long)  # 2x2 patch in top-left of 4x4
        box_src = compute_spatial_box(s_src, grid_h=4, grid_w=4)
        self.assertEqual(box_src, (0, 0, 1, 1))
        remapped = remap_spatial_indices(s_src, box_src, (2, 2, 3, 3), grid_h=4, grid_w=4)
        self.assertEqual(compute_spatial_box(remapped, grid_h=4, grid_w=4), (2, 2, 3, 3))

        mask = build_region_gated_attn_mask(
            gen_frame=1,
            n_sink=4,
            n_ent=4,
            n_local=8,
            ent_slices=[(0, 4, (2, 2, 3, 3))],
            grid_h=4,
            grid_w=4,
            dilate=0,
            mask_background_from_entities=True,
            device=torch.device("cpu"),
        )
        self.assertEqual(tuple(mask.shape), (1, 1, 16, 16))
        # Query at (0, 0) (idx 0) is background -> blocked from entity slice [4..8)
        self.assertFalse(bool(mask[0, 0, 0, 4].item()))
        # Query at (2, 2) (idx 10) is inside box -> allowed to attend to entity slice [4..8)
        self.assertTrue(bool(mask[0, 0, 10, 4].item()))

    def test_text_entities_alignment_and_quotas(self) -> None:
        tok = _MockTokenizer()
        prompt = clean_prompt("A young wizard in a blue cloak walks beside a white wolf.")
        chunks = extract_noun_chunks(prompt)
        self.assertTrue(len(chunks) >= 1)
        aligned = align_spans_to_umt5_tokens(prompt, chunks, tok)
        self.assertTrue(len(aligned) >= 1 and all(len(v) > 0 for v in aligned.values()))

        alloc, demoted = allocate_bounded_quotas(
            shot_entity_ids=[1, 2],
            relevance_scores={1: 0.6, 2: 0.4},
            last_active_segment={1: 0, 2: 0},
            b_ent=600,
            m_min=150,
            m_max=400,
        )
        self.assertEqual(demoted, [])
        self.assertLessEqual(sum(alloc.values()), 600)
        self.assertTrue(all(150 <= q <= 400 for q in alloc.values()))

        e_prev = torch.randn(6, 16)
        e_cur = torch.randn(6, 16)
        w = compute_token_birth_weights(e_cur, valid_len_cur=6, history_embeds_list=[(e_prev, 6)])
        self.assertEqual(tuple(w.shape), (6,))
        pers = compute_entity_lexical_persistence(e_prev[:2], e_cur)
        self.assertGreaterEqual(pers, 0.0)
        self.assertLessEqual(pers, 1.0)
        omega, allowed = detect_coreference_and_presence(
            entity_name="young wizard", entity_head="wizard", prompt_text=prompt, prev_was_active=True
        )
        self.assertGreater(omega, 0.0)
        self.assertTrue(allowed)

    def test_looped_grn_readiness_propagation_and_advection(self) -> None:
        h, w = 8, 8
        fs = h * w
        seed = torch.zeros(h, w)
        seed[2:4, 2:4] = 1.0
        seed[7, 7] = 0.2  # weak disconnected ghost peak

        out = looped_grn_propagate(seed.reshape(fs), num_passes=3, grid_h=h, grid_w=w)
        self.assertEqual(tuple(out.shape), (fs,))
        out2d = out.reshape(h, w)
        # GRN competition should keep the primary basin stronger than the isolated ghost corner
        self.assertGreater(float(out2d[2:4, 2:4].mean().item()), float(out2d[7, 7].item()))

        cy, cx = compute_soft_centroid_2d(out, grid_h=h, grid_w=w)
        self.assertLess(cy, 4.5)
        self.assertLess(cx, 4.5)

        adv = advect_map_2d(out, (1.5, 1.5), grid_h=h, grid_w=w)
        cy2, cx2 = compute_soft_centroid_2d(adv, grid_h=h, grid_w=w)
        self.assertGreater(cy2, cy)
        self.assertGreater(cx2, cx)

        p_emb = torch.randn(5, 16)
        c_emb = p_emb.clone()
        c_emb[3:] = torch.randn(2, 16)
        w_sh, w_sup, w_new, rho = compute_prompt_diff_weights(p_emb, c_emb)
        self.assertEqual(tuple(w_sh.shape), (5,))
        self.assertEqual(tuple(w_sup.shape), (5,))
        self.assertEqual(tuple(w_new.shape), (5,))
        self.assertGreaterEqual(rho, 0.0)
        self.assertLessEqual(rho, 1.0)

    def test_region_guidance_mask_and_background_stabilizer(self) -> None:
        mask = background_preservation_mask([[0.25, 0.25, 0.75, 0.75]], height=8, width=8, device=torch.device("cpu"))
        self.assertEqual(tuple(mask.shape), (1, 1, 1, 8, 8))
        self.assertEqual(float(mask[0, 0, 0, 4, 4].item()), 0.0)
        self.assertGreater(float(mask[0, 0, 0, 0, 0].item()), 0.5)

        ref = torch.randn(1, 3, 4, 8, 8)
        stats = background_anchor_statistics(ref, mask)
        drifted = ref * 3.0 + 5.0
        stab = stabilize_background_appearance(drifted, mask, stats)
        self.assertEqual(tuple(stab.shape), tuple(drifted.shape))
        self.assertLess(float((stab - ref).abs().mean().item()), float((drifted - ref).abs().mean().item()))

    def test_config_presets_and_from_dict(self) -> None:
        cfg = EntitySinkConfig.from_dict({"b_ent": 780, "probe_layers": [10, 12]}, preset="looped_readiness")
        self.assertTrue(cfg.use_looped_readiness)
        self.assertTrue(cfg.active_only_no_dormant)
        self.assertFalse(cfg.use_svd_leverage_selection)
        self.assertEqual(cfg.b_ent, 780)
        self.assertEqual(cfg.probe_layers, (10, 12))


if __name__ == "__main__":
    unittest.main()
