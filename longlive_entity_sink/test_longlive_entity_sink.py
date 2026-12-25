"""Unit tests for LongLive + Elastic Compositional Entity Sink integration."""

from __future__ import annotations

import os
import sys
import unittest

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from entity_sink.config import EntitySinkConfig
from entity_sink.entity_bank import EntityBank, EntityRecord, EntityView
from entity_sink.rope_ragged import build_region_gated_attn_mask, compute_spatial_box, remap_spatial_indices
from ll_patch import attach_longlive_entity_sink, detach_longlive_entity_sink, flush_local_kv_cache


def _mock_attn(q, k, v):
    # q: [B, Lq, H, D], k/v: [B, Lk, H, D]
    qh = q.transpose(1, 2)
    kh = k.transpose(1, 2)
    vh = v.transpose(1, 2)
    return torch.nn.functional.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2)


def _mock_causal_rope(x, grid_sizes, freqs, start_frame=0):
    return x


class _MockSelfAttn(nn.Module):
    def __init__(self, dim=16, num_heads=2, sink_size=1, local_attn_size=4, frame_seqlen=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.sink_size = sink_size
        self.local_attn_size = local_attn_size
        self.max_attention_size = local_attn_size * frame_seqlen
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = nn.Identity()
        self.norm_k = nn.Identity()

    def forward(self, x, seq_lens, grid_sizes, freqs, block_mask, kv_cache=None, current_start=0, cache_start=None, sink_recache_after_switch=False):
        return x, None


class _MockCrossAttn(nn.Module):
    def __init__(self, dim=16, num_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.norm_q = nn.Identity()
        self.norm_k = nn.Identity()

    def forward(self, x, context, context_lens, crossattn_cache=None):
        return x


class _MockBlock(nn.Module):
    def __init__(self, frame_seqlen=8):
        super().__init__()
        self.self_attn = _MockSelfAttn(frame_seqlen=frame_seqlen)
        self.cross_attn = _MockCrossAttn()


class _MockModel(nn.Module):
    def __init__(self, num_blocks=2, frame_seqlen=8):
        super().__init__()
        self.blocks = nn.ModuleList([_MockBlock(frame_seqlen=frame_seqlen) for _ in range(num_blocks)])


class TestLongLiveEntitySink(unittest.TestCase):
    def test_attach_iso_budget_and_detach(self) -> None:
        fs = 8  # 2 x 4 mini grid
        cfg = EntitySinkConfig(
            c_max=4 * fs,
            frame_seqlen=fs,
            grid_h=2,
            grid_w=4,
            sink_frames=1,
            local_attn_size=4,
            rope_max_frames=12,
            b_ent=6,
            b_dorm=12,
            m_min=2,
            m_max=6,
            probe_layers=(0,),
        )
        model = _MockModel(num_blocks=2, frame_seqlen=fs)
        bank = EntityBank(cfg, num_blocks=2)

        # Inject 1 active entity of 4 tokens
        rec = EntityRecord(
            entity_id=1,
            name="dragon",
            head="dragon",
            birth_segment=1,
            token_embeds=torch.randn(1, 8),
            spatial_idx=torch.tensor([0, 1, 2, 3], dtype=torch.int16),
            k_blocks={0: torch.randn(1, 4, 2, 8), 1: torch.randn(1, 4, 2, 8)},
            v_blocks={0: torch.randn(1, 4, 2, 8), 1: torch.randn(1, 4, 2, 8)},
            last_active_segment=1,
            status="active",
            quota=4,
        )
        bank.entities[1] = rec
        bank.active_ids = [1]

        attach_longlive_entity_sink(model, bank, _mock_attn, _mock_causal_rope)

        # Build complex 3D-RoPE freqs [max_pos, head_dim//2]
        freqs = torch.polar(torch.ones(32, 4, dtype=torch.float64), torch.zeros(32, 4, dtype=torch.float64))
        kv_cache = {
            "k": torch.randn(1, 4 * fs, 2, 8),
            "v": torch.randn(1, 4 * fs, 2, 8),
            "global_end_index": torch.tensor([3 * fs]),
            "local_end_index": torch.tensor([3 * fs]),
        }
        x = torch.randn(1, fs, 16)
        grid_sizes = torch.tensor([[1, 2, 4]])

        out, cache_info = model.blocks[0].self_attn(
            x, None, grid_sizes, freqs, None, kv_cache=kv_cache, current_start=3 * fs
        )
        self.assertEqual(out.shape, (1, fs, 16))
        self.assertIsNotNone(cache_info)
        self.assertLessEqual(bank.telemetry["max_active_kv_tokens"], 4 * fs)

        # Verify cross-attention probe records centered map
        bank.probe_active = True
        bank.current_valid_len = 5
        bank.candidates.append(type("C", (), {})())
        model.blocks[0].cross_attn(x, torch.randn(1, 5, 16), None)
        self.assertIn(0, bank._probe_maps)

        detach_longlive_entity_sink(model)
        self.assertFalse(hasattr(model.blocks[0].self_attn, "_orig_ll_entity_sink_forward"))

    def test_spatial_remap_region_mask_timestep_and_camera_cut(self) -> None:
        # 4 x 8 mini grid (fs = 32), 2 entities: Maya (left) and Lina (right)
        gh, gw = 4, 8
        fs = gh * gw
        cfg = EntitySinkConfig.spatial_default(
            c_max=4 * fs,
            frame_seqlen=fs,
            grid_h=gh,
            grid_w=gw,
            sink_frames=1,
            local_attn_size=4,
            rope_max_frames=12,
            b_ent=16,
            b_dorm=32,
            m_min=2,
            m_max=8,
            region_mask_dilate=0,
            probe_layers=(0,),
        )
        model = _MockModel(num_blocks=2, frame_seqlen=fs)
        bank = EntityBank(cfg, num_blocks=2)

        # Maya captured on left [x=0..1, y=0..1], Lina captured on left [x=1..2, y=0..1]
        maya_s = torch.tensor([0, 1, 8, 9], dtype=torch.int16)
        lina_s = torch.tensor([1, 2, 9, 10], dtype=torch.int16)
        bank.entities[1] = EntityRecord(
            entity_id=1, name="maya", head="maya", birth_segment=0,
            token_embeds=torch.randn(1, 8), spatial_idx=maya_s,
            k_blocks={0: torch.randn(1, 4, 2, 8), 1: torch.randn(1, 4, 2, 8)},
            v_blocks={0: torch.randn(1, 4, 2, 8), 1: torch.randn(1, 4, 2, 8)},
            last_active_segment=0, status="active", quota=4,
            src_box=compute_spatial_box(maya_s, gh, gw),
        )
        # Give Lina 2 diverse views to verify multi-view quota splitting
        v1 = EntityView(
            spatial_idx=lina_s, src_box=compute_spatial_box(lina_s, gh, gw),
            k_blocks={0: torch.randn(1, 4, 2, 8), 1: torch.randn(1, 4, 2, 8)},
            v_blocks={0: torch.randn(1, 4, 2, 8), 1: torch.randn(1, 4, 2, 8)},
        )
        v2 = EntityView(
            spatial_idx=lina_s, src_box=compute_spatial_box(lina_s, gh, gw),
            k_blocks={0: torch.randn(1, 4, 2, 8), 1: torch.randn(1, 4, 2, 8)},
            v_blocks={0: torch.randn(1, 4, 2, 8), 1: torch.randn(1, 4, 2, 8)},
        )
        bank.entities[2] = EntityRecord(
            entity_id=2, name="lina", head="lina", birth_segment=1,
            token_embeds=torch.randn(1, 8), spatial_idx=lina_s,
            k_blocks=v1.k_blocks, v_blocks=v1.v_blocks,
            last_active_segment=1, status="active", quota=4,
            src_box=v1.src_box, views=[v1, v2],
        )
        bank.active_ids = [1, 2]

        # Shot plan moves Maya to [y=0..1, x=0..1] and Lina to far right [y=2..3, x=6..7] with mirror=True
        shot_plan = {
            "mode": "camera_cut",
            "entities": {
                "maya": {"box": (0, 0, 1, 1), "mirror": False},
                "lina": {"box": (2, 6, 3, 7), "mirror": True},
            },
        }
        bank.apply_shot_plan_layout(shot_plan)

        # 1. Timestep-scheduled injection: step 0 & 1 skip entities; step 2 injects
        bank.current_step_idx = 0
        self.assertFalse(bank.should_inject_entities())
        self.assertIsNone(bank.get_active_entity_kv_with_layout(0, torch.device("cpu"), torch.float32))
        bank.current_step_idx = 2
        self.assertTrue(bank.should_inject_entities())

        packed = bank.get_active_entity_kv_with_layout(0, torch.device("cpu"), torch.float32)
        self.assertIsNotNone(packed)
        k_ent, v_ent, t_ent, s_ent, slices = packed
        self.assertEqual(k_ent.shape[1], 8)  # 4 (Maya) + 4 (2+2 from Lina's 2 views)
        self.assertEqual(len(slices), 2)
        # Verify Lina's remapped coords all land inside [y=2..3, x=6..7]
        lina_remapped = s_ent[4:8]
        self.assertTrue(((lina_remapped // gw) >= 2).all() and ((lina_remapped // gw) <= 3).all())
        self.assertTrue(((lina_remapped % gw) >= 6).all() and ((lina_remapped % gw) <= 7).all())

        # 2. Region-gated mask isolation check
        mask = build_region_gated_attn_mask(
            gen_frame=1, n_sink=fs, n_ent=8, n_local=fs,
            ent_slices=slices, grid_h=gh, grid_w=gw, dilate=0,
            mask_background_from_entities=True,
        )
        self.assertEqual(mask.shape, (1, 1, fs, fs + 8 + fs))
        # Query at (0,0)=idx 0 (Maya): attends Maya [fs:fs+4], blocked from Lina [fs+4:fs+8]
        self.assertTrue(mask[0, 0, 0, fs : fs + 4].all())
        self.assertFalse(mask[0, 0, 0, fs + 4 : fs + 8].any())
        # Query at (3,7)=idx 31 (Lina): blocked from Maya, attends Lina
        self.assertFalse(mask[0, 0, 31, fs : fs + 4].any())
        self.assertTrue(mask[0, 0, 31, fs + 4 : fs + 8].all())
        # Background query at (0,4)=idx 4: blocked from ALL entities, attends sink & local
        self.assertFalse(mask[0, 0, 4, fs : fs + 8].any())
        self.assertTrue(mask[0, 0, 4, :fs].all())
        self.assertTrue(mask[0, 0, 4, fs + 8 :].all())

        # 3. Forward pass through patched LongLive self-attention + CAMERA_CUT flush
        attach_longlive_entity_sink(model, bank, _mock_attn, _mock_causal_rope)
        freqs = torch.polar(torch.ones(32, 4, dtype=torch.float64), torch.zeros(32, 4, dtype=torch.float64))
        kv_cache = {
            "k": torch.randn(1, 4 * fs, 2, 8),
            "v": torch.randn(1, 4 * fs, 2, 8),
            "global_end_index": torch.tensor([3 * fs]),
            "local_end_index": torch.tensor([3 * fs]),
        }
        # Flush local KV cache on CAMERA_CUT keeping only sink (1 * fs)
        flush_local_kv_cache([kv_cache], keep_tokens=fs)
        self.assertEqual(kv_cache["local_end_index"].item(), fs)
        self.assertEqual(kv_cache["global_end_index"].item(), 3 * fs)
        self.assertEqual(kv_cache["k"][:, fs:].abs().sum().item(), 0.0)

        x = torch.randn(1, fs, 16)
        grid_sizes = torch.tensor([[1, gh, gw]])
        out, cache_info = model.blocks[0].self_attn(
            x, None, grid_sizes, freqs, None, kv_cache=kv_cache, current_start=3 * fs
        )
        self.assertEqual(out.shape, (1, fs, 16))
        self.assertTrue(torch.isfinite(out).all())
        # New block advances local_end_index cleanly from fs -> 2*fs
        self.assertEqual(cache_info[1], 2 * fs)
        self.assertLessEqual(bank.telemetry["max_active_kv_tokens"], 4 * fs)

        # 4. Empty-bank causal control check
        cfg.empty_bank_control = True
        self.assertFalse(bank.should_inject_entities())
        self.assertIsNone(bank.get_active_entity_kv(0, torch.device("cpu"), torch.float32))

        # 5. Pure embedding + cast-state 2-mode switch classification (zero hardcoded keywords)
        e_same_a = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        e_same_b = torch.tensor([[0.95, 0.31, 0.0, 0.0]])  # cos ~ 0.95 >= 0.70 -> continuous
        e_diff = torch.tensor([[0.0, 1.0, 0.0, 0.0]])      # cos = 0.00 < 0.70 -> camera_cut
        mode_cut_emb, sim_low = bank.classify_switch_mode(e_same_a, e_diff, [1, 2], [1, 2])
        self.assertEqual(mode_cut_emb, "camera_cut")
        self.assertLess(sim_low, cfg.camera_cut_sim_thresh)
        mode_cut_cast, _ = bank.classify_switch_mode(e_same_a, e_same_b, [1, 2], [3])
        self.assertEqual(mode_cut_cast, "camera_cut")
        mode_cont, sim_hi = bank.classify_switch_mode(e_same_a, e_same_b, [1], [1])
        self.assertEqual(mode_cont, "continuous")
        self.assertGreaterEqual(sim_hi, cfg.camera_cut_sim_thresh)
        # Turning off enable_adaptive_switch disables automatic camera_cut
        cfg.enable_adaptive_switch = False
        self.assertEqual(bank.classify_switch_mode(e_same_a, e_diff, [1, 2], [3])[0], "continuous")
        # force_camera_cut_on_switch always cuts when adaptive switch is enabled
        cfg.enable_adaptive_switch = True
        cfg.force_camera_cut_on_switch = True
        self.assertEqual(bank.classify_switch_mode(e_same_a, e_same_b, [1], [1])[0], "camera_cut")

        detach_longlive_entity_sink(model)

    def test_looped_readiness_longlive_two_block_pre_switch_window(self) -> None:
        gh, gw = 10, 12
        fs = gh * gw
        cfg = EntitySinkConfig.looped_readiness_default(
            c_max=12 * fs,
            frame_seqlen=fs,
            grid_h=gh,
            grid_w=gw,
            sink_frames=3,
            local_attn_size=12,
            rope_max_frames=21,
            b_ent=40,
            m_min=10,
            m_max=30,
            probe_layers=(0,),
        )
        captured_k_lens = []
        def _spy_attn(q, k, v):
            captured_k_lens.append(int(k.shape[1]))
            return _mock_attn(q, k, v)

        class _MockHF:
            is_fast = True
            def __call__(self, texts, **kwargs):
                text = texts[0] if isinstance(texts, list) else texts
                words = text.split()
                offs = []
                pos = 0
                for w in words:
                    i = text.find(w, pos)
                    offs.append((i, i + len(w)))
                    pos = i + len(w)
                offs.append((0, 0))
                return {"input_ids": [list(range(len(offs)))], "offset_mapping": [offs]}
        tok_wrap = type("TW", (), {"tokenizer": _MockHF()})()

        model = _MockModel(num_blocks=2, frame_seqlen=fs)
        for blk in model.blocks:
            blk.self_attn.sink_size = 3
            blk.self_attn.local_attn_size = 12
            blk.self_attn.max_attention_size = 12 * fs
        bank = EntityBank(cfg, num_blocks=2)
        attach_longlive_entity_sink(model, bank, _spy_attn, _mock_causal_rope)

        p0 = "A street artist paints a colorful mural on a brick wall"
        emb0 = torch.randn(1, 11, 16)
        bank.begin_segment(0, p0, emb0, 11, tok_wrap)
        bank.current_step_idx = 2
        bank.probe_active = True
        bank.record_cross_attn(0, torch.randn(1, 3 * fs, 11))
        bank.finalize_block_probe(3, block_start_frame=9)

        freqs = torch.polar(torch.ones(128, 4, dtype=torch.float64), torch.zeros(128, 4, dtype=torch.float64))
        kv_cache = {
            "k": torch.randn(1, 12 * fs, 2, 8),
            "v": torch.randn(1, 12 * fs, 2, 8),
            "global_end_index": torch.tensor([12 * fs]),
            "local_end_index": torch.tensor([12 * fs]),
        }
        x3 = torch.randn(1, 3 * fs, 16)
        grid_sizes = torch.tensor([[3, gh, gw]])

        bank.probe_active = False
        bank.capture_clean_pass = True
        model.blocks[1].self_attn(x3, None, grid_sizes, freqs, None, kv_cache=kv_cache, current_start=9 * fs)
        bank.capture_clean_pass = False
        bank.clear_pending_captures()
        bank.finish_block()

        # Switch at frame 12: 9-frame rolling window initially holds 6 pre-switch frames (6..11) + 3 new (12..14)
        bank.note_switch_frame(12)
        p1 = "The street artist shows a small child holding a red balloon how to paint"
        emb1 = torch.randn(1, 14, 16)
        bank.begin_segment(1, p1, emb1, 14, tok_wrap)
        self.assertEqual(bank.dormant_ids, [])

        bank.current_step_idx = 0
        model.blocks[0].cross_attn(x3, torch.randn(1, 14, 16), None)
        n_drop = int(bank.get_looped_local_evict_mask(torch.device("cpu")).sum().item())

        # Block 0 after switch (frame 12..14): 6 pre-switch frames evicted
        captured_k_lens.clear()
        out0, _ = model.blocks[0].self_attn(x3, None, grid_sizes, freqs, None, kv_cache=kv_cache, current_start=12 * fs)
        self.assertTrue(torch.isfinite(out0).all())
        self.assertEqual(captured_k_lens[-1], 12 * fs - 6 * n_drop)
        kv_cache["global_end_index"].fill_(15 * fs)
        bank.finish_block()

        # Block 1 after switch (frame 15..17): ONLY 3 remaining pre-switch frames (9..11) evicted; frames 12..14 protected!
        bank.current_step_idx = 0
        n_drop_b1 = int(bank.get_looped_local_evict_mask(torch.device("cpu")).sum().item())
        captured_k_lens.clear()
        out1, _ = model.blocks[0].self_attn(x3, None, grid_sizes, freqs, None, kv_cache=kv_cache, current_start=15 * fs)
        self.assertTrue(torch.isfinite(out1).all())
        self.assertEqual(captured_k_lens[-1], 12 * fs - 3 * n_drop_b1)
        self.assertLessEqual(bank.telemetry["max_active_kv_tokens"], 12 * fs)
        detach_longlive_entity_sink(model)


if __name__ == "__main__":
    unittest.main()
