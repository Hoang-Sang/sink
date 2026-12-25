"""Unit tests for Self-Forcing + Elastic Compositional Entity Sink integration."""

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
from entity_sink.entity_bank import EntityBank, EntityRecord
from entity_sink.rope_ragged import compute_spatial_box
from sf_patch import attach_self_forcing_entity_sink, detach_self_forcing_entity_sink, flush_local_kv_cache


def _mock_attn(q, k, v):
    qh = q.transpose(1, 2)
    kh = k.transpose(1, 2)
    vh = v.transpose(1, 2)
    return torch.nn.functional.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2)


def _mock_causal_rope(x, grid_sizes, freqs, start_frame=0):
    return x


class _MockSFSelfAttn(nn.Module):
    def __init__(self, dim=16, num_heads=2, sink_size=0, local_attn_size=4, frame_seqlen=8):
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

    def forward(self, x, seq_lens, grid_sizes, freqs, block_mask, kv_cache=None, current_start=0, cache_start=None):
        return x


class _MockSFCrossAttn(nn.Module):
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


class _MockSFBlock(nn.Module):
    def __init__(self, sink_size=0, frame_seqlen=8):
        super().__init__()
        self.self_attn = _MockSFSelfAttn(sink_size=sink_size, frame_seqlen=frame_seqlen)
        self.cross_attn = _MockSFCrossAttn()


class _MockSFModel(nn.Module):
    def __init__(self, sink_size=0, num_blocks=2, frame_seqlen=8):
        super().__init__()
        self.blocks = nn.ModuleList([_MockSFBlock(sink_size=sink_size, frame_seqlen=frame_seqlen) for _ in range(num_blocks)])


class TestSelfForcingEntitySink(unittest.TestCase):
    def _run_case(self, sink_size: int) -> None:
        fs = 8
        cfg = EntitySinkConfig(
            c_max=4 * fs,
            frame_seqlen=fs,
            grid_h=2,
            grid_w=4,
            sink_frames=sink_size,
            local_attn_size=4,
            rope_max_frames=12,
            b_ent=6,
            b_dorm=12,
            m_min=2,
            m_max=6,
            probe_layers=(0,),
        )
        model = _MockSFModel(sink_size=sink_size, num_blocks=2, frame_seqlen=fs)
        bank = EntityBank(cfg, num_blocks=2)

        rec = EntityRecord(
            entity_id=1,
            name="rover",
            head="rover",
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

        attach_self_forcing_entity_sink(model, bank, _mock_attn, _mock_causal_rope)

        freqs = torch.polar(torch.ones(32, 4, dtype=torch.float64), torch.zeros(32, 4, dtype=torch.float64))
        kv_cache = {
            "k": torch.randn(1, 4 * fs, 2, 8),
            "v": torch.randn(1, 4 * fs, 2, 8),
            "global_end_index": torch.tensor([4 * fs]),
            "local_end_index": torch.tensor([4 * fs]),
        }
        x = torch.randn(1, fs, 16)
        grid_sizes = torch.tensor([[1, 2, 4]])

        # Triggers roll-and-insert at frame 4 (exceeding 4*fs cache cap)
        out = model.blocks[0].self_attn(
            x, None, grid_sizes, freqs, None, kv_cache=kv_cache, current_start=4 * fs
        )
        self.assertEqual(out.shape, (1, fs, 16))
        self.assertEqual(kv_cache["global_end_index"].item(), 5 * fs)
        self.assertEqual(kv_cache["local_end_index"].item(), 4 * fs)
        self.assertLessEqual(bank.telemetry["max_active_kv_tokens"], 4 * fs)

        detach_self_forcing_entity_sink(model)
        self.assertFalse(hasattr(model.blocks[0].self_attn, "_orig_sf_entity_sink_forward"))

    def test_pure_fifo_sink_zero(self) -> None:
        self._run_case(sink_size=0)

    def test_with_attention_sink(self) -> None:
        self._run_case(sink_size=1)

    def test_spatial_remap_region_mask_and_camera_cut_fifo(self) -> None:
        gh, gw = 4, 8
        fs = gh * gw
        for sink_size in (0, 1):
            cfg = EntitySinkConfig.spatial_default(
                c_max=4 * fs,
                frame_seqlen=fs,
                grid_h=gh,
                grid_w=gw,
                sink_frames=sink_size,
                local_attn_size=4,
                rope_max_frames=12,
                b_ent=12,
                b_dorm=24,
                m_min=2,
                m_max=8,
                region_mask_dilate=0,
                probe_layers=(0,),
            )
            model = _MockSFModel(sink_size=sink_size, num_blocks=2, frame_seqlen=fs)
            bank = EntityBank(cfg, num_blocks=2)
            s_idx = torch.tensor([0, 1, 8, 9], dtype=torch.int16)
            bank.entities[1] = EntityRecord(
                entity_id=1, name="maya", head="maya", birth_segment=0,
                token_embeds=torch.randn(1, 8), spatial_idx=s_idx,
                k_blocks={0: torch.randn(1, 4, 2, 8), 1: torch.randn(1, 4, 2, 8)},
                v_blocks={0: torch.randn(1, 4, 2, 8), 1: torch.randn(1, 4, 2, 8)},
                last_active_segment=0, status="active", quota=4,
                src_box=compute_spatial_box(s_idx, gh, gw),
            )
            bank.active_ids = [1]
            bank.apply_shot_plan_layout({"mode": "camera_cut", "entities": {"maya": {"box": (2, 6, 3, 7), "mirror": True}}})
            bank.current_step_idx = 2

            attach_self_forcing_entity_sink(model, bank, _mock_attn, _mock_causal_rope)
            freqs = torch.polar(torch.ones(32, 4, dtype=torch.float64), torch.zeros(32, 4, dtype=torch.float64))
            kv_cache = {
                "k": torch.randn(1, 4 * fs, 2, 8),
                "v": torch.randn(1, 4 * fs, 2, 8),
                "global_end_index": torch.tensor([4 * fs]),
                "local_end_index": torch.tensor([4 * fs]),
            }
            # CAMERA_CUT flush keeps sink_size * fs (0 for pure FIFO, fs for sink=1)
            flush_local_kv_cache([kv_cache], keep_tokens=sink_size * fs)
            self.assertEqual(kv_cache["local_end_index"].item(), sink_size * fs)
            self.assertEqual(kv_cache["global_end_index"].item(), 4 * fs)

            x = torch.randn(1, fs, 16)
            grid_sizes = torch.tensor([[1, gh, gw]])
            out = model.blocks[0].self_attn(
                x, None, grid_sizes, freqs, None, kv_cache=kv_cache, current_start=4 * fs
            )
            self.assertEqual(out.shape, (1, fs, 16))
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(kv_cache["global_end_index"].item(), 5 * fs)
            self.assertEqual(kv_cache["local_end_index"].item(), (sink_size + 1) * fs)
            self.assertLessEqual(bank.telemetry["max_active_kv_tokens"], 4 * fs)
            detach_self_forcing_entity_sink(model)

    def test_looped_readiness_no_dormant_and_pre_switch_eviction(self) -> None:
        gh, gw = 10, 12
        fs = gh * gw
        cfg = EntitySinkConfig.looped_readiness_default(
            c_max=6 * fs,
            frame_seqlen=fs,
            grid_h=gh,
            grid_w=gw,
            sink_frames=1,
            local_attn_size=6,
            rope_max_frames=21,
            b_ent=40,
            m_min=10,
            m_max=30,
            probe_layers=(0,),
        )
        self.assertTrue(cfg.use_looped_readiness)
        self.assertTrue(cfg.active_only_no_dormant)
        self.assertEqual(cfg.b_dorm, 0)
        self.assertFalse(cfg.use_svd_leverage_selection)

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

        model = _MockSFModel(sink_size=1, num_blocks=2, frame_seqlen=fs)
        for blk in model.blocks:
            blk.self_attn.local_attn_size = 6
            blk.self_attn.max_attention_size = 6 * fs
        bank = EntityBank(cfg, num_blocks=2)
        attach_self_forcing_entity_sink(model, bank, _spy_attn, _mock_causal_rope)

        # Segment 0: street artist + transient cat (cat should NOT sleep in Seg 1)
        p0 = "A street artist paints a colorful mural beside an alley cat"
        emb0 = torch.randn(1, 12, 16)
        bank.begin_segment(0, p0, emb0, 11, tok_wrap)
        bank.current_step_idx = 2
        bank.probe_active = True
        ca0 = torch.randn(1, 3 * fs, 11)
        bank.record_cross_attn(0, ca0)
        bank.finalize_block_probe(3, block_start_frame=0)

        freqs = torch.polar(torch.ones(64, 4, dtype=torch.float64), torch.zeros(64, 4, dtype=torch.float64))
        kv_cache = {
            "k": torch.randn(1, 6 * fs, 2, 8),
            "v": torch.randn(1, 6 * fs, 2, 8),
            "global_end_index": torch.tensor([6 * fs]),
            "local_end_index": torch.tensor([6 * fs]),
        }
        x3 = torch.randn(1, 3 * fs, 16)
        grid_sizes = torch.tensor([[3, gh, gw]])

        bank.probe_active = False
        bank.capture_clean_pass = True
        model.blocks[0].self_attn(x3, None, grid_sizes, freqs, None, kv_cache=kv_cache, current_start=3 * fs)
        model.blocks[1].self_attn(x3, None, grid_sizes, freqs, None, kv_cache=kv_cache, current_start=3 * fs)
        bank.capture_clean_pass = False
        bank.clear_pending_captures()
        bank.finish_block()
        self.assertIsNotNone(bank.last_patch_features)
        self.assertEqual(bank.last_patch_features.shape[0], fs)

        # Switch at latent frame 6: alley cat disappears, curious child enters
        bank.note_switch_frame(6)
        p1 = "The street artist welcomes a small curious child holding a red balloon"
        emb1 = emb0.clone()
        emb1[0, 5:] = torch.randn(7, 16)
        bank.begin_segment(1, p1, emb1, 12, tok_wrap)
        self.assertEqual(bank.dormant_ids, [])
        self.assertEqual(bank.telemetry["max_dormant_tokens"], 0)

        # Block 0 after switch (frame 6, generating 3 frames -> 2 pre-switch local frames in 5-frame rolling window)
        bank.current_step_idx = 0
        self.assertTrue(bank.should_tap_noise_cross_attn())
        model.blocks[0].cross_attn(x3, torch.randn(1, 12, 16), None)
        m_t1000 = bank.get_looped_local_evict_mask(torch.device("cpu"))
        self.assertIsNotNone(m_t1000)
        n_drop_1000 = int(m_t1000.sum().item())
        self.assertGreater(n_drop_1000, 0)

        captured_k_lens.clear()
        out_b0 = model.blocks[0].self_attn(x3, None, grid_sizes, freqs, None, kv_cache=kv_cache, current_start=6 * fs)
        self.assertTrue(torch.isfinite(out_b0).all())
        # Full 6*fs minus 2 pre-switch frames * n_drop_1000 evicted tokens
        self.assertEqual(captured_k_lens[-1], 6 * fs - 2 * n_drop_1000)

        bank.current_step_idx = 1
        m_t750 = bank.get_looped_local_evict_mask(torch.device("cpu"))
        self.assertIsNotNone(m_t750)
        self.assertLess(int(m_t750.sum().item()), n_drop_1000)

        bank.current_step_idx = 2
        self.assertIsNone(bank.get_looped_local_evict_mask(torch.device("cpu")))
        bank.finish_block()

        # Block 1 after switch (frame 9): post_sw_toks = 3*fs -> all 5 local frames are post-switch (6..11), 0 evicted!
        bank.current_step_idx = 0
        captured_k_lens.clear()
        out_b1 = model.blocks[0].self_attn(x3, None, grid_sizes, freqs, None, kv_cache=kv_cache, current_start=9 * fs)
        self.assertTrue(torch.isfinite(out_b1).all())
        self.assertEqual(captured_k_lens[-1], 6 * fs)
        self.assertLessEqual(bank.telemetry["max_active_kv_tokens"], 6 * fs)
        detach_self_forcing_entity_sink(model)


if __name__ == "__main__":
    unittest.main()
