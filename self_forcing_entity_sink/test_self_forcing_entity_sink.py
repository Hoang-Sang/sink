"""Unit tests for Self-Forcing + Elastic Compositional Entity Sink integration."""

from __future__ import annotations

import os
import sys
import unittest

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.dirname(HERE)
ES_PARENT = CODE_ROOT if os.path.isdir(os.path.join(CODE_ROOT, "entity_sink")) else os.path.join(CODE_ROOT, "anchor_forcing_entity_sink")
for _p in (HERE, ES_PARENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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


if __name__ == "__main__":
    unittest.main()
