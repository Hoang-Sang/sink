"""Unified tests verifying BOTH Self-Forcing and LongLive through the single CausalWanModel & Pipeline."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from entity_sink.config import EntitySinkConfig
from entity_sink.entity_bank import EntityBank, EntityRecord
from inference import _build_entity_config, _to_attr, load_yaml_config
from pipeline import InteractiveCausalInferencePipeline, build_block_schedule, flush_local_kv_cache
from utils.checkpoint import unwrap_wan_model
from utils.scheduler import FlowMatchScheduler
from utils.wan_wrapper import WanVAEWrapper
from wan.modules.causal_model import CausalWanModel, CausalWanSelfAttention


class _TinyGeneratorWrapper(nn.Module):
    """Minimal WanDiffusionWrapper-compatible wrapper around a real tiny CausalWanModel."""

    def __init__(self, sink_size: int = 0, local_attn_size: int = 4, frame_seqlen: int = 16):
        super().__init__()
        self.model = CausalWanModel(
            model_type="t2v",
            patch_size=(1, 2, 2),
            text_len=16,
            in_dim=4,
            dim=96,
            ffn_dim=192,
            freq_dim=32,
            text_dim=32,
            out_dim=4,
            num_heads=2,
            num_layers=2,
            local_attn_size=local_attn_size,
            sink_size=sink_size,
            qk_norm=True,
            cross_attn_norm=True,
        ).eval()
        self.scheduler = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)
        self.seq_len = local_attn_size * frame_seqlen * 4

    def get_scheduler(self):
        return self.scheduler

    def forward(
        self,
        noisy_image_or_video,
        conditional_dict,
        timestep,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=0,
        sink_recache_after_switch=False,
    ):
        flow_pred = self.model(
            noisy_image_or_video.permute(0, 2, 1, 3, 4),
            t=timestep,
            context=conditional_dict["prompt_embeds"],
            seq_len=self.seq_len,
            kv_cache=kv_cache,
            crossattn_cache=crossattn_cache,
            current_start=current_start,
            cache_start=cache_start,
            sink_recache_after_switch=sink_recache_after_switch,
        ).permute(0, 2, 1, 3, 4)
        return flow_pred, noisy_image_or_video - 0.1 * flow_pred


class _TinyTextEncoder(nn.Module):
    def __init__(self, text_len: int = 16, text_dim: int = 32):
        super().__init__()
        self.text_len = text_len
        self.text_dim = text_dim
        from tests.test_entity_sink import _MockTokenizer

        self.tokenizer = _MockTokenizer()

    def forward(self, text_prompts):
        torch.manual_seed(abs(hash(text_prompts[0])) % (2**31))
        emb = torch.randn(len(text_prompts), self.text_len, self.text_dim)
        return {"prompt_embeds": emb}


class _TinyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = types.SimpleNamespace(clear_cache=lambda: None)

    def decode_to_pixel(self, latent, use_cache=False, chunk_size=120):
        # Map [B, T, C, H, W] -> [B, T, 3, H, W]
        return latent[:, :, :3].tanh()


def _make_args(backbone: str, sink_size: int, local_attn_size: int = 4, recache: bool = False):
    return _to_attr(
        {
            "backbone": backbone,
            "denoising_step_list": [1000, 750, 500, 250],
            "warp_denoising_step": True,
            "num_frame_per_block": 2,
            "independent_first_frame": False,
            "frame_seq_length": 16,  # 4 x 4 patches from 8 x 8 latents with patch_size=(1,2,2)
            "context_noise": 0,
            "global_sink": True,
            "recache_after_switch": recache,
            "model_kwargs": {
                "local_attn_size": local_attn_size,
                "sink_size": sink_size,
                "timestep_shift": 5.0,
            },
        }
    )


class TestUnifiedPipeline(unittest.TestCase):
    def _run_interactive_backbone(self, backbone: str, sink_size: int, rope_mode: str, recache: bool, arm: str):
        fs = 16
        local_attn = 4
        args = _make_args(backbone=backbone, sink_size=sink_size, local_attn_size=local_attn, recache=recache)
        gen = _TinyGeneratorWrapper(sink_size=sink_size, local_attn_size=local_attn, frame_seqlen=fs)
        pipe = InteractiveCausalInferencePipeline(
            args,
            device=torch.device("cpu"),
            generator=gen,
            text_encoder=_TinyTextEncoder(),
            vae=_TinyVAE(),
        )

        if arm == "stock":
            es_cfg = None
        else:
            es_cfg = EntitySinkConfig.from_dict(
                {
                    "c_max": local_attn * fs,
                    "frame_seqlen": fs,
                    "grid_h": 4,
                    "grid_w": 4,
                    "sink_frames": sink_size,
                    "local_attn_size": local_attn,
                    "rope_max_frames": 12,
                    "rope_mode": rope_mode,
                    "b_ent": 8,
                    "b_dorm": 0 if arm == "looped_readiness" else 16,
                    "m_min": 2,
                    "m_max": 8,
                    "probe_layers": [0, 1],
                    "empty_bank_control": (arm == "empty_bank"),
                },
                preset="looped_readiness" if arm == "looped_readiness" else "spatial",
            )

        torch.manual_seed(42)
        noise = torch.randn(1, 8, 4, 8, 8)  # 8 latent frames = 4 blocks of 2 frames, switch at frame 4
        prompts = [
            ["A young wizard with a pointed hat walks through an ancient library."],
            ["The wizard waves a glowing wand as a silver owl flies into the dark forest."],
        ]
        shot_plans = [
            {"edit_boxes": [[0.2, 0.2, 0.8, 0.8]]},
            {"edit_boxes": [[0.2, 0.2, 0.8, 0.8]]},
        ]
        video, latents = pipe.inference_interactive(
            noise=noise,
            text_prompts_list=prompts,
            switch_frame_indices=[4],
            entity_cfg=es_cfg,
            shot_plans=shot_plans if backbone == "selfforcing" else None,
            stabilize_background=(backbone == "selfforcing"),
            return_latents=True,
        )
        self.assertEqual(tuple(latents.shape), (1, 8, 4, 8, 8))
        self.assertEqual(tuple(video.shape), (1, 8, 3, 8, 8))
        self.assertTrue(torch.isfinite(video).all())

        # Ensure entity_bank was cleanly detached after inference
        self.assertIsNone(unwrap_wan_model(pipe.generator.model).entity_bank)
        if es_cfg is not None:
            self.assertIsNotNone(pipe.last_telemetry)
            # Strict iso-budget invariant: active attention length NEVER exceeds C_max
            self.assertLessEqual(pipe.last_telemetry["max_active_kv_tokens"], local_attn * fs)

    def test_selfforcing_all_arms(self) -> None:
        for arm in ("stock", "empty_bank", "entity_sink", "looped_readiness"):
            with self.subTest(arm=arm):
                self._run_interactive_backbone("selfforcing", sink_size=0, rope_mode="relativistic", recache=False, arm=arm)

    def test_longlive_all_arms(self) -> None:
        for arm in ("stock", "empty_bank", "entity_sink", "looped_readiness"):
            with self.subTest(arm=arm):
                self._run_interactive_backbone("longlive", sink_size=1, rope_mode="native_absolute", recache=True, arm=arm)

    def test_single_prompt_streaming_both_backbones(self) -> None:
        for backbone, sink_size in (("selfforcing", 0), ("longlive", 1)):
            args = _make_args(backbone=backbone, sink_size=sink_size, local_attn_size=4)
            gen = _TinyGeneratorWrapper(sink_size=sink_size, local_attn_size=4, frame_seqlen=16)
            pipe = InteractiveCausalInferencePipeline(
                args, device=torch.device("cpu"), generator=gen, text_encoder=_TinyTextEncoder(), vae=_TinyVAE()
            )
            noise = torch.randn(1, 6, 4, 8, 8)
            video = pipe.inference(noise=noise, text_prompts=["A cat walking on snow."])
            self.assertEqual(tuple(video.shape), (1, 6, 3, 8, 8))

    def test_peft_wrapper_unwrap_and_flush(self) -> None:
        core = _TinyGeneratorWrapper(sink_size=1).model
        fake_peft = types.SimpleNamespace(base_model=types.SimpleNamespace(model=core))
        self.assertIs(unwrap_wan_model(fake_peft), core)

        kv = [
            {
                "k": torch.ones(1, 64, 2, 48),
                "v": torch.ones(1, 64, 2, 48),
                "global_end_index": torch.tensor([64]),
                "local_end_index": torch.tensor([64]),
            }
        ]
        flush_local_kv_cache(kv, keep_tokens=16, bridge_tokens=16)
        self.assertEqual(int(kv[0]["local_end_index"].item()), 32)
        self.assertEqual(int(kv[0]["global_end_index"].item()), 64)
        self.assertEqual(float(kv[0]["k"][:, 32:].abs().sum().item()), 0.0)

    def test_yaml_configs_load_cleanly(self) -> None:
        for rel in (
            "configs/selfforcing/interactive_60s.yaml",
            "configs/selfforcing/dmd_60s.yaml",
            "configs/selfforcing/single_60s.yaml",
            "configs/longlive/interactive_60s.yaml",
            "configs/longlive/single_60s.yaml",
        ):
            cfg = load_yaml_config(str(ROOT / rel))
            self.assertIn(cfg.backbone, ("selfforcing", "longlive"))
            self.assertEqual(len(cfg.denoising_step_list), 4)
            self.assertEqual(int(cfg.vae_chunk_size), 60)
            if cfg.mode == "interactive":
                es_lr = _build_entity_config(cfg, "looped_readiness")
                self.assertIsNotNone(es_lr)
                self.assertTrue(es_lr.use_looped_readiness)
                self.assertFalse(es_lr.force_camera_cut_on_switch)
                self.assertEqual(es_lr.readiness_preserve_recent_frames, 1)
                self.assertTrue(es_lr.readiness_mask_sink_t1000)
                self.assertEqual(es_lr.looped_switch_blocks, 1)
                self.assertTrue(es_lr.auto_2d_reanchor)
                self.assertEqual(es_lr.max_active_entities, 3)
                self.assertIsNone(_build_entity_config(cfg, "stock"))

    def test_seamless_chunked_vae_decode_no_mid_reset(self) -> None:
        """Chunked decode_to_pixel must preserve causal 3D-VAE cache across chunks (exact 1+4*(T-1) frames)."""

        class _CausalMockVAE(nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))
                self.clear_calls = 0
                self._cache_state = None

            def clear_cache(self):
                self.clear_calls += 1
                self._cache_state = None

            def _step(self, z, scale):
                # z: [1, C, T, H, W]; frame 0 with empty cache emits 1 frame, subsequent frames emit 4
                outs = []
                for i in range(z.shape[2]):
                    cur = z[:, :3, i : i + 1]
                    if self._cache_state is None:
                        outs.append(cur)
                        self._cache_state = cur
                    else:
                        # Linear temporal blend with previous latent frame proves causal continuity
                        alphas = torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=cur.dtype).view(1, 1, 4, 1, 1)
                        outs.append(self._cache_state * (1.0 - alphas) + cur * alphas)
                        self._cache_state = cur
                return torch.cat(outs, dim=2)

            def decode(self, z, scale):
                self.clear_cache()
                out = self._step(z, scale)
                self.clear_cache()
                return out

            def cached_decode(self, z, scale):
                return self._step(z, scale)

        wrapper = WanVAEWrapper.__new__(WanVAEWrapper)
        nn.Module.__init__(wrapper)
        wrapper.mean = torch.zeros(16)
        wrapper.std = torch.ones(16)
        wrapper.model = _CausalMockVAE()

        torch.manual_seed(7)
        latent = torch.randn(1, 10, 16, 4, 4).clamp(-0.9, 0.9)
        ref = wrapper.decode_to_pixel(latent, use_cache=False, chunk_size=10)
        wrapper.model.clear_calls = 0
        chunked = wrapper.decode_to_pixel(latent, use_cache=False, chunk_size=3)

        self.assertEqual(ref.shape[1], 1 + 4 * (10 - 1))
        self.assertEqual(chunked.shape[1], 1 + 4 * (10 - 1))
        self.assertEqual(wrapper.model.clear_calls, 2)  # once before loop, once after loop (never mid-stream)
        self.assertLess(float((ref - chunked).abs().max().item()), 1e-6)

    def test_looped_readiness_preserves_bridge_frame_and_masks_sink_at_t1000(self) -> None:
        """Immediate pre-switch frame tk-1 stays 100% intact; K_sink masks conflicted patches at t=1000 only."""
        fs = 16
        cfg = EntitySinkConfig.looped_readiness_default(
            c_max=6 * fs,
            frame_seqlen=fs,
            grid_h=4,
            grid_w=4,
            sink_frames=1,
            local_attn_size=6,
            rope_max_frames=16,
            rope_mode="relativistic",
            b_ent=8,
            m_min=2,
            m_max=8,
            probe_layers=(0,),
        )
        bank = EntityBank(cfg, num_blocks=1)
        bank.reset()
        bank._switch_rho = 0.5
        self.assertGreaterEqual(bank._looped_evict_frac(0), 0.08)
        self.assertLessEqual(bank._looped_evict_frac(0), 0.20)
        self.assertAlmostEqual(bank._looped_evict_frac(1), 0.4 * bank._looped_evict_frac(0), places=6)

        # Configure active switch readiness on switch frame 6
        seed = torch.zeros(fs)
        seed[5] = 1.0
        seed[6] = 0.9
        bank._switch_pred_seed = seed
        bank._switch_live_seed = seed
        bank.readiness_blocks_remaining = 1
        bank.note_switch_frame(6)

        # Verify exact active KV count at t=1000 (step_idx=0) vs t=750 (step_idx=1) vs t=500 (step_idx=2)
        attn = CausalWanSelfAttention(dim=96, num_heads=2, local_attn_size=6, sink_size=1).eval()
        attn.max_attention_size = 6 * fs
        from tests.test_entity_sink import _make_wan_freqs

        freqs = _make_wan_freqs(max_seq_len=32, head_dim=48)
        kv_cache = {
            "k": torch.randn(1, 6 * fs, 2, 48),
            "v": torch.randn(1, 6 * fs, 2, 48),
            "global_end_index": torch.tensor([6 * fs], dtype=torch.long),
            "local_end_index": torch.tensor([6 * fs], dtype=torch.long),
        }
        q = torch.randn(1, 2 * fs, 2, 48)
        k = torch.randn(1, 2 * fs, 2, 48)
        v = torch.randn(1, 2 * fs, 2, 48)
        grid_sizes = torch.tensor([[2, 4, 4]], dtype=torch.long)

        # Step 0 (t=1000): 1 sink frame + 3 pre-switch local frames (f3, f4, f5) + 2 new frames (f6, f7).
        # Bridge frame f5 (16 tokens) is 100% preserved; K_sink (1f) and older f3,f4 (2f) each drop n_drop0 tokens.
        bank.current_step_idx = 0
        m0 = bank.get_looped_local_evict_mask(torch.device("cpu"))
        self.assertIsNotNone(m0)
        n_drop0 = int(m0.sum().item())
        bank.telemetry["max_active_kv_tokens"] = 0
        attn._forward_entity_sink(q, k, v, grid_sizes, freqs, kv_cache, 6 * fs, False, bank, block_idx=0)
        expected_t1000 = (fs - n_drop0) + 2 * (fs - n_drop0) + fs + 2 * fs
        self.assertEqual(bank.telemetry["max_active_kv_tokens"], expected_t1000)

        # Step 1 (t=750): K_sink is 100% restored (16), bridge f5 is 100% preserved (16), older f3,f4 drop n_drop1.
        bank.current_step_idx = 1
        m1 = bank.get_looped_local_evict_mask(torch.device("cpu"))
        self.assertIsNotNone(m1)
        n_drop1 = int(m1.sum().item())
        bank.telemetry["max_active_kv_tokens"] = 0
        attn._forward_entity_sink(q, k, v, grid_sizes, freqs, kv_cache, 6 * fs, False, bank, block_idx=0)
        expected_t750 = fs + 2 * (fs - n_drop1) + fs + 2 * fs
        self.assertEqual(bank.telemetry["max_active_kv_tokens"], expected_t750)

        # Step 2 (t=500): zero eviction -> full 6*fs window
        bank.current_step_idx = 2
        self.assertIsNone(bank.get_looped_local_evict_mask(torch.device("cpu")))
        bank.telemetry["max_active_kv_tokens"] = 0
        attn._forward_entity_sink(q, k, v, grid_sizes, freqs, kv_cache, 6 * fs, False, bank, block_idx=0)
        self.assertEqual(bank.telemetry["max_active_kv_tokens"], 6 * fs)

    def test_entity_protection_auto_reanchor_and_cross_seg_multiview(self) -> None:
        """Primary subjects must never be evicted by one-off props; region mask & multi-view must fire."""
        from entity_sink.rope_ragged import compute_spatial_box, translate_spatial_indices
        from tests.test_entity_sink import _MockTokenizer

        # 1. Aspect-preserving translation preserves exact face/object span
        s_src = torch.tensor([0, 1, 4, 5], dtype=torch.long)  # 2x2 box at (0,0)-(1,1)
        tr = translate_spatial_indices(s_src, (0, 0, 1, 1), (1, 1, 3, 3), grid_h=4, grid_w=4)
        by1, bx1, by2, bx2 = compute_spatial_box(tr, grid_h=4, grid_w=4)
        self.assertEqual((by2 - by1, bx2 - bx1), (1, 1))

        # 2. Multi-segment bank test with Story-3-style prompts (no spaCy fallback)
        fs = 16
        cfg = EntitySinkConfig.looped_readiness_default(
            c_max=6 * fs,
            frame_seqlen=fs,
            grid_h=4,
            grid_w=4,
            sink_frames=1,
            local_attn_size=6,
            rope_max_frames=16,
            b_ent=12,
            m_min=2,
            m_max=6,
            probe_layers=(0,),
            max_active_entities=3,
            max_views_per_entity=2,
        )
        bank = EntityBank(cfg, num_blocks=1)
        tok = _MockTokenizer()

        p0 = "A street artist in a paint-splattered jumpsuit is spray-painting a large, colorful mural on a brick wall in a city alleyway. The mural depicts an abstract cityscape."
        p1 = "The street artist in the paint-splattered jumpsuit in the city alleyway is concentrating on a detail of the mural. A small, curious child holding a red balloon wanders into the alley."
        p2 = "The street artist and the small child with the red balloon stand in the city alleyway. The artist offers a spare can of yellow spray paint."

        def _fake_embeds(text):
            ids, _ = tok([text], return_mask=True)
            l = ids.shape[1]
            # Give identical words deterministic vectors so persistence & birth novelty work cleanly
            words = text.lower().split()
            emb = torch.zeros(1, l, 16)
            for idx in range(min(len(words), l)):
                g = torch.Generator().manual_seed(abs(hash(words[idx].strip(".,"))) % (2**31))
                emb[0, idx] = torch.randn(16, generator=g)
            return emb, l

        # Segment 0: capture street artist
        e0, l0 = _fake_embeds(p0)
        bank.begin_segment(0, p0, e0, l0, tok)
        cand_names_0 = [c.name.lower() for c in bank.candidates]
        self.assertIn("street artist", cand_names_0)
        self.assertFalse(any("depicts" in n or "alley" in n for n in cand_names_0))
        bank.probe_active = True
        bank.record_cross_attn(0, torch.randn(1, 2 * fs, l0).abs())
        bank.finalize_block_probe(num_frames=2, block_start_frame=0)
        bank.probe_active = False
        bank.capture_clean_pass = True
        bank.capture_clean_block_kv(0, torch.ones(1, 2 * fs, 2, 16), torch.ones(1, 2 * fs, 2, 16))
        bank.capture_clean_pass = False
        bank.clear_pending_captures()
        bank.maybe_activate_intra_segment(local_window_start_frame=4)

        # Segment 1: child enters, street artist persists & turns around (orthogonal K -> View 2!)
        e1, l1 = _fake_embeds(p1)
        bank.begin_segment(1, p1, e1, l1, tok)
        active_names_1 = [bank.entities[eid].name.lower() for eid in bank.active_ids]
        self.assertIn("street artist", active_names_1)
        self.assertLessEqual(len(bank.active_ids), 3)
        # All active entities should already have auto_2d_reanchor target_box set!
        for eid in bank.active_ids:
            self.assertIsNotNone(bank.entities[eid].target_box)
        bank.probe_active = True
        bank.record_cross_attn(0, torch.randn(1, 2 * fs, l1).abs())
        bank.finalize_block_probe(num_frames=2, block_start_frame=6)
        bank.probe_active = False
        bank.capture_clean_pass = True
        # Opposite-sign keys simulate character turning from back-facing to front-facing
        bank.capture_clean_block_kv(0, -torch.ones(1, 2 * fs, 2, 16), torch.ones(1, 2 * fs, 2, 16))
        bank.capture_clean_pass = False
        bank.clear_pending_captures()
        bank.maybe_activate_intra_segment(local_window_start_frame=10)
        self.assertGreaterEqual(int(bank.telemetry["multiview_cross_seg_captures"]), 1)

        # Segment 2: spare can enters, BOTH street artist AND child MUST remain protected!
        e2, l2 = _fake_embeds(p2)
        bank.begin_segment(2, p2, e2, l2, tok)
        active_names_2 = [bank.entities[eid].name.lower() for eid in bank.active_ids]
        self.assertIn("street artist", active_names_2)
        self.assertTrue(any("child" in n for n in active_names_2))
        self.assertLessEqual(len(bank.active_ids), 3)

    def test_block_schedule_validation(self) -> None:
        self.assertEqual(build_block_schedule(9, 3, independent_first_frame=False), [3, 3, 3])
        self.assertEqual(build_block_schedule(7, 3, independent_first_frame=True), [1, 3, 3])
        with self.assertRaises(ValueError):
            build_block_schedule(8, 3, independent_first_frame=False)


if __name__ == "__main__":
    unittest.main()
