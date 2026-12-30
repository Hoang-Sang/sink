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
                    "b_dorm": 0 if arm in ("looped_readiness", "smooth_perspective") else 16,
                    "m_min": 2,
                    "m_max": 8,
                    "probe_layers": [0, 1],
                    "empty_bank_control": (arm == "empty_bank"),
                },
                preset=arm if arm in ("looped_readiness", "smooth_perspective") else "spatial",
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
        for arm in ("stock", "empty_bank", "entity_sink", "looped_readiness", "smooth_perspective"):
            with self.subTest(arm=arm):
                self._run_interactive_backbone("selfforcing", sink_size=0, rope_mode="relativistic", recache=False, arm=arm)

    def test_longlive_all_arms(self) -> None:
        for arm in ("stock", "empty_bank", "entity_sink", "looped_readiness", "smooth_perspective"):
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
        # 1. Verify legacy binary eviction mode still preserves bridge frame tk-1 and drops exact tokens
        cfg_bin = EntitySinkConfig.looped_readiness_default(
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
            use_continuous_switch_attenuation=False,
        )
        bank = EntityBank(cfg_bin, num_blocks=1)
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

        bank.current_step_idx = 0
        m0 = bank.get_looped_local_evict_mask(torch.device("cpu"))
        self.assertIsNotNone(m0)
        n_drop0 = int(m0.sum().item())
        bank.telemetry["max_active_kv_tokens"] = 0
        attn._forward_entity_sink(q, k, v, grid_sizes, freqs, kv_cache, 6 * fs, False, bank, block_idx=0)
        expected_t1000 = (fs - n_drop0) + 2 * (fs - n_drop0) + fs + 2 * fs
        self.assertEqual(bank.telemetry["max_active_kv_tokens"], expected_t1000)

        bank.current_step_idx = 1
        m1 = bank.get_looped_local_evict_mask(torch.device("cpu"))
        self.assertIsNotNone(m1)
        n_drop1 = int(m1.sum().item())
        bank.telemetry["max_active_kv_tokens"] = 0
        attn._forward_entity_sink(q, k, v, grid_sizes, freqs, kv_cache, 6 * fs, False, bank, block_idx=0)
        expected_t750 = fs + 2 * (fs - n_drop1) + fs + 2 * fs
        self.assertEqual(bank.telemetry["max_active_kv_tokens"], expected_t750)

        bank.current_step_idx = 2
        self.assertIsNone(bank.get_looped_local_evict_mask(torch.device("cpu")))
        bank.telemetry["max_active_kv_tokens"] = 0
        attn._forward_entity_sink(q, k, v, grid_sizes, freqs, kv_cache, 6 * fs, False, bank, block_idx=0)
        self.assertEqual(bank.telemetry["max_active_kv_tokens"], 6 * fs)

        # 2. Verify NEW default continuous self-calibrated attenuation keeps ALL 6*fs tokens (no binary drop)
        #    and fires continuous_switch_attn_calls on step 0 & 1, turning off cleanly on step 2.
        cfg_cont = EntitySinkConfig.looped_readiness_default(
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
        self.assertTrue(cfg_cont.use_continuous_switch_attenuation)
        self.assertTrue(cfg_cont.use_soft_contour_lse_gating)
        bank_c = EntityBank(cfg_cont, num_blocks=1)
        bank_c.reset()
        bank_c._switch_pred_seed = seed
        bank_c._switch_live_seed = seed
        bank_c.readiness_blocks_remaining = 1
        bank_c.note_switch_frame(6)

        bank_c.current_step_idx = 0
        out0, _ = attn._forward_entity_sink(q, k, v, grid_sizes, freqs, kv_cache, 6 * fs, False, bank_c, block_idx=0)
        self.assertEqual(bank_c.telemetry["max_active_kv_tokens"], 6 * fs)
        self.assertEqual(bank_c.telemetry["continuous_switch_attn_calls"], 1)
        self.assertTrue(torch.isfinite(out0).all())

        bank_c.current_step_idx = 1
        out1, _ = attn._forward_entity_sink(q, k, v, grid_sizes, freqs, kv_cache, 6 * fs, False, bank_c, block_idx=0)
        self.assertEqual(bank_c.telemetry["continuous_switch_attn_calls"], 2)
        self.assertTrue(torch.isfinite(out1).all())

        bank_c.current_step_idx = 2
        self.assertIsNone(bank_c.get_looped_conflict_field(torch.device("cpu")))
        out2, _ = attn._forward_entity_sink(q, k, v, grid_sizes, freqs, kv_cache, 6 * fs, False, bank_c, block_idx=0)
        self.assertEqual(bank_c.telemetry["continuous_switch_attn_calls"], 2)
        self.assertTrue(torch.isfinite(out2).all())

    def test_split_lse_attention_and_logit_std_exact_equivalence(self) -> None:
        """Verify Split FlashAttn + Online LSE-Merge and algebraic logit std match dense reference exactly."""
        import torch.nn.functional as F
        from entity_sink.rope_ragged import build_soft_contour_ent_log_bias
        from wan.modules.attention import compute_head_logit_std, split_lse_attention

        torch.manual_seed(123)
        b, h, d = 1, 4, 32
        l_q, l_base, l_ent = 32, 64, 12
        q = torch.randn(b, l_q, h, d)
        k_base = torch.randn(b, l_base, h, d)
        v_base = torch.randn(b, l_base, h, d)
        k_ent = torch.randn(b, l_ent, h, d)
        v_ent = torch.randn(b, l_ent, h, d)

        # 1. Exact algebraic head logit std vs brute-force dense QK^T / sqrt(d)
        sigma_alg = compute_head_logit_std(q, k_base)  # [B, H, 1, 1]
        dense_logits = torch.matmul(q.transpose(1, 2), k_base.transpose(1, 2).transpose(-2, -1)) / (d ** 0.5)
        sigma_ref = dense_logits.std(dim=(-2, -1), correction=0).view(b, h, 1, 1)
        self.assertLess(float((sigma_alg - sigma_ref).abs().max().item()), 1e-5)

        # 2. Split-LSE with continuous soft contour ownership weights vs full dense SDPA
        c1 = torch.zeros(16); c1[:6] = 0.9
        c2 = torch.zeros(16); c2[10:] = 0.85
        ent_bias = build_soft_contour_ent_log_bias(
            gen_frame=2, n_ent=l_ent, ent_contour_slices=[(0, 6, c1, None), (6, 12, c2, None)], grid_h=4, grid_w=4
        )
        out_split = split_lse_attention(q, k_base, v_base, k_ent, v_ent, ent_log_bias=ent_bias, tile_q=16)

        k_full = torch.cat([k_base, k_ent], dim=1)
        v_full = torch.cat([v_base, v_ent], dim=1)
        full_bias = torch.cat([torch.zeros(1, 1, l_q, l_base), ent_bias], dim=-1)
        out_ref = F.scaled_dot_product_attention(
            q.transpose(1, 2), k_full.transpose(1, 2), v_full.transpose(1, 2), attn_mask=full_bias
        ).transpose(1, 2)
        self.assertLess(float((out_split - out_ref).abs().max().item()), 1e-5)

        # 3. Split-LSE with hard -inf masked rows must match full SDPA with zero NaNs
        hard_bias = torch.full((1, 1, l_q, l_ent), float("-inf"))
        hard_bias[:, :, :8, :6] = 0.0
        out_split_hard = split_lse_attention(q, k_base, v_base, k_ent, v_ent, ent_log_bias=hard_bias, tile_q=16)
        full_hard = torch.cat([torch.zeros(1, 1, l_q, l_base), hard_bias], dim=-1)
        out_ref_hard = F.scaled_dot_product_attention(
            q.transpose(1, 2), k_full.transpose(1, 2), v_full.transpose(1, 2), attn_mask=full_hard
        ).transpose(1, 2)
        self.assertTrue(torch.isfinite(out_split_hard).all())
        self.assertLess(float((out_split_hard - out_ref_hard).abs().max().item()), 1e-5)

    def test_sink_novelty_and_threshold_free_multiview_refresh(self) -> None:
        """Verify Sink-Novelty demotes static Frame-0 walls and dual-view refreshes even with identical Block-0 K."""
        from tests.test_entity_sink import _MockTokenizer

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
            max_active_entities=2,
            max_views_per_entity=2,
        )
        bank = EntityBank(cfg, num_blocks=1)
        tok = _MockTokenizer()

        p0 = "A street artist paints a mural."
        p1 = "The street artist waves in front of the mural."
        ids0, _ = tok([p0], return_mask=True)
        ids1, _ = tok([p1], return_mask=True)
        l0, l1 = int(ids0.shape[1]), int(ids1.shape[1])

        def _emb(text, l_len):
            words = text.lower().split()
            e = torch.zeros(1, l_len, 16)
            for idx in range(min(len(words), l_len)):
                g = torch.Generator().manual_seed(abs(hash(words[idx].strip(".,"))) % (2**31))
                e[0, idx] = torch.randn(16, generator=g)
            return e

        bank.begin_segment(0, p0, _emb(p0, l0), l0, tok)
        # Give "street artist" strong CA on patches 0..4 (frame 1) and "mural" on patches 10..15 (frame 1)
        ca0 = torch.zeros(1, 2 * fs, l0)
        for c in bank.candidates:
            if "artist" in c.name.lower():
                ca0[0, fs : fs + 5, c.token_indices] = 5.0
            elif "mural" in c.name.lower():
                ca0[0, fs + 10 : fs + 16, c.token_indices] = 5.0
        bank.probe_active = True
        bank.record_cross_attn(0, ca0)
        bank.finalize_block_probe(num_frames=2, block_start_frame=0)
        bank.probe_active = False

        # Frame 0 V = +1 everywhere; Frame 1 V: artist patches flipped to -1 (moving!), mural patches stay +1 (static!)
        k_clean = torch.ones(1, 2 * fs, 2, 16)
        v_clean = torch.ones(1, 2 * fs, 2, 16)
        v_clean[0, fs : fs + 5] = -1.0
        bank.capture_clean_pass = True
        bank.capture_clean_block_kv(0, k_clean, v_clean)
        bank.capture_clean_pass = False
        bank.clear_pending_captures()
        bank.maybe_activate_intra_segment(local_window_start_frame=4)

        artist_rec = next(r for r in bank.entities.values() if "artist" in r.name.lower())
        mural_rec = next(r for r in bank.entities.values() if "mural" in r.name.lower())
        # Moving actor has high Sink-Novelty (~1.0), static wall has near-zero Sink-Novelty (~0.0)
        self.assertGreater(artist_rec.sink_novelty, 0.8)
        self.assertLess(mural_rec.sink_novelty, 0.1)
        self.assertGreater(bank._entity_priority(artist_rec), bank._entity_priority(mural_rec))

        # Segment 1: even with IDENTICAL Block-0 keys (cos = 1.0!), threshold-free dual-view MUST capture View 2!
        bank.begin_segment(1, p1, _emb(p1, l1), l1, tok)
        ca1 = torch.zeros(1, 2 * fs, l1)
        if artist_rec.cur_token_indices:
            ca1[0, fs : fs + 5, artist_rec.cur_token_indices] = 5.0
        bank.probe_active = True
        bank.record_cross_attn(0, ca1)
        bank.finalize_block_probe(num_frames=2, block_start_frame=6)
        bank.probe_active = False
        bank.capture_clean_pass = True
        bank.capture_clean_block_kv(0, torch.ones(1, 2 * fs, 2, 16), torch.ones(1, 2 * fs, 2, 16))
        bank.capture_clean_pass = False
        bank.clear_pending_captures()
        self.assertEqual(len(artist_rec.views), 2)
        self.assertGreaterEqual(int(bank.telemetry["multiview_cross_seg_captures"]), 1)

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

    def test_zero_lag_t750_physical_corridor_and_per_frame_lse(self) -> None:
        """Verify zero-lag t=750 per-frame tracking, physical-corridor ghost suppression, cut recovery, and Split-LSE."""
        import torch.nn.functional as F
        from entity_sink.entity_bank import EntityRecord
        from entity_sink.looped_readiness import build_physical_corridor_2d, compute_soft_centroid_2d
        from entity_sink.rope_ragged import build_soft_contour_ent_log_bias
        from wan.modules.attention import split_lse_attention

        gh, gw = 12, 20
        fs = gh * gw
        # Verify v1 looped_readiness_default stays strictly unchanged (enable_zero_lag_t750_reanchor=False)
        self.assertFalse(EntitySinkConfig.looped_readiness_default().enable_zero_lag_t750_reanchor)
        cfg = EntitySinkConfig.zero_lag_corridor_default(
            c_max=6 * fs,
            frame_seqlen=fs,
            grid_h=gh,
            grid_w=gw,
            sink_frames=1,
            local_attn_size=6,
            rope_max_frames=16,
            b_ent=24,
            m_min=4,
            m_max=16,
            probe_layers=(0,),
            entity_inject_from_step=2,
        )
        self.assertTrue(cfg.enable_zero_lag_t750_reanchor)
        bank = EntityBank(cfg, num_blocks=1)
        bank.reset()

        # Seed an active entity initially located around (y=6, x=4) with rightward velocity +3 px/block
        prior_2d = torch.zeros(gh, gw)
        prior_2d[5:8, 3:6] = 1.0
        s_init = torch.nonzero(prior_2d.reshape(-1) > 0, as_tuple=False).squeeze(-1).to(torch.int16)
        rec = EntityRecord(
            entity_id=1,
            name="running dog",
            head="dog",
            birth_segment=0,
            token_embeds=torch.ones(2, 8),
            spatial_idx=s_init,
            k_blocks={0: torch.randn(1, s_init.numel(), 2, 16)},
            v_blocks={0: torch.randn(1, s_init.numel(), 2, 16)},
            last_active_segment=0,
            status="active",
            quota=int(s_init.numel()),
            contour_map=prior_2d.reshape(-1),
            prev_centroid=(6.0, 4.0),
            vel_yx=(0.0, 3.0),
            cur_token_indices=[0, 1],
        )
        bank.entities[1] = rec
        bank.active_ids = [1]
        bank.current_valid_len = 4

        # 1. Step 1 (t=750) should tap; Step 0 (t=1000) and Step 2 (t=500) should NOT
        bank.current_step_idx = 0
        self.assertFalse(bank.should_tap_reanchor_cross_attn())
        bank.current_step_idx = 1
        self.assertTrue(bank.should_tap_reanchor_cross_attn())
        bank.current_step_idx = 2
        self.assertFalse(bank.should_tap_reanchor_cross_attn())

        # 2. Simulate 3-frame block where entity moves smoothly x=7 -> x=9 -> x=11 PLUS a weak far ghost at x=18
        bank.current_step_idx = 1
        ca_3f = torch.zeros(3, gh, gw, 4)
        for fi, cx_t in enumerate([7, 9, 11]):
            ca_3f[fi, 5:8, cx_t - 1 : cx_t + 2, 0:2] = 1.0
            ca_3f[fi, 1:3, 17:19, 0:2] = 0.25  # Weak non-physical duplicate ghost far from corridor
        bank.record_reanchor_cross_attn(0, ca_3f.reshape(1, 3 * fs, 4))
        bank.finalize_zero_lag_reanchor(num_frames=3)

        self.assertEqual(int(bank.telemetry["zero_lag_t750_reanchor_calls"]), 1)
        self.assertIsNotNone(rec.contour_map_frames)
        self.assertEqual(tuple(rec.contour_map_frames.shape), (3, fs))

        # Per-frame centroids must advance monotonically rightward (zero 1-block lag!)
        cxs = [compute_soft_centroid_2d(rec.contour_map_frames[fi], gh, gw)[1] for fi in range(3)]
        self.assertGreater(cxs[0], 6.0)
        self.assertGreater(cxs[1], cxs[0] + 1.0)
        self.assertGreater(cxs[2], cxs[1] + 1.0)
        # Disconnected far ghost peak must be suppressed (< 0.10)
        ghost_peak = float(rec.contour_map_frames[:, 1 * gw + 18].max().item())
        self.assertLess(ghost_peak, 0.10)
        # Zero-lag target_box must already track the moved entity (x1 >= 7, NOT pulled back to x=4!)
        self.assertGreaterEqual(rec.target_box[1], 7)

        # 3. Verify per-frame [3, fs] log-bias in Split-LSE matches dense SDPA reference exactly
        bank.current_step_idx = 2
        packed = bank.get_active_entity_kv_with_layout(0, torch.device("cpu"), torch.float32)
        self.assertIsNotNone(packed)
        k_ent, v_ent, _, _, ent_slices = packed
        log_bias = bank.get_cached_ent_log_bias(3, k_ent.shape[1], ent_slices, torch.device("cpu"))
        self.assertEqual(tuple(log_bias.shape), (1, 1, 3 * fs, k_ent.shape[1]))
        # Frame 0 vs Frame 2 bias must genuinely differ because the contour tracked motion per-frame!
        self.assertGreater(float((log_bias[0, 0, :fs] - log_bias[0, 0, 2 * fs :]).abs().max().item()), 1.0)

        torch.manual_seed(99)
        q_t = torch.randn(1, 3 * fs, 2, 16)
        k_b = torch.randn(1, 2 * fs, 2, 16)
        v_b = torch.randn(1, 2 * fs, 2, 16)
        out_split = split_lse_attention(q_t, k_b, v_b, k_ent, v_ent, ent_log_bias=log_bias, tile_q=fs)
        full_bias = torch.cat([torch.zeros(1, 1, 3 * fs, 2 * fs), log_bias], dim=-1)
        out_ref = F.scaled_dot_product_attention(
            q_t.transpose(1, 2),
            torch.cat([k_b, k_ent], dim=1).transpose(1, 2),
            torch.cat([v_b, v_ent], dim=1).transpose(1, 2),
            attn_mask=full_bias,
        ).transpose(1, 2)
        self.assertLess(float((out_split - out_ref).abs().max().item()), 1e-5)

        # 4. Verify hard-cut / sudden reappearance recovery: zero energy at old spot, strong at far corner (1, 18)
        bank.finish_block()
        self.assertIsNone(rec.contour_map_frames)
        bank.current_step_idx = 1
        ca_cut = torch.zeros(3, gh, gw, 4)
        ca_cut[:, 1:4, 16:19, 0:2] = 1.0
        bank.record_reanchor_cross_attn(0, ca_cut.reshape(1, 3 * fs, 4))
        bank.finalize_zero_lag_reanchor(num_frames=3)
        cut_cy, cut_cx = compute_soft_centroid_2d(rec.contour_map, gh, gw)
        self.assertGreater(cut_cx, 15.5)
        self.assertLess(cut_cy, 4.0)

        # 5. Verify physical corridor helper directly
        corr = build_physical_corridor_2d(prior_2d.reshape(-1), (0.0, 4.0), grid_h=gh, grid_w=gw)
        self.assertGreater(float(corr[6 * gw + 8].item()), 0.5)
        self.assertLess(float(corr[0 * gw + 19].item()), 0.05)

    def test_smooth_perspective_v3_preset_all_four_fixes(self) -> None:
        """Verify v3 smooth_perspective_default: sin^2(theta) switch ramp, isotropic scale RoPE, backdrop filter, clean-anchored t=750."""
        from entity_sink.entity_bank import EntityRecord
        from entity_sink.rope_ragged import compute_spatial_box, similarity_remap_spatial_indices
        from tests.test_entity_sink import _MockTokenizer
        from wan.modules.causal_model import CausalWanSelfAttention

        # 0. v1 & v2 presets MUST stay 100% untouched
        v1 = EntitySinkConfig.looped_readiness_default()
        v2 = EntitySinkConfig.zero_lag_corridor_default()
        v3 = EntitySinkConfig.smooth_perspective_default()
        self.assertFalse(v1.scale_switch_attenuation_by_rho)
        self.assertFalse(v1.use_isotropic_scale_rope)
        self.assertFalse(v1.filter_static_backdrop_entities)
        self.assertFalse(v1.preserve_bridge_on_recache)
        self.assertFalse(v1.clean_anchored_t750_reanchor)
        self.assertFalse(v2.clean_anchored_t750_reanchor)
        self.assertTrue(v3.scale_switch_attenuation_by_rho)
        self.assertTrue(v3.preserve_bridge_on_recache)
        self.assertTrue(v3.use_isotropic_scale_rope)
        self.assertTrue(v3.filter_static_backdrop_entities)
        self.assertTrue(v3.clean_anchored_t750_reanchor)
        self.assertFalse(v3.readiness_mask_sink_t1000)
        self.assertEqual(v3.reanchor_probe_layers, (12, 14, 16, 18))

        # 1. Fix 2: Isotropic similarity RoPE remap shrinks far objects & grows near objects while preserving aspect ratio
        gh, gw = 30, 52
        # Build a 10x6 foreground block centered around (15, 15): rows 10..19, cols 12..17
        pts = [r * gw + c for r in range(10, 20) for c in range(12, 18)]
        s_src = torch.tensor(pts, dtype=torch.long)
        src_box = compute_spatial_box(s_src, grid_h=gh, grid_w=gw)
        self.assertEqual(src_box, (10, 12, 19, 17))
        # Move far away down alley: target box half-scale (5x3) around (12, 35)
        far_box = (10, 34, 14, 36)
        s_far = similarity_remap_spatial_indices(s_src, src_box, far_box, grid_h=gh, grid_w=gw)
        fy1, fx1, fy2, fx2 = compute_spatial_box(s_far, grid_h=gh, grid_w=gw)
        # Span shrinks cleanly (~0.5x in BOTH height and width)
        self.assertLessEqual(fy2 - fy1, 5)
        self.assertLessEqual(fx2 - fx1, 3)
        self.assertGreaterEqual(fx1, 32)
        # Move closer: target box 1.6x scale around (15, 25) -> grows proportionally without collapsing
        near_box = (7, 20, 22, 29)
        s_near = similarity_remap_spatial_indices(s_src, src_box, near_box, grid_h=gh, grid_w=gw)
        ny1, nx1, ny2, nx2 = compute_spatial_box(s_near, grid_h=gh, grid_w=gw)
        self.assertGreater(ny2 - ny1, 11)
        self.assertGreater(nx2 - nx1, 6)

        # 2. Fix 3: Purely visual Sink-Novelty gate (ZERO hardcoded scenery word list!) drops static
        #    Frame-0 backdrop ("mural" / "habitat dome") when moving foreground actor ("street artist") exists,
        #    while keeping sole-subject prompts ("vibrant wall painting") and fixing determiner-free & -ing NPs!
        tok = _MockTokenizer()
        fs = 16
        cfg_f = EntitySinkConfig.smooth_perspective_default(
            c_max=6 * fs, frame_seqlen=fs, grid_h=4, grid_w=4, sink_frames=1, local_attn_size=6,
            rope_max_frames=16, b_ent=12, m_min=2, m_max=6, probe_layers=(0,),
        )
        self.assertEqual(cfg_f.backdrop_surface_nouns, ())
        bank_f = EntityBank(cfg_f, num_blocks=30)
        self.assertEqual(bank_f.get_reanchor_probe_layers(), (12, 14, 16, 18))

        def _emb(text):
            ids, _ = tok([text], return_mask=True)
            l = int(ids.shape[1])
            return torch.randn(1, l, 16), l

        # Test parser fixes: <det><adj><-ing><noun>, <det><-ly><adj><noun>, and determiner-free prompts
        from entity_sink.text_entities import extract_noun_chunks
        self.assertTrue(any("snowflake" in s.head for s in extract_noun_chunks("The single falling snowflake is joined by others.", cfg_f.boilerplate_nouns)))
        self.assertTrue(any("gardener" in s.head for s in extract_noun_chunks("A gardener plants seeds, waters them.", cfg_f.boilerplate_nouns)))
        self.assertTrue(any("butter" in s.head for s in extract_noun_chunks("Yellow butter melts on hot toast", cfg_f.boilerplate_nouns)))
        self.assertTrue(any("door" in s.head for s in extract_noun_chunks("The newly tightened cabinet door settles cleanly.", cfg_f.boilerplate_nouns)))

        # Purely visual Sink-Novelty test: moving street artist (V flips +1 -> -1) vs static mural (V stays +1 -> +1)
        bank_vis = EntityBank(cfg_f, num_blocks=1)
        self.assertEqual(bank_vis.get_reanchor_probe_layers(), (0,))
        p_story3 = "A street artist is spray-painting a large, colorful mural."
        e3, l3 = _emb(p_story3)
        bank_vis.begin_segment(0, p_story3, e3, l3, tok)
        ca_vis = torch.zeros(1, 2 * fs, l3)
        for c in bank_vis.candidates:
            if "artist" in c.name.lower():
                ca_vis[0, fs : fs + 5, c.token_indices] = 5.0
            elif "mural" in c.name.lower():
                ca_vis[0, fs + 10 : fs + 16, c.token_indices] = 5.0
        bank_vis.probe_active = True
        bank_vis.record_cross_attn(0, ca_vis)
        bank_vis.finalize_block_probe(num_frames=2, block_start_frame=0)
        bank_vis.probe_active = False
        k_vis = torch.ones(1, 2 * fs, 2, 16)
        v_vis = torch.ones(1, 2 * fs, 2, 16)
        v_vis[0, fs : fs + 5] = -1.0  # street artist moves; mural stays identical to Frame 0!
        bank_vis.capture_clean_pass = True
        bank_vis.capture_clean_block_kv(0, k_vis, v_vis)
        bank_vis.capture_clean_pass = False
        bank_vis.clear_pending_captures()
        bank_vis.maybe_activate_intra_segment(local_window_start_frame=4)
        promoted_names = [bank_vis.entities[eid].name.lower() for eid in bank_vis.active_ids]
        self.assertIn("street artist", promoted_names)
        self.assertFalse(any("mural" in n for n in promoted_names))

        # Sole-subject D2 painting prompt MUST keep "vibrant wall painting" (even if low novelty!)
        bank_d2 = EntityBank(cfg_f, num_blocks=1)
        p_d2 = "A vibrant wall painting slowly fades into gray."
        ed2, ld2 = _emb(p_d2)
        bank_d2.begin_segment(0, p_d2, ed2, ld2, tok)
        self.assertTrue(any("painting" in c.name.lower() for c in bank_d2.candidates))

        # 3. Fix 4: Clean-anchored t=750 does NOT overwrite persistent clean contour_map / target_box / prev_centroid
        gh2, gw2 = 12, 20
        fs2 = gh2 * gw2
        cfg_ca = EntitySinkConfig.smooth_perspective_default(
            c_max=6 * fs2, frame_seqlen=fs2, grid_h=gh2, grid_w=gw2, sink_frames=1, local_attn_size=6,
            rope_max_frames=16, b_ent=24, m_min=4, m_max=16, probe_layers=(0,),
        )
        bank_ca = EntityBank(cfg_ca, num_blocks=1)
        prior_2d = torch.zeros(gh2, gw2)
        prior_2d[5:8, 3:6] = 1.0
        s_init = torch.nonzero(prior_2d.reshape(-1) > 0, as_tuple=False).squeeze(-1).to(torch.int16)
        rec = EntityRecord(
            entity_id=1, name="street artist", head="artist", birth_segment=0,
            token_embeds=torch.ones(2, 8), spatial_idx=s_init,
            k_blocks={0: torch.randn(1, s_init.numel(), 2, 16)},
            v_blocks={0: torch.randn(1, s_init.numel(), 2, 16)},
            last_active_segment=0, status="active", quota=int(s_init.numel()),
            target_box=(5, 3, 7, 5), contour_map=prior_2d.reshape(-1).clone(),
            prev_centroid=(6.0, 4.0), vel_yx=(0.0, 2.0), cur_token_indices=[0, 1],
        )
        bank_ca.entities[1] = rec
        bank_ca.active_ids = [1]
        bank_ca.current_valid_len = 4
        bank_ca.current_step_idx = 1
        ca_3f = torch.zeros(3, gh2, gw2, 4)
        for fi, cx_t in enumerate([6, 8, 10]):
            ca_3f[fi, 5:8, cx_t - 1 : cx_t + 2, 0:2] = 1.0
        bank_ca.record_reanchor_cross_attn(0, ca_3f.reshape(1, 3 * fs2, 4))
        bank_ca.finalize_zero_lag_reanchor(num_frames=3)

        # Live temporary per-frame tracking is populated, while persistent clean state stays untouched!
        self.assertIsNotNone(rec.contour_map_frames)
        self.assertIsNotNone(rec.live_target_box)
        self.assertGreaterEqual(rec.live_target_box[1], 6)
        self.assertEqual(rec.target_box, (5, 3, 7, 5))
        self.assertEqual(rec.prev_centroid, (6.0, 4.0))
        self.assertTrue(torch.allclose(rec.contour_map, prior_2d.reshape(-1)))

        # Clean t=0 pass MUST still update persistent target_box, contour_map, and velocity!
        bank_ca.probe_active = True
        bank_ca.record_cross_attn(0, ca_3f.reshape(1, 3 * fs2, 4))
        bank_ca.finalize_block_probe(num_frames=3, block_start_frame=3)
        bank_ca.probe_active = False
        self.assertGreater(rec.prev_centroid[1], 4.5)
        self.assertGreater(rec.vel_yx[1], 0.0)
        self.assertGreater(rec.target_box[1], 3)
        bank_ca.finish_block()
        self.assertIsNone(rec.live_target_box)
        self.assertIsNone(rec.contour_map_frames)

        # 4. Fix 1: sin^2(theta) scaled switch attenuation fires cleanly on step 0 & 1 without NaNs and with smaller effect on tiny rho
        torch.manual_seed(7)
        attn = CausalWanSelfAttention(dim=96, num_heads=2, local_attn_size=6, sink_size=1)
        attn.max_attention_size = 6 * fs
        freqs = torch.polar(torch.ones(16, 24, dtype=torch.float64), torch.zeros(16, 24, dtype=torch.float64))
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
        seed = torch.zeros(fs); seed[:6] = 1.0

        cfg_v3 = EntitySinkConfig.smooth_perspective_default(
            c_max=6 * fs, frame_seqlen=fs, grid_h=4, grid_w=4, sink_frames=1, local_attn_size=6,
            rope_max_frames=16, rope_mode="relativistic", b_ent=8, m_min=2, m_max=8, probe_layers=(0,),
        )
        bank_v3 = EntityBank(cfg_v3, num_blocks=1)
        bank_v3.reset()
        bank_v3._switch_pred_seed = seed
        bank_v3._switch_live_seed = seed
        bank_v3._switch_rho = 0.12
        bank_v3.readiness_blocks_remaining = 1
        bank_v3.note_switch_frame(6)
        bank_v3.current_step_idx = 0
        out_v3, _ = attn._forward_entity_sink(q, k, v, grid_sizes, freqs, kv_cache, 6 * fs, False, bank_v3, block_idx=0)
        self.assertTrue(torch.isfinite(out_v3).all())
        self.assertEqual(bank_v3.telemetry["continuous_switch_attn_calls"], 1)

        # Zero-rho switch skips attenuation completely (zero flicker on identical prompt!)
        bank_v3._switch_rho = 0.0
        out_zero, _ = attn._forward_entity_sink(q, k, v, grid_sizes, freqs, kv_cache, 6 * fs, False, bank_v3, block_idx=0)
        self.assertTrue(torch.isfinite(out_zero).all())
        self.assertEqual(bank_v3.telemetry["continuous_switch_attn_calls"], 1)

        # 5. End-to-end continuous LongLive recache test: verifies bridge_preserved_recaches == 1
        args_ll = _make_args(backbone="longlive", sink_size=1, local_attn_size=4, recache=True)
        gen_ll = _TinyGeneratorWrapper(sink_size=1, local_attn_size=4, frame_seqlen=fs)
        pipe_ll = InteractiveCausalInferencePipeline(
            args_ll, device=torch.device("cpu"), generator=gen_ll, text_encoder=_TinyTextEncoder(), vae=_TinyVAE()
        )
        es_ll = EntitySinkConfig.smooth_perspective_default(
            c_max=4 * fs, frame_seqlen=fs, grid_h=4, grid_w=4, sink_frames=1, local_attn_size=4,
            rope_max_frames=12, rope_mode="native_absolute", b_ent=8, m_min=2, m_max=8, probe_layers=(0, 1),
            camera_cut_sim_thresh=-1.0, camera_cut_on_disjoint_cast=False,
        )
        torch.manual_seed(42)
        vid_ll, _ = pipe_ll.inference_interactive(
            noise=torch.randn(1, 8, 4, 8, 8),
            text_prompts_list=[["A street artist paints."], ["The street artist smiles."]],
            switch_frame_indices=[4],
            entity_cfg=es_ll,
            return_latents=True,
        )
        self.assertTrue(torch.isfinite(vid_ll).all())
        self.assertEqual(int(pipe_ll.last_telemetry.get("bridge_preserved_recaches", 0)), 1)
        self.assertLessEqual(int(pipe_ll.last_telemetry["max_active_kv_tokens"]), 4 * fs)

    def test_bridge_cut_v4_preset_flush_and_peak_normalized_contour(self) -> None:
        """Verify v4 bridge_cut_default: Bridge-1 switch flush + peak-normalized foreground contour (0-penalty core) on SF & LL."""
        from entity_sink.rope_ragged import build_soft_contour_ent_log_bias

        # 0. Older presets v1, v2, v3 MUST remain strictly unchanged
        v1 = EntitySinkConfig.looped_readiness_default()
        v2 = EntitySinkConfig.zero_lag_corridor_default()
        v3 = EntitySinkConfig.smooth_perspective_default()
        v4 = EntitySinkConfig.bridge_cut_default()
        self.assertFalse(v1.peak_normalize_contour)
        self.assertFalse(v2.peak_normalize_contour)
        self.assertFalse(v3.peak_normalize_contour)
        self.assertFalse(v3.force_camera_cut_on_switch)
        self.assertTrue(v4.force_camera_cut_on_switch)
        self.assertEqual(v4.switch_bridge_frames, 1)
        self.assertTrue(v4.peak_normalize_contour)
        self.assertTrue(v4.use_isotropic_scale_rope)
        self.assertTrue(v4.filter_static_backdrop_entities)
        self.assertTrue(v4.clean_anchored_t750_reanchor)
        self.assertFalse(v4.readiness_mask_sink_t1000)

        # 1. Peak-normalized soft contour gives exact 0.0 log-bias at entity peak even when raw attention max is 0.35
        fs = 16
        c_raw = torch.zeros(2, fs)
        c_raw[:, 5] = 0.35   # Character core peak (weak raw cross-attention)
        c_raw[:, 6] = 0.175  # Half-strength edge
        lb_raw = build_soft_contour_ent_log_bias(2, 4, [(0, 4, c_raw, None)], grid_h=4, grid_w=4, peak_normalize=False)
        lb_peak = build_soft_contour_ent_log_bias(2, 4, [(0, 4, c_raw, None)], grid_h=4, grid_w=4, peak_normalize=True)
        # Without peak_normalize, core is penalized by log(0.35) ~= -1.05; WITH peak_normalize, core is exact 0.0!
        self.assertLess(float(lb_raw[0, 0, 5, 0].item()), -0.9)
        self.assertAlmostEqual(float(lb_peak[0, 0, 5, 0].item()), 0.0, places=5)
        # Background pixels remain suppressed (log(eps) ~= -9.21)
        self.assertLess(float(lb_peak[0, 0, 0, 0].item()), -8.0)

        # 2. End-to-end Self-Forcing & LongLive under v4 bridge_cut_default: flushes stale frames & preserves 1 bridge frame!
        for bb, sink_sz, loc_sz, rope_m, recache in [
            ("selfforcing", 1, 6, "relativistic", False),
            ("longlive", 1, 4, "native_absolute", True),
        ]:
            args = _make_args(backbone=bb, sink_size=sink_sz, local_attn_size=loc_sz, recache=recache)
            gen = _TinyGeneratorWrapper(sink_size=sink_sz, local_attn_size=loc_sz, frame_seqlen=fs)
            pipe = InteractiveCausalInferencePipeline(
                args, device=torch.device("cpu"), generator=gen, text_encoder=_TinyTextEncoder(), vae=_TinyVAE()
            )
            es_v4 = EntitySinkConfig.bridge_cut_default(
                c_max=loc_sz * fs, frame_seqlen=fs, grid_h=4, grid_w=4, sink_frames=sink_sz, local_attn_size=loc_sz,
                rope_max_frames=16, rope_mode=rope_m, b_ent=8, m_min=2, m_max=8, probe_layers=(0, 1),
            )
            torch.manual_seed(123)
            vid, _ = pipe.inference_interactive(
                noise=torch.randn(1, 10, 4, 8, 8),
                text_prompts_list=[
                    ["A young wizard waves a wooden wand."],
                    ["The young wizard smiles as a green dragon flies in."],
                ],
                switch_frame_indices=[4],
                entity_cfg=es_v4,
                return_latents=True,
            )
            self.assertTrue(torch.isfinite(vid).all())
            tel = pipe.last_telemetry
            self.assertEqual(int(tel["bridge_cut_flushes"]), 1)
            self.assertLessEqual(int(tel["max_active_kv_tokens"]), loc_sz * fs)
            self.assertEqual(int(tel["max_dormant_tokens"]), 0)

    def test_trust_region_cut_v5_and_cut_bridge_end_to_end(self) -> None:
        """Verify v5 cut_bridge (Arm A) and trust_region_cut (Arm B): exact sf-cut-100 core + Bridge-1 + Trust-Region Pull-Back."""
        from entity_sink.region_guidance import (
            apply_switch_trust_region_projection,
            compute_cross_attn_preservation_mask,
        )

        # 0. Older presets v1..v4 strictly untouched; v5 presets restore exact 601d9cc sf-cut-100 core + Bridge-1
        for old_cfg in (
            EntitySinkConfig.looped_readiness_default(),
            EntitySinkConfig.zero_lag_corridor_default(),
            EntitySinkConfig.smooth_perspective_default(),
            EntitySinkConfig.bridge_cut_default(),
        ):
            self.assertFalse(old_cfg.enable_switch_trust_region)

        arm_a = EntitySinkConfig.cut_bridge_default()
        arm_b = EntitySinkConfig.trust_region_cut_default()
        for cfg in (arm_a, arm_b):
            self.assertTrue(cfg.force_camera_cut_on_switch)
            self.assertEqual(cfg.switch_bridge_frames, 1)
            self.assertEqual(cfg.max_active_entities, 6)
            self.assertEqual(cfg.min_candidate_role_priority, 0.0)
            self.assertEqual(cfg.b_dorm, 1560)
            self.assertFalse(cfg.active_only_no_dormant)
            self.assertFalse(cfg.use_looped_readiness)
            self.assertFalse(cfg.use_soft_contour_lse_gating)
            self.assertFalse(cfg.auto_2d_reanchor)
            self.assertFalse(cfg.enable_zero_lag_t750_reanchor)
            self.assertFalse(cfg.filter_static_backdrop_entities)
            self.assertNotIn("chamber", cfg.boilerplate_nouns)
            self.assertNotIn("alleyway", cfg.boilerplate_nouns)
        self.assertFalse(arm_a.enable_switch_trust_region)
        self.assertTrue(arm_b.enable_switch_trust_region)
        self.assertEqual(arm_b.switch_trust_region_steps, (0, 1))
        self.assertTrue(EntitySinkConfig.from_dict({}, preset="trust_region_cut").enable_switch_trust_region)
        self.assertFalse(EntitySinkConfig.from_dict({}, preset="cut_bridge").enable_switch_trust_region)

        # 1. Cross-attention Bayesian preservation mask separates existing vs new vs hard scene cut (0 magic params)
        gh, gw = 6, 8
        ca = torch.zeros(2, gh, gw, 2)
        ca[:, 1:4, 1:3, 0] = 5.0  # Existing entity on left (token 0: w_shared = 1.0)
        ca[:, 1:4, 5:7, 1] = 5.0  # New object on right (token 1: w_shared = 0.0)
        w_keep = compute_cross_attn_preservation_mask(
            ca.reshape(2, gh * gw, 2), torch.tensor([1.0, 0.0]), gh, gw, gh, gw
        )
        self.assertEqual(tuple(w_keep.shape), (1, 2, 1, gh, gw))
        self.assertGreater(float(w_keep[0, 0, 0, 2, 1].item()), 0.75)
        self.assertLess(float(w_keep[0, 0, 0, 2, 6].item()), 0.25)
        # Hard scene cut (all tokens novel -> w_shared = 0): W_keep == 0 everywhere automatically
        w_cut = compute_cross_attn_preservation_mask(
            ca.reshape(2, gh * gw, 2), torch.tensor([0.0, 0.0]), gh, gw, gh, gw
        )
        self.assertAlmostEqual(float(w_cut.max().item()), 0.0, places=5)

        # 2. Trust-Region Proximal Projection: 0 motion freeze when <= r_j, exact pull-back on spikes, 0 pull on new region
        prev_win = torch.zeros(1, 3, 4, 4, 4)
        prev_win[:, 1] = 0.5  # ||x1 - x0||_2 across 4 channels = 1.0
        prev_win[:, 2] = 1.0  # ||x2 - x1||_2 across 4 channels = 1.0 => delta_normal == 1.0 everywhere
        ref_f = prev_win[:, 2:3]

        # Normal smooth motion (||pred - ref|| = 0.8 <= 1.0 on frame 0, 1.8 <= 2.0 on frame 1) => exact zero change!
        pred_smooth = ref_f.repeat(1, 2, 1, 1, 1).clone()
        pred_smooth[:, 0] += 0.4  # norm = 0.8 <= 1.0
        pred_smooth[:, 1] += 0.9  # norm = 1.8 <= 2.0
        out_smooth, st_smooth = apply_switch_trust_region_projection(
            pred_smooth, ref_f, prev_win, torch.ones(1, 2, 1, 4, 4)
        )
        self.assertAlmostEqual(float((out_smooth - pred_smooth).abs().max().item()), 0.0, places=6)
        self.assertEqual(st_smooth["clamped_frac"], 0.0)

        # Explosion spike (norm = 10.0 on both frames): left half protected (W=1), right half new object (W=0)
        pred_spike = ref_f.repeat(1, 2, 1, 1, 1) + 5.0  # norm = sqrt(4 * 25) = 10.0
        mask_split = torch.zeros(1, 2, 1, 4, 4)
        mask_split[..., :2] = 1.0
        out_spike, st_spike = apply_switch_trust_region_projection(pred_spike, ref_f, prev_win, mask_split)
        # Protected pixels pulled back strictly to r_1 = 1.0 (frame 0) and r_2 = 2.0 (frame 1)!
        prot_d0 = float((out_spike[0, 0, :, 0, 0] - ref_f[0, 0, :, 0, 0]).norm().item())
        prot_d1 = float((out_spike[0, 1, :, 0, 0] - ref_f[0, 0, :, 0, 0]).norm().item())
        free_d0 = float((out_spike[0, 0, :, 0, 3] - ref_f[0, 0, :, 0, 3]).norm().item())
        self.assertAlmostEqual(prot_d0, 1.0, places=4)
        self.assertAlmostEqual(prot_d1, 2.0, places=4)
        # New-object pixels untouched (full 10.0 energy preserved)!
        self.assertAlmostEqual(free_d0, 10.0, places=4)
        self.assertGreater(st_spike["mean_alpha"], 0.3)

        # 3. End-to-end Self-Forcing & LongLive tests for Arm A (cut_bridge) & Arm B (trust_region_cut)
        fs = 16
        for bb, sink_sz, loc_sz, rope_m, recache in [
            ("selfforcing", 1, 6, "relativistic", False),
            ("longlive", 1, 4, "native_absolute", True),
        ]:
            for mode_name, expect_tr in [("cut_bridge", 0), ("trust_region_cut", 2)]:
                args = _make_args(backbone=bb, sink_size=sink_sz, local_attn_size=loc_sz, recache=recache)
                gen = _TinyGeneratorWrapper(sink_size=sink_sz, local_attn_size=loc_sz, frame_seqlen=fs)
                pipe = InteractiveCausalInferencePipeline(
                    args, device=torch.device("cpu"), generator=gen, text_encoder=_TinyTextEncoder(), vae=_TinyVAE()
                )
                es_v5 = EntitySinkConfig.from_dict(
                    {},
                    preset=mode_name,
                    c_max=loc_sz * fs,
                    frame_seqlen=fs,
                    grid_h=4,
                    grid_w=4,
                    sink_frames=sink_sz,
                    local_attn_size=loc_sz,
                    rope_max_frames=16,
                    rope_mode=rope_m,
                    b_ent=12,
                    b_dorm=24,
                    m_min=2,
                    m_max=8,
                    probe_layers=(0, 1),
                )
                torch.manual_seed(321)
                vid, _ = pipe.inference_interactive(
                    noise=torch.randn(1, 10, 4, 8, 8),
                    text_prompts_list=[
                        ["A young wizard in a stone chamber waves a wooden wand."],
                        ["The young wizard in the stone chamber smiles as a green dragon flies in."],
                    ],
                    switch_frame_indices=[4],
                    entity_cfg=es_v5,
                    return_latents=True,
                )
                self.assertTrue(torch.isfinite(vid).all())
                tel = pipe.last_telemetry
                self.assertEqual(int(tel["bridge_cut_flushes"]), 1)
                self.assertEqual(int(tel["switch_trust_region_calls"]), expect_tr)
                self.assertEqual(int(tel["lse_split_attn_calls"]), 0)
                self.assertEqual(int(tel["zero_lag_t750_reanchor_calls"]), 0)
                self.assertLessEqual(int(tel["max_active_kv_tokens"]), loc_sz * fs)

    def test_block_schedule_validation(self) -> None:
        self.assertEqual(build_block_schedule(9, 3, independent_first_frame=False), [3, 3, 3])
        self.assertEqual(build_block_schedule(7, 3, independent_first_frame=True), [1, 3, 3])
        with self.assertRaises(ValueError):
            build_block_schedule(8, 3, independent_first_frame=False)


if __name__ == "__main__":
    unittest.main()
