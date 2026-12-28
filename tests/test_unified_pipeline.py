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
from wan.modules.causal_model import CausalWanModel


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
            "configs/selfforcing/single_60s.yaml",
            "configs/longlive/interactive_60s.yaml",
            "configs/longlive/single_60s.yaml",
        ):
            cfg = load_yaml_config(str(ROOT / rel))
            self.assertIn(cfg.backbone, ("selfforcing", "longlive"))
            self.assertEqual(len(cfg.denoising_step_list), 4)
            if cfg.mode == "interactive":
                es_lr = _build_entity_config(cfg, "looped_readiness")
                self.assertIsNotNone(es_lr)
                self.assertTrue(es_lr.use_looped_readiness)
                self.assertIsNone(_build_entity_config(cfg, "stock"))

    def test_block_schedule_validation(self) -> None:
        self.assertEqual(build_block_schedule(9, 3, independent_first_frame=False), [3, 3, 3])
        self.assertEqual(build_block_schedule(7, 3, independent_first_frame=True), [1, 3, 3])
        with self.assertRaises(ValueError):
            build_block_schedule(8, 3, independent_first_frame=False)


if __name__ == "__main__":
    unittest.main()
