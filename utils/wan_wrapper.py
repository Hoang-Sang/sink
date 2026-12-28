# Adopted from https://github.com/guandeh17/Self-Forcing & https://github.com/YoungRaeKimm/MemRoPE
# Unified Wan2.1-T2V-1.3B inference wrappers for both Self-Forcing and LongLive checkpoints.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
import os
import types
from typing import List, Optional

import torch

from utils.scheduler import FlowMatchScheduler, SchedulerInterface
from wan.modules.causal_model import CausalWanModel
from wan.modules.model import WanModel
from wan.modules.t5 import umt5_xxl
from wan.modules.tokenizers import HuggingfaceTokenizer


def resolve_wan_model_dir(model_name: str = "Wan2.1-T2V-1.3B") -> str:
    """Locate local Wan2.1-T2V-1.3B weights across standard checkpoint directories."""
    if os.path.isdir(model_name):
        return model_name
    for prefix in ("checkpoints", "wan_models", "."):
        cand = os.path.join(prefix, model_name)
        if os.path.isdir(cand):
            return cand
    return os.path.join("checkpoints", model_name)


class WanTextEncoder(torch.nn.Module):
    """umT5-XXL encoder supporting standard GPU residency or low-RAM CPU meta+mmap loading."""

    def __init__(
        self,
        model_name: str = "Wan2.1-T2V-1.3B",
        low_ram_cpu: bool = False,
        out_device: Optional[torch.device] = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        model_dir = resolve_wan_model_dir(model_name)
        t5_ckpt = os.path.join(model_dir, "models_t5_umt5-xxl-enc-bf16.pth")
        tok_dir = os.path.join(model_dir, "google", "umt5-xxl")

        self._keep_on_cpu = bool(low_ram_cpu)
        self.out_device = out_device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.out_dtype = out_dtype

        if low_ram_cpu:
            self.text_encoder = (
                umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=torch.bfloat16, device=torch.device("meta"))
                .eval()
                .requires_grad_(False)
            )
            try:
                t5_sd = torch.load(t5_ckpt, map_location="cpu", weights_only=False, mmap=True)
            except TypeError:
                t5_sd = torch.load(t5_ckpt, map_location="cpu", weights_only=False)
            try:
                self.text_encoder.load_state_dict(t5_sd, assign=True)
            except TypeError:
                self.text_encoder = (
                    umt5_xxl(
                        encoder_only=True, return_tokenizer=False, dtype=torch.bfloat16, device=torch.device("cpu")
                    )
                    .eval()
                    .requires_grad_(False)
                )
                self.text_encoder.load_state_dict(t5_sd)
            del t5_sd
            gc.collect()
        else:
            self.text_encoder = (
                umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=torch.float32, device=torch.device("cpu"))
                .eval()
                .requires_grad_(False)
            )
            self.text_encoder.load_state_dict(torch.load(t5_ckpt, map_location="cpu", weights_only=False))
            if torch.cuda.is_available():
                self.text_encoder = self.text_encoder.cuda()

        self.tokenizer = HuggingfaceTokenizer(name=tok_dir, seq_len=512, clean="whitespace")

    def to(self, *args, **kwargs):
        if self._keep_on_cpu:
            return self
        return super().to(*args, **kwargs)

    @property
    def device(self) -> torch.device:
        if self._keep_on_cpu:
            return torch.device("cpu")
        return next(self.text_encoder.parameters()).device

    def forward(self, text_prompts: List[str]) -> dict:
        ids, mask = self.tokenizer(text_prompts, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        with torch.no_grad():
            context = self.text_encoder(ids, mask)
        for u, v in zip(context, seq_lens):
            u[v:] = 0.0
        if self._keep_on_cpu:
            context = context.to(device=self.out_device, dtype=self.out_dtype)
        return {"prompt_embeds": context}


class WanVAEWrapper(torch.nn.Module):
    """Wan2.1 3D-VAE wrapper with memory-safe chunked decoding for 60s+ videos."""

    def __init__(self, model_name: str = "Wan2.1-T2V-1.3B"):
        super().__init__()
        mean = [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
        ]
        std = [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
        ]
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)

        from wan.modules.vae import _video_vae

        vae_path = os.path.join(resolve_wan_model_dir(model_name), "Wan2.1_VAE.pth")
        self.model = _video_vae(pretrained_path=vae_path, z_dim=16).eval().requires_grad_(False)

    def encode_to_latent(self, pixel: torch.Tensor) -> torch.Tensor:
        device, dtype = pixel.device, pixel.dtype
        scale = [self.mean.to(device=device, dtype=dtype), 1.0 / self.std.to(device=device, dtype=dtype)]
        output = [self.model.encode(u.unsqueeze(0), scale).float().squeeze(0) for u in pixel]
        return torch.stack(output, dim=0).permute(0, 2, 1, 3, 4)

    def decode_to_pixel(self, latent: torch.Tensor, use_cache: bool = False, chunk_size: int = 60) -> torch.Tensor:
        zs = latent.permute(0, 2, 1, 3, 4)
        if use_cache:
            assert latent.shape[0] == 1, "Batch size must be 1 when using cache"

        vae_device = next(self.model.parameters()).device
        dtype = latent.dtype
        scale = [self.mean.to(device=vae_device, dtype=dtype), 1.0 / self.std.to(device=vae_device, dtype=dtype)]

        output = []
        for u in zs:
            num_frames = u.shape[1]
            if num_frames <= chunk_size:
                decode_fn = self.model.cached_decode if use_cache else self.model.decode
                decoded = decode_fn(u.unsqueeze(0).to(vae_device), scale).float().clamp_(-1, 1).squeeze(0).cpu()
            else:
                # Stream chunks continuously through WanVAE's causal 3D conv cache without
                # mid-video clear_cache() resets (which drop 3 frames per boundary and inject
                # a hard seam at every chunk boundary, e.g. f=477 on 240-frame videos).
                if not use_cache:
                    self.model.clear_cache()
                decoded_chunks = []
                for start_idx in range(0, num_frames, chunk_size):
                    end_idx = min(start_idx + chunk_size, num_frames)
                    chunk = u[:, start_idx:end_idx, :, :].to(vae_device)
                    decoded_chunk = self.model.cached_decode(chunk.unsqueeze(0), scale).float().clamp_(-1, 1).squeeze(0)
                    decoded_chunks.append(decoded_chunk.cpu())
                    del decoded_chunk, chunk
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                decoded = torch.cat(decoded_chunks, dim=1)
                if not use_cache:
                    self.model.clear_cache()
            output.append(decoded)

        return torch.stack(output, dim=0).permute(0, 2, 1, 3, 4)


class WanDiffusionWrapper(torch.nn.Module):
    """Unified Flow-Matching Wan2.1 causal generator wrapper for Self-Forcing and LongLive."""

    def __init__(
        self,
        model_name: str = "Wan2.1-T2V-1.3B",
        timestep_shift: float = 5.0,
        is_causal: bool = True,
        local_attn_size: int = 12,
        sink_size: int = 0,
    ):
        super().__init__()
        model_dir = resolve_wan_model_dir(model_name)
        if is_causal:
            self.model = CausalWanModel.from_pretrained(
                model_dir,
                local_attn_size=local_attn_size,
                sink_size=sink_size,
            )
        else:
            self.model = WanModel.from_pretrained(model_dir)
        self.model.eval()

        self.uniform_timestep = not is_causal
        self.scheduler = FlowMatchScheduler(shift=timestep_shift, sigma_min=0.0, extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)
        self.seq_len = 1560 * local_attn_size if local_attn_size > 21 else 32760
        self.post_init()

    def _convert_flow_pred_to_x0(self, flow_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        original_dtype = flow_pred.dtype
        flow_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(flow_pred.device),
            [flow_pred, xt, self.scheduler.sigmas, self.scheduler.timesteps],
        )
        timestep_id = torch.argmin((timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        return (xt - sigma_t * flow_pred).to(original_dtype)

    def forward(
        self,
        noisy_image_or_video: torch.Tensor,
        conditional_dict: dict,
        timestep: torch.Tensor,
        kv_cache: Optional[List[dict]] = None,
        crossattn_cache: Optional[List[dict]] = None,
        current_start: Optional[int] = None,
        cache_start: Optional[int] = None,
        sink_recache_after_switch: bool = False,
        entity_bank=None,
    ):
        prompt_embeds = conditional_dict["prompt_embeds"]
        input_timestep = timestep[:, 0] if self.uniform_timestep else timestep

        if kv_cache is not None:
            flow_pred = self.model(
                noisy_image_or_video.permute(0, 2, 1, 3, 4),
                t=input_timestep,
                context=prompt_embeds,
                seq_len=self.seq_len,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start=current_start,
                cache_start=cache_start,
                sink_recache_after_switch=sink_recache_after_switch,
                entity_bank=entity_bank,
            ).permute(0, 2, 1, 3, 4)
        else:
            flow_pred = self.model(
                noisy_image_or_video.permute(0, 2, 1, 3, 4),
                t=input_timestep,
                context=prompt_embeds,
                seq_len=self.seq_len,
                sink_recache_after_switch=sink_recache_after_switch,
                entity_bank=entity_bank,
            ).permute(0, 2, 1, 3, 4)

        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred=flow_pred.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1),
        ).unflatten(0, flow_pred.shape[:2])
        return flow_pred, pred_x0

    def get_scheduler(self) -> SchedulerInterface:
        scheduler = self.scheduler
        scheduler.convert_x0_to_noise = types.MethodType(SchedulerInterface.convert_x0_to_noise, scheduler)
        scheduler.convert_noise_to_x0 = types.MethodType(SchedulerInterface.convert_noise_to_x0, scheduler)
        scheduler.convert_velocity_to_x0 = types.MethodType(SchedulerInterface.convert_velocity_to_x0, scheduler)
        self.scheduler = scheduler
        return scheduler

    def post_init(self):
        self.get_scheduler()
