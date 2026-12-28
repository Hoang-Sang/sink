# Adopted from https://github.com/guandeh17/Self-Forcing & https://github.com/YoungRaeKimm/MemRoPE
# Unified base causal inference pipeline for Self-Forcing and LongLive checkpoints.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import List, Optional

import torch
import torch.distributed as dist

from utils.checkpoint import unwrap_wan_model
from utils.memory import get_cuda_free_memory_gb, gpu, move_model_to_device_with_memory_preservation
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper


def build_block_schedule(
    num_frames: int,
    num_frame_per_block: int,
    independent_first_frame: bool = False,
) -> List[int]:
    """Compute block frame schedule matching both Self-Forcing and LongLive."""
    if num_frames <= 0:
        raise ValueError(f"num_frames must be > 0, got {num_frames}")
    if num_frame_per_block <= 0:
        raise ValueError(f"num_frame_per_block must be > 0, got {num_frame_per_block}")
    if independent_first_frame:
        rem = num_frames - 1
        if rem < 0 or rem % num_frame_per_block != 0:
            raise ValueError(
                f"With independent_first_frame=True, num_frames - 1 ({rem}) must be divisible by "
                f"num_frame_per_block ({num_frame_per_block})."
            )
        return [1] + [num_frame_per_block] * (rem // num_frame_per_block)
    if num_frames % num_frame_per_block != 0:
        raise ValueError(
            f"num_frames ({num_frames}) must be divisible by num_frame_per_block ({num_frame_per_block})."
        )
    return [num_frame_per_block] * (num_frames // num_frame_per_block)


def flush_local_kv_cache(kv_cache_list: List[dict], keep_tokens: int, bridge_tokens: int = 0) -> None:
    """Flush stale rolling `K_local` tokens beyond `keep_tokens` on a camera-cut prompt switch."""
    keep = max(0, int(keep_tokens))
    bridge = max(0, int(bridge_tokens))
    for blk_cache in kv_cache_list:
        cur_loc = int(blk_cache["local_end_index"].item())
        cap = int(blk_cache["k"].shape[1])
        keep_eff = min(cur_loc, keep)
        avail_local = max(0, cur_loc - keep_eff)
        take_bridge = min(bridge, avail_local, max(0, cap - keep_eff))
        if take_bridge > 0:
            src_start = cur_loc - take_bridge
            if src_start != keep_eff:
                blk_cache["k"][:, keep_eff : keep_eff + take_bridge] = (
                    blk_cache["k"][:, src_start:cur_loc].clone()
                )
                blk_cache["v"][:, keep_eff : keep_eff + take_bridge] = (
                    blk_cache["v"][:, src_start:cur_loc].clone()
                )
        new_loc = keep_eff + take_bridge
        blk_cache["local_end_index"].fill_(new_loc)
        if new_loc < cap:
            blk_cache["k"][:, new_loc:].zero_()
            blk_cache["v"][:, new_loc:].zero_()


class CausalInferencePipeline(torch.nn.Module):
    """Unified single-prompt streaming pipeline supporting both Self-Forcing and LongLive."""

    def __init__(
        self,
        args,
        device: torch.device,
        generator: Optional[WanDiffusionWrapper] = None,
        text_encoder: Optional[WanTextEncoder] = None,
        vae: Optional[WanVAEWrapper] = None,
        low_ram_cpu_t5: bool = False,
        model_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        model_name = getattr(args, "model_name", "Wan2.1-T2V-1.3B")
        model_kwargs = dict(getattr(args, "model_kwargs", {}) or {})
        self.generator = (
            WanDiffusionWrapper(model_name=model_name, is_causal=True, **model_kwargs)
            if generator is None
            else generator
        )
        self.text_encoder = (
            WanTextEncoder(model_name=model_name, low_ram_cpu=low_ram_cpu_t5, out_device=device, out_dtype=model_dtype)
            if text_encoder is None
            else text_encoder
        )
        self.vae = WanVAEWrapper(model_name=model_name) if vae is None else vae

        self.scheduler = self.generator.get_scheduler()
        self.denoising_step_list = torch.tensor(args.denoising_step_list, dtype=torch.long)
        if getattr(args, "warp_denoising_step", True):
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        core = unwrap_wan_model(self.generator.model)
        self.num_transformer_blocks = len(core.blocks)
        self.num_heads = int(getattr(core, "num_heads", 12))
        self.head_dim = int(getattr(core, "dim", 1536)) // self.num_heads
        self.text_len = int(getattr(core, "text_len", 512))
        self.frame_seq_length = int(getattr(args, "frame_seq_length", 1560))

        self.kv_cache1 = None
        self.crossattn_cache = None
        self.args = args
        self.backbone = str(getattr(args, "backbone", "longlive" if getattr(args, "adapter", None) else "selfforcing"))
        self.num_frame_per_block = int(getattr(args, "num_frame_per_block", 3))
        self.independent_first_frame = bool(getattr(args, "independent_first_frame", False))
        self.local_attn_size = int(getattr(args.model_kwargs, "local_attn_size", 12))
        self.global_sink = bool(getattr(args, "global_sink", True))
        self.recache_after_switch = bool(
            getattr(args, "recache_after_switch", self.backbone.lower() == "longlive")
        )

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"[Pipeline] backbone={self.backbone} | block={self.num_frame_per_block}f | "
                f"local_attn={self.local_attn_size}f | sink={getattr(args.model_kwargs, 'sink_size', 0)}f"
            )

        core.num_frame_per_block = self.num_frame_per_block
        core.independent_first_frame = self.independent_first_frame

    def _initialize_kv_cache(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        kv_cache_size_override: Optional[int] = None,
    ) -> None:
        if kv_cache_size_override is not None:
            kv_cache_size = kv_cache_size_override
        elif self.local_attn_size != -1:
            kv_cache_size = self.local_attn_size * self.frame_seq_length
        else:
            kv_cache_size = 21 * self.frame_seq_length

        self.kv_cache1 = [
            {
                "k": torch.zeros([batch_size, kv_cache_size, self.num_heads, self.head_dim], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, self.num_heads, self.head_dim], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device),
            }
            for _ in range(self.num_transformer_blocks)
        ]

    def _initialize_crossattn_cache(self, batch_size: int, dtype: torch.dtype, device: torch.device) -> None:
        self.crossattn_cache = [
            {
                "k": torch.zeros([batch_size, self.text_len, self.num_heads, self.head_dim], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, self.text_len, self.num_heads, self.head_dim], dtype=dtype, device=device),
                "is_init": False,
            }
            for _ in range(self.num_transformer_blocks)
        ]

    def _set_all_modules_max_attention_size(self, local_attn_size_value: int) -> None:
        target_size = 21 * self.frame_seq_length if local_attn_size_value == -1 else int(local_attn_size_value) * self.frame_seq_length
        core = unwrap_wan_model(self.generator.model)
        core.local_attn_size = local_attn_size_value
        for module in core.modules():
            if hasattr(module, "max_attention_size"):
                setattr(module, "max_attention_size", target_size)

    def _recache_after_switch(self, output: torch.Tensor, current_start_frame: int, new_conditional_dict: dict) -> None:
        """Refresh K_local under the new prompt (protecting K_sink when global_sink=True), matching LongLive."""
        if not self.global_sink:
            for cache in self.kv_cache1:
                cache["k"].zero_()
                cache["v"].zero_()
        for blk in self.crossattn_cache:
            blk["k"].zero_()
            blk["v"].zero_()
            blk["is_init"] = False

        if current_start_frame == 0:
            return

        num_recache_frames = (
            current_start_frame if self.local_attn_size == -1 else min(self.local_attn_size, current_start_frame)
        )
        recache_start_frame = current_start_frame - num_recache_frames
        frames_to_recache = output[:, recache_start_frame:current_start_frame]
        target_device = next(self.generator.parameters()).device
        if frames_to_recache.device != target_device:
            frames_to_recache = frames_to_recache.to(target_device)

        batch_size = frames_to_recache.shape[0]
        context_noise = int(getattr(self.args, "context_noise", 0))
        context_timestep = torch.ones([batch_size, num_recache_frames], device=target_device, dtype=torch.int64) * context_noise

        with torch.no_grad():
            self.generator(
                noisy_image_or_video=frames_to_recache,
                conditional_dict=new_conditional_dict,
                timestep=context_timestep,
                kv_cache=self.kv_cache1,
                crossattn_cache=self.crossattn_cache,
                current_start=recache_start_frame * self.frame_seq_length,
                sink_recache_after_switch=not self.global_sink,
            )

        for blk in self.crossattn_cache:
            blk["k"].zero_()
            blk["v"].zero_()
            blk["is_init"] = False

    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: List[str],
        return_latents: bool = False,
        low_memory: bool = False,
        generator: Optional[torch.Generator] = None,
    ):
        """Single-prompt streaming generation (5s / 30s / 60s+ VBench evaluation)."""
        batch_size, num_output_frames, num_channels, height, width = noise.shape
        all_num_frames = build_block_schedule(
            num_frames=num_output_frames,
            num_frame_per_block=self.num_frame_per_block,
            independent_first_frame=self.independent_first_frame,
        )

        conditional_dict = self.text_encoder(text_prompts=text_prompts)
        if low_memory and not getattr(self.text_encoder, "_keep_on_cpu", False):
            move_model_to_device_with_memory_preservation(
                self.text_encoder, target_device=torch.device("cpu"), preserved_memory_gb=6
            )

        output_device = torch.device("cpu") if low_memory else noise.device
        output = torch.zeros([batch_size, num_output_frames, num_channels, height, width], device=output_device, dtype=noise.dtype)

        kv_cache_size = (
            self.local_attn_size * self.frame_seq_length
            if self.local_attn_size != -1
            else num_output_frames * self.frame_seq_length
        )
        self._initialize_kv_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device, kv_cache_size_override=kv_cache_size)
        self._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        self._set_all_modules_max_attention_size(self.local_attn_size)

        context_noise = int(getattr(self.args, "context_noise", 0))
        current_start_frame = 0

        for cur_num_frames in all_num_frames:
            noisy_input = noise[:, current_start_frame : current_start_frame + cur_num_frames]
            for step_idx, current_timestep in enumerate(self.denoising_step_list):
                timestep = torch.ones([batch_size, cur_num_frames], device=noise.device, dtype=torch.int64) * current_timestep
                _, denoised_pred = self.generator(
                    noisy_image_or_video=noisy_input,
                    conditional_dict=conditional_dict,
                    timestep=timestep,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                )
                if step_idx < len(self.denoising_step_list) - 1:
                    next_t = self.denoising_step_list[step_idx + 1]
                    pred_flat = denoised_pred.flatten(0, 1)
                    if generator is not None:
                        step_noise = torch.randn(pred_flat.shape, generator=generator, device="cpu", dtype=pred_flat.dtype).to(
                            pred_flat.device
                        )
                    else:
                        step_noise = torch.randn_like(pred_flat)
                    noisy_input = self.scheduler.add_noise(
                        pred_flat,
                        step_noise,
                        next_t * torch.ones([batch_size * cur_num_frames], device=noise.device, dtype=torch.long),
                    ).unflatten(0, denoised_pred.shape[:2])

            output[:, current_start_frame : current_start_frame + cur_num_frames] = denoised_pred.to(output.device)
            context_timestep = torch.ones([batch_size, cur_num_frames], device=noise.device, dtype=torch.int64) * context_noise
            self.generator(
                noisy_image_or_video=denoised_pred,
                conditional_dict=conditional_dict,
                timestep=context_timestep,
                kv_cache=self.kv_cache1,
                crossattn_cache=self.crossattn_cache,
                current_start=current_start_frame * self.frame_seq_length,
            )
            current_start_frame += cur_num_frames

        vae_chunk = int(getattr(self.args, "vae_chunk_size", 120))
        video = self.vae.decode_to_pixel(output.to(noise.device), use_cache=False, chunk_size=vae_chunk)
        video = (video * 0.5 + 0.5).clamp(0, 1)
        if return_latents:
            return video, output
        return video
