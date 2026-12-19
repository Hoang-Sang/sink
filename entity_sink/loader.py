"""Shared dtype-safe attention fallback, low-RAM checkpoint loader, and MP4 writer."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch


def select_model_dtype(device: torch.device) -> torch.dtype:
    """Use bfloat16 on Ampere+ (sm>=8.0) and float16 on Turing/Volta/Pascal (e.g. Kaggle T4)."""
    if device.type == "cuda" and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def install_sdpa_dtype_safe_fallback(force_sdpa: bool = False) -> bool:
    """Ensure Wan attention uses q.dtype cleanly under PyTorch SDPA when flash_attn is absent.

    Fixes `Anchor-Forcing/wan/modules/attention.py` returning hardcoded `bfloat16`
    on Turing/T4 (`float16`) GPUs and propagates the patched symbol to already-imported
    Wan modules (`causal_model`, `model`, `clip`).
    """
    import torch.nn.functional as F
    import wan.modules.attention as wan_attn

    fa2_ok = getattr(wan_attn, "FLASH_ATTN_2_AVAILABLE", False) and hasattr(
        getattr(wan_attn, "flash_attn", None), "flash_attn_varlen_func"
    )
    fa3_ok = getattr(wan_attn, "FLASH_ATTN_3_AVAILABLE", False) and hasattr(
        getattr(wan_attn, "flash_attn_interface", None), "flash_attn_varlen_func"
    )
    if (fa2_ok or fa3_ok) and not force_sdpa:
        return False

    wan_attn.FLASH_ATTN_2_AVAILABLE = False
    wan_attn.FLASH_ATTN_3_AVAILABLE = False

    def _sdpa_dtype_safe_attention(
        q,
        k,
        v,
        q_lens=None,
        k_lens=None,
        dropout_p=0.0,
        softmax_scale=None,
        q_scale=None,
        causal=False,
        window_size=(-1, -1),
        deterministic=False,
        dtype=None,
        fa_version=None,
        **kwargs,
    ):
        target_dtype = q.dtype if q.dtype in (torch.float16, torch.bfloat16, torch.float32) else (dtype or torch.float16)
        q_in = q.transpose(1, 2).to(target_dtype)
        k_in = k.transpose(1, 2).to(target_dtype)
        v_in = v.transpose(1, 2).to(target_dtype)
        if q_scale is not None:
            q_in = q_in * q_scale
        out = F.scaled_dot_product_attention(
            q_in, k_in, v_in, attn_mask=None, is_causal=causal, dropout_p=dropout_p, scale=softmax_scale
        )
        return out.transpose(1, 2).contiguous().to(q.dtype)

    def _sdpa_flash_wrapper(q, k, v, **kw):
        kw.pop("version", None)
        return _sdpa_dtype_safe_attention(q, k, v, **kw)

    wan_attn.attention = _sdpa_dtype_safe_attention
    wan_attn.flash_attention = _sdpa_flash_wrapper

    for mod_name, attr_name, fn in [
        ("wan.modules.model", "flash_attention", _sdpa_flash_wrapper),
        ("wan.modules.causal_model", "attention", _sdpa_dtype_safe_attention),
        ("wan.modules.clip", "flash_attention", _sdpa_flash_wrapper),
    ]:
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, attr_name):
            setattr(mod, attr_name, fn)
    return True


class LowMemWanTextEncoder(torch.nn.Module):
    """CPU-resident BF16 umT5-XXL loader via meta + mmap + assign=True (~11.4 GB RAM, 0 GB VRAM)."""

    def __init__(
        self,
        out_device: torch.device,
        out_dtype: torch.dtype,
        t5_ckpt_path: str = "wan_models/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth",
        tokenizer_path: str = "wan_models/Wan2.1-T2V-1.3B/google/umt5-xxl/",
    ) -> None:
        super().__init__()
        from wan.modules.t5 import umt5_xxl
        from wan.modules.tokenizers import HuggingfaceTokenizer

        self._keep_on_cpu = True
        self.out_device = out_device
        self.out_dtype = out_dtype

        self.text_encoder = umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=torch.bfloat16,
            device=torch.device("meta"),
        ).eval().requires_grad_(False)

        try:
            t5_sd = torch.load(t5_ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        except TypeError:
            t5_sd = torch.load(t5_ckpt_path, map_location="cpu", weights_only=False)

        try:
            self.text_encoder.load_state_dict(t5_sd, assign=True)
        except TypeError:
            self.text_encoder = umt5_xxl(
                encoder_only=True,
                return_tokenizer=False,
                dtype=torch.bfloat16,
                device=torch.device("cpu"),
            ).eval().requires_grad_(False)
            self.text_encoder.load_state_dict(t5_sd)
        del t5_sd
        gc.collect()

        self.tokenizer = HuggingfaceTokenizer(
            name=tokenizer_path, seq_len=512, clean="whitespace"
        )

    def to(self, *args, **kwargs):
        # Keep massive 5B umT5 weights on CPU even when pipeline.to(...) is called
        return self

    def forward(self, text_prompts):
        ids, mask = self.tokenizer(text_prompts, return_mask=True, add_special_tokens=True)
        seq_lens = mask.gt(0).sum(dim=1).long()
        with torch.no_grad():
            context = self.text_encoder(ids, mask)
        for u, v in zip(context, seq_lens):
            u[v:] = 0.0
        return {"prompt_embeds": context.to(device=self.out_device, dtype=self.out_dtype)}


def patch_peft_torchao_compat() -> bool:
    """Guard peft against incompatible preinstalled torchao (e.g. Kaggle torchao==0.10.0 vs peft>=0.16 check)."""
    import importlib

    try:
        piu = importlib.import_module("peft.import_utils")
    except Exception:
        return False
    orig_fn = getattr(piu, "is_torchao_available", None)
    if not callable(orig_fn):
        return False

    def _safe_is_torchao_available() -> bool:
        try:
            return bool(orig_fn())
        except Exception:
            return False

    piu.is_torchao_available = _safe_is_torchao_available
    for mn in (
        "peft.tuners.lora.torchao",
        "peft.tuners.lora.model",
        "peft.tuners.lora.config",
        "peft.tuners.tuners_utils",
        "peft.mapping_func",
    ):
        try:
            m = importlib.import_module(mn)
            if hasattr(m, "is_torchao_available"):
                setattr(m, "is_torchao_available", _safe_is_torchao_available)
            if hasattr(m, "dispatch_torchao") and hasattr(m.dispatch_torchao, "__globals__"):
                m.dispatch_torchao.__globals__["is_torchao_available"] = _safe_is_torchao_available
        except Exception:
            pass
    for mname, mobj in list(sys.modules.items()):
        if mname.startswith("peft.") and mobj is not None:
            if hasattr(mobj, "is_torchao_available"):
                try:
                    setattr(mobj, "is_torchao_available", _safe_is_torchao_available)
                except Exception:
                    pass
            if hasattr(mobj, "dispatch_torchao") and hasattr(mobj.dispatch_torchao, "__globals__"):
                try:
                    mobj.dispatch_torchao.__globals__["is_torchao_available"] = _safe_is_torchao_available
                except Exception:
                    pass
    return True


def load_anchor_forcing_pipeline(
    config,
    device: torch.device,
    af_root: Optional[str] = None,
    model_dtype: Optional[torch.dtype] = None,
    force_cpu_t5: Optional[bool] = None,
):
    """Load Anchor-Forcing sequentially to avoid CPU RAM OOM (>30 GB) and T4 VRAM OOM."""
    resolved_root = os.path.abspath(af_root) if af_root else str(Path(__file__).resolve().parents[1])
    if resolved_root not in sys.path:
        sys.path.insert(0, resolved_root)
    os.chdir(resolved_root)

    import peft
    from pipeline.interactive_causal_inference import InteractiveCausalInferencePipeline
    from utils.lora_utils import configure_lora_for_model
    from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper

    install_sdpa_dtype_safe_fallback()

    if model_dtype is None:
        model_dtype = select_model_dtype(device)

    total_vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    use_cpu_t5 = (total_vram_gb < 32.0) if force_cpu_t5 is None else bool(force_cpu_t5)

    # 1. Generator first, cast to half/bf16 immediately to cut RAM in half before loading T5
    gen = WanDiffusionWrapper(**getattr(config, "model_kwargs", {}), is_causal=True).to(dtype=model_dtype)
    gc.collect()

    gen_ckpt = getattr(config, "generator_ckpt", None)
    if gen_ckpt and os.path.exists(str(gen_ckpt)):
        try:
            sd = torch.load(gen_ckpt, map_location="cpu", weights_only=False, mmap=True)
        except TypeError:
            sd = torch.load(gen_ckpt, map_location="cpu", weights_only=False)
        raw = sd["generator_ema" if getattr(config, "use_ema", False) else "generator"]
        cleaned = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in raw.items()}
        del sd, raw
        gen.load_state_dict(cleaned, strict=False)
        del cleaned
        gc.collect()
    else:
        raise FileNotFoundError(f"Base generator checkpoint not found: {gen_ckpt}")

    lora_enabled = False
    if getattr(config, "adapter", None) and configure_lora_for_model is not None:
        patch_peft_torchao_compat()
        gen.model = configure_lora_for_model(
            gen.model, model_name="generator", lora_config=config.adapter, is_main_process=True
        )
        lora_ckpt = getattr(config, "lora_ckpt", None)
        if lora_ckpt and os.path.exists(str(lora_ckpt)):
            lsd = torch.load(lora_ckpt, map_location="cpu", weights_only=False)
            if isinstance(lsd, dict) and "generator_lora" in lsd:
                peft.set_peft_model_state_dict(gen.model, lsd["generator_lora"])
            else:
                peft.set_peft_model_state_dict(gen.model, lsd)
            del lsd
            gc.collect()
        lora_enabled = True

    # 2. VAE (kept on CPU until chunked decode on <20 GB GPUs)
    vae = WanVAEWrapper().to(dtype=model_dtype)
    gc.collect()

    # 3. Text Encoder (meta + mmap + assign=True on CPU for <32 GB GPUs)
    if use_cpu_t5:
        txt = LowMemWanTextEncoder(out_device=device, out_dtype=model_dtype)
    else:
        txt = WanTextEncoder().to(dtype=model_dtype)

    pipeline = InteractiveCausalInferencePipeline(
        config, device=device, generator=gen, text_encoder=txt, vae=vae
    )
    pipeline.is_lora_enabled = lora_enabled
    pipeline.generator.to(device=device, dtype=model_dtype)
    if total_vram_gb < 20.0:
        pipeline.vae.to(device="cpu", dtype=model_dtype)
    else:
        pipeline.vae.to(device=device, dtype=model_dtype)

    if not getattr(pipeline.text_encoder, "_keep_on_cpu", False):
        pipeline.text_encoder.to(device=device, dtype=model_dtype)

    return pipeline


def run_baseline_interactive(
    pipeline,
    noise: torch.Tensor,
    text_prompts_list: List[List[str]],
    switch_frame_indices: List[int],
    low_memory: bool = False,
    vae_chunk_frames: int = 15,
):
    """Run unmodified Anchor-Forcing `pipeline.inference(...)` safely on low-VRAM GPUs.

    Wraps `pipeline.vae.decode_to_pixel` only for the duration of this call (restored in
    `finally:`) so chunked causal VAE decoding and generator offloading match low-VRAM GPUs
    such as Kaggle Tesla T4 without modifying any baseline pipeline files.
    """
    try:
        vae_param = next(pipeline.vae.parameters())
        orig_vae_device = vae_param.device
    except StopIteration:
        orig_vae_device = noise.device

    need_low_vram_decode = bool(low_memory) or (orig_vae_device != noise.device)
    if not need_low_vram_decode:
        return pipeline.inference(
            noise=noise,
            text_prompts_list=text_prompts_list,
            switch_frame_indices=switch_frame_indices,
            low_memory=low_memory,
        )

    orig_decode = pipeline.vae.decode_to_pixel

    def _low_mem_decode_wrapper(latent: torch.Tensor, use_cache: bool = False):
        target_device = noise.device
        pipeline.kv_cache1 = None
        pipeline.crossattn_cache = None
        if target_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        offloaded_gen = False
        if target_device.type == "cuda" and torch.cuda.is_available():
            try:
                from utils.memory import get_cuda_free_memory_gb
                if get_cuda_free_memory_gb(target_device) < 6.0 and hasattr(pipeline.generator, "to"):
                    pipeline.generator.to("cpu")
                    torch.cuda.empty_cache()
                    offloaded_gen = True
            except Exception:
                pass

        if hasattr(pipeline.vae, "to"):
            pipeline.vae.to(device=target_device)

        vae_inner = getattr(pipeline.vae, "model", None)
        num_frames = int(latent.shape[1])
        if (
            int(latent.shape[0]) == 1
            and vae_inner is not None
            and hasattr(vae_inner, "cached_decode")
            and num_frames > vae_chunk_frames
        ):
            if hasattr(vae_inner, "clear_cache"):
                vae_inner.clear_cache()
            decoded_chunks = []
            for start_f in range(0, num_frames, vae_chunk_frames):
                chunk = latent[:, start_f : min(num_frames, start_f + vae_chunk_frames)].to(target_device)
                decoded_chunks.append(orig_decode(chunk, use_cache=True).cpu())
            if hasattr(vae_inner, "clear_cache"):
                vae_inner.clear_cache()
            video = torch.cat(decoded_chunks, dim=1)
        else:
            video = orig_decode(latent.to(target_device), use_cache=use_cache)
            if offloaded_gen or orig_vae_device.type == "cpu":
                video = video.cpu()

        if offloaded_gen or orig_vae_device != target_device:
            if hasattr(pipeline.vae, "to"):
                pipeline.vae.to(orig_vae_device)
            if target_device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if offloaded_gen and hasattr(pipeline.generator, "to"):
                pipeline.generator.to(device=target_device)
        return video

    pipeline.vae.decode_to_pixel = _low_mem_decode_wrapper
    try:
        return pipeline.inference(
            noise=noise,
            text_prompts_list=text_prompts_list,
            switch_frame_indices=switch_frame_indices,
            low_memory=low_memory,
        )
    finally:
        pipeline.vae.decode_to_pixel = orig_decode


def save_video_mp4_safe(path: str, frames_thwc, fps: int = 16) -> None:
    """Atomically write THWC uint8 frames to MP4 (.tmp.mp4 -> os.replace) with multi-backend fallback."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = (
        frames_thwc.detach().cpu().to(torch.uint8).numpy()
        if isinstance(frames_thwc, torch.Tensor)
        else np.asarray(frames_thwc, dtype=np.uint8)
    )
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    tmp_path = path + ".tmp.mp4"
    if os.path.exists(tmp_path):
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    try:
        import imageio.v3 as iio
        iio.imwrite(tmp_path, arr, fps=fps, codec="libx264")
        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 1024:
            os.replace(tmp_path, path)
            return
    except Exception:
        pass
    try:
        import imageio
        writer = imageio.get_writer(tmp_path, fps=fps, codec="libx264")
        try:
            for frame in arr:
                writer.append_data(frame)
        finally:
            writer.close()
        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 1024:
            os.replace(tmp_path, path)
            return
    except Exception:
        pass
    from torchvision.io import write_video
    write_video(tmp_path, torch.from_numpy(arr), fps=fps)
    os.replace(tmp_path, path)
