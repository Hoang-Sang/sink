"""Unified checkpoint loading (Self-Forcing & LongLive + LoRA), PEFT unwrap, and safe MP4 export."""

from __future__ import annotations

import gc
import importlib
import os
import sys
from typing import Optional

import numpy as np
import torch


def select_model_dtype(device: torch.device) -> torch.dtype:
    """Use bfloat16 on Ampere+ (sm>=8.0), float16 on older CUDA GPUs (e.g. T4), float32 on CPU."""
    if device.type == "cuda" and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def unwrap_wan_model(model):
    """Unwrap PEFT LoraModel / PeftModel / wrapper layers to reach the core `CausalWanModel`."""
    cur = model
    visited = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if hasattr(cur, "blocks"):
            return cur
        if hasattr(cur, "base_model") and cur.base_model is not cur:
            cur = cur.base_model
        elif hasattr(cur, "model") and cur.model is not cur:
            cur = cur.model
        else:
            break
    raise AttributeError("Could not locate `.blocks` on generator.model")


def patch_peft_torchao_compat() -> bool:
    """Guard PEFT against incompatible preinstalled torchao builds on Colab/Kaggle."""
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
        if mname.startswith("peft.") and mobj is not None and hasattr(mobj, "is_torchao_available"):
            try:
                setattr(mobj, "is_torchao_available", _safe_is_torchao_available)
            except Exception:
                pass
    return True


def load_generator_and_lora(pipeline, config, is_main_process: bool = True) -> None:
    """Load Self-Forcing (`generator_ema`) or LongLive (`generator` + PEFT `lora.pt`) cleanly."""
    gen_ckpt = getattr(config, "generator_ckpt", None)
    if gen_ckpt:
        if not os.path.exists(str(gen_ckpt)):
            raise FileNotFoundError(f"Generator checkpoint not found: {gen_ckpt}")
        try:
            state_dict = torch.load(gen_ckpt, map_location="cpu", weights_only=False, mmap=True)
        except TypeError:
            state_dict = torch.load(gen_ckpt, map_location="cpu", weights_only=False)

        use_ema = bool(getattr(config, "use_ema", False))
        if isinstance(state_dict, dict):
            if use_ema and "generator_ema" in state_dict:
                raw_sd = state_dict["generator_ema"]
            elif "generator" in state_dict:
                raw_sd = state_dict["generator"]
            elif "generator_ema" in state_dict:
                raw_sd = state_dict["generator_ema"]
            elif "model" in state_dict:
                raw_sd = state_dict["model"]
            else:
                raw_sd = state_dict
        else:
            raw_sd = state_dict

        cleaned_sd = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in raw_sd.items()}
        missing, unexpected = pipeline.generator.load_state_dict(cleaned_sd, strict=False)
        del state_dict, raw_sd, cleaned_sd
        gc.collect()
        if is_main_process:
            print(f"[Checkpoint] Loaded generator from {gen_ckpt} (use_ema={use_ema})")
            if missing:
                print(f"  [Warning] {len(missing)} missing keys: {missing[:6]}")
            if unexpected:
                print(f"  [Warning] {len(unexpected)} unexpected keys: {unexpected[:6]}")

    pipeline.is_lora_enabled = False
    adapter_cfg = getattr(config, "adapter", None)
    if adapter_cfg:
        patch_peft_torchao_compat()
        import peft
        from utils.lora_utils import configure_lora_for_model

        pipeline.generator.model = configure_lora_for_model(
            pipeline.generator.model,
            model_name="generator",
            lora_config=adapter_cfg,
            is_main_process=is_main_process,
        )
        lora_ckpt = getattr(config, "lora_ckpt", None)
        if lora_ckpt:
            if not os.path.exists(str(lora_ckpt)):
                raise FileNotFoundError(f"LoRA checkpoint not found: {lora_ckpt}")
            lora_sd = torch.load(lora_ckpt, map_location="cpu", weights_only=False)
            if isinstance(lora_sd, dict) and "generator_lora" in lora_sd:
                peft.set_peft_model_state_dict(pipeline.generator.model, lora_sd["generator_lora"])
            else:
                peft.set_peft_model_state_dict(pipeline.generator.model, lora_sd)
            del lora_sd
            gc.collect()
            if is_main_process:
                print(f"[Checkpoint] Loaded LongLive LoRA adapter from {lora_ckpt}")
        pipeline.is_lora_enabled = True


def save_video_mp4_safe(path: str, frames_thwc, fps: int = 16) -> None:
    """Atomically write THWC uint8 frames to MP4 (.tmp.mp4 -> os.replace)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = (
        frames_thwc.detach().cpu().to(torch.uint8).numpy()
        if isinstance(frames_thwc, torch.Tensor)
        else np.asarray(frames_thwc, dtype=np.uint8)
    )
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    tmp_path = path + ".tmp.mp4"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    try:
        import imageio.v3 as iio

        iio.imwrite(tmp_path, arr, fps=fps, codec="libx264")
        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 1024:
            os.replace(tmp_path, path)
            return
    except Exception:
        pass
    from torchvision.io import write_video

    write_video(tmp_path, torch.from_numpy(arr), fps=fps)
    os.replace(tmp_path, path)
