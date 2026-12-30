# Unified Inference Entrypoint (MemRoPE-style) for Self-Forcing & LongLive
# Supports both interactive multi-prompt (.jsonl) and single-prompt (.txt) generation
# across arms: stock | empty_bank | entity_sink | looped_readiness.

from __future__ import annotations

import argparse
import json
import os
import re

import torch
import torch.distributed as dist
import yaml
from tqdm import tqdm

try:
    from omegaconf import OmegaConf
except ImportError:
    OmegaConf = None

from entity_sink.config import EntitySinkConfig
from pipeline import InteractiveCausalInferencePipeline
from utils.checkpoint import load_generator_and_lora, save_video_mp4_safe, select_model_dtype
from utils.dataset import InteractivePromptDataset, TextDataset
from utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb
from utils.misc import set_seed


class _AttrDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, val):
        self[key] = val


def _to_attr(obj):
    if isinstance(obj, dict):
        return _AttrDict({k: _to_attr(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_attr(v) for v in obj]
    return obj


def load_yaml_config(path: str):
    if OmegaConf is not None:
        return OmegaConf.load(path)
    with open(path, encoding="utf-8") as f:
        return _to_attr(yaml.safe_load(f) or {})


def _to_plain_dict(node) -> dict:
    if node is None:
        return {}
    if OmegaConf is not None and OmegaConf.is_config(node):
        return dict(OmegaConf.to_container(node, resolve=True))
    return dict(node)

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")


def _slugify(text: str, max_len: int = 64) -> str:
    s = re.sub(r"[^A-Za-z0-9\-]+", "_", text.strip())
    return s.strip("_")[:max_len] or "prompt"


def _build_entity_config(config, arm: str) -> EntitySinkConfig | None:
    if arm == "stock":
        return None
    local_attn_size = int(getattr(config.model_kwargs, "local_attn_size", 12))
    sink_size = int(getattr(config.model_kwargs, "sink_size", 0))
    raw_es = _to_plain_dict(getattr(config, "entity_sink", None))
    base_overrides = dict(
        c_max=local_attn_size * 1560,
        local_attn_size=local_attn_size,
        sink_frames=sink_size,
        empty_bank_control=(arm == "empty_bank"),
    )
    if arm in ("looped_readiness", "zero_lag_corridor", "smooth_perspective", "bridge_cut", "cut_bridge", "trust_region_cut"):
        preset = arm
    elif arm == "entity_sink":
        preset = raw_es.get("preset", "spatial")
    else:
        preset = raw_es.get("preset", "spatial")
    return EntitySinkConfig.from_dict(raw_es, preset=preset, **base_overrides)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Self-Forcing & LongLive Inference (Entity Sink / Looped Readiness)")
    parser.add_argument("--config_path", type=str, required=True, help="Path to YAML config (configs/selfforcing/ or configs/longlive/)")
    parser.add_argument(
        "--arm",
        type=str,
        choices=("stock", "empty_bank", "entity_sink", "looped_readiness", "zero_lag_corridor", "smooth_perspective", "bridge_cut", "cut_bridge", "trust_region_cut"),
        default=None,
        help="Override experimental arm from config (default: read from config.arm or 'looped_readiness')",
    )
    parser.add_argument("--start_idx", type=int, default=0, help="Start prompt index (inclusive)")
    parser.add_argument("--end_idx", type=int, default=None, help="End prompt index (exclusive)")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--output_folder", type=str, default=None, help="Override output directory")
    parser.add_argument("--data_path", type=str, default=None, help="Override prompt file (.jsonl or .txt)")
    parser.add_argument("--shot_plans_path", type=str, default=None, help="Optional JSON mapping story index -> shot_plans")
    parser.add_argument("--low_memory", action="store_true", help="Enable CPU umT5 & low-VRAM mode (<24 GB GPU)")
    args = parser.parse_args()

    config = load_yaml_config(args.config_path)
    if args.seed is not None:
        config.seed = int(args.seed)
    if args.output_folder is not None:
        config.output_folder = args.output_folder
    if args.data_path is not None:
        config.data_path = args.data_path

    arm = args.arm or str(getattr(config, "arm", "looped_readiness"))

    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", str(local_rank)))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        set_seed(int(config.seed) + local_rank)
    else:
        local_rank, rank, world_size = 0, 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(int(config.seed))

    torch.set_grad_enabled(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model_dtype = select_model_dtype(device)
    low_memory = bool(args.low_memory or getattr(config, "low_memory", False) or (device.type == "cuda" and get_cuda_free_memory_gb(device) < 28.0))
    if rank == 0:
        print(f"[Run] config={args.config_path} | arm={arm} | device={device} | dtype={model_dtype} | low_memory={low_memory}")

    entity_cfg = _build_entity_config(config, arm)
    pipeline = InteractiveCausalInferencePipeline(
        config,
        device=device,
        entity_cfg=entity_cfg,
        low_ram_cpu_t5=low_memory,
        model_dtype=model_dtype,
    )
    load_generator_and_lora(pipeline, config, is_main_process=(rank == 0))

    pipeline = pipeline.to(dtype=model_dtype)
    if low_memory and not getattr(pipeline.text_encoder, "_keep_on_cpu", False) and device.type == "cuda":
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
    pipeline.generator.to(device=device)
    pipeline.vae.to(device=device)
    if not low_memory and not getattr(pipeline.text_encoder, "_keep_on_cpu", False):
        pipeline.text_encoder.to(device=device)

    data_path = str(config.data_path)
    is_interactive = str(getattr(config, "mode", "")).lower() == "interactive" or data_path.endswith(".jsonl")
    dataset = (
        InteractivePromptDataset(data_path, shot_plans_path=args.shot_plans_path)
        if is_interactive
        else TextDataset(data_path, extended_prompt_path=getattr(config, "extended_prompt_path", None))
    )

    out_root = str(config.output_folder)
    video_dir = os.path.join(out_root, "videos")
    tel_dir = os.path.join(out_root, "telemetry")
    if rank == 0:
        os.makedirs(video_dir, exist_ok=True)
        os.makedirs(tel_dir, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    latent_channels = int(getattr(config, "latent_channels", 16))
    latent_h = int(getattr(config, "latent_h", 60))
    latent_w = int(getattr(config, "latent_w", 104))
    num_frames = int(getattr(config, "num_output_frames", 240))
    num_samples = int(getattr(config, "num_samples", 1))
    switch_frames = list(getattr(config, "switch_frame_indices", [40, 80, 120, 160, 200]))
    stabilize_bg = bool(getattr(config, "stabilize_background", False))

    indices = list(range(args.start_idx, min(len(dataset), args.end_idx) if args.end_idx is not None else len(dataset)))
    indices = indices[rank::world_size]
    manifest = []

    for idx in tqdm(indices, disable=(rank != 0), desc=f"{pipeline.backbone}:{arm}"):
        item = dataset[idx]
        for sample_i in range(num_samples):
            seed_val = int(config.seed) + sample_i
            gen = torch.Generator(device="cpu").manual_seed(seed_val)
            noise = torch.randn(
                [1, num_frames, latent_channels, latent_h, latent_w],
                generator=gen,
                device="cpu",
                dtype=model_dtype,
            ).to(device)

            if is_interactive:
                prompts = item["prompts"]
                prompts_list = [[p] for p in prompts]
                sw = switch_frames[: max(0, len(prompts) - 1)]
                video = pipeline.inference_interactive(
                    noise=noise,
                    text_prompts_list=prompts_list,
                    switch_frame_indices=sw,
                    shot_plans=item.get("shot_plans"),
                    stabilize_background=stabilize_bg,
                    low_memory=low_memory,
                    generator=gen,
                )
                label = _slugify(prompts[0])
                fname = f"interactive_{idx:03d}_{label}__seed{seed_val}.mp4"
                if pipeline.last_telemetry is not None:
                    with open(os.path.join(tel_dir, f"interactive_{idx:03d}_telemetry.json"), "w", encoding="utf-8") as tf:
                        json.dump(pipeline.last_telemetry, tf, indent=2)
            else:
                prompt = item.get("extended_prompts") or item["prompts"]
                video = pipeline.inference(
                    noise=noise,
                    text_prompts=[prompt],
                    low_memory=low_memory,
                    generator=gen,
                )
                label = _slugify(prompt)
                fname = f"video_{idx:03d}_{label}__seed{seed_val}.mp4"

            frames = (video[0].permute(0, 2, 3, 1).cpu() * 255.0).clamp(0, 255).to(torch.uint8)
            out_path = os.path.join(video_dir, fname)
            save_video_mp4_safe(out_path, frames, fps=16)
            pipeline.vae.model.clear_cache()

            manifest.append(
                {
                    "index": idx,
                    "backbone": pipeline.backbone,
                    "arm": arm,
                    "seed": seed_val,
                    "filename": fname,
                    "prompts": item["prompts"],
                }
            )

    if rank == 0:
        with open(os.path.join(out_root, "manifest.json"), "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
        print(f"[Done] Saved {len(manifest)} video(s) to {video_dir}")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
