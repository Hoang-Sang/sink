"""Unified CLI runner for Anchor-Forcing interactive inference (`entity_sink` or `baseline` mode)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from einops import rearrange
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, SequentialSampler
from tqdm import tqdm

from entity_sink import (
    EntitySinkConfig,
    EntitySinkRunner,
    load_anchor_forcing_pipeline,
    run_baseline_interactive,
    save_video_mp4_safe,
    select_model_dtype,
)
from entity_sink.evaluate_interactive import evaluate_interactive_directory


def parse_args() -> argparse.Namespace:
    default_es_cfg = str(Path(__file__).resolve().parent / "configs" / "entity_sink_interactive.yaml")
    parser = argparse.ArgumentParser(
        description="Run intact Anchor-Forcing baseline OR Elastic Compositional Entity Sink on interactive JSONL prompts."
    )
    parser.add_argument("--mode", type=str, default="entity_sink", choices=["entity_sink", "baseline"])
    parser.add_argument("--repo_root", "--af_root", dest="repo_root", type=str, default=str(REPO_ROOT))
    parser.add_argument("--config_path", type=str, default="", help="Base Anchor-Forcing YAML config path")
    parser.add_argument("--es_config", type=str, default=default_es_cfg, help="Entity Sink defaults YAML")
    parser.add_argument("--data_path", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--start_idx", type=int, default=None)
    parser.add_argument("--end_idx", type=int, default=None)
    parser.add_argument("--b_ent", type=int, default=None)
    parser.add_argument("--b_dorm", type=int, default=None)
    parser.add_argument("--m_min", type=int, default=None)
    parser.add_argument("--m_max", type=int, default=None)
    parser.add_argument("--rope_slot_mode", type=str, default=None, choices=["per_entity", "shared"])
    parser.add_argument("--disable_recache", action="store_true", help="Always disable _recache_after_switch")
    parser.add_argument("--force_recache", action="store_true", help="Force _recache_after_switch even on <20GB GPUs")
    parser.add_argument("--use_p1_sink_masking", action="store_true")
    parser.add_argument("--no_skip_existing", action="store_true", help="Overwrite existing MP4s instead of resuming")
    parser.add_argument("--run_eval", action="store_true", help="Run 9-metric benchmark & packaging after inference")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = os.path.abspath(args.repo_root)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    os.chdir(repo_root)

    es_yaml = OmegaConf.load(args.es_config) if args.es_config and os.path.exists(args.es_config) else OmegaConf.create({})
    base_cfg_rel = str(getattr(es_yaml, "base_config", "configs/interactive_inference.yaml"))
    config_path = args.config_path or os.path.join(repo_root, base_cfg_rel)
    config = OmegaConf.load(config_path)

    from utils.dataset import MultiTextDataset
    from utils.memory import get_cuda_free_memory_gb
    from utils.misc import set_seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU is required for Wan2.1 video generation.")

    model_dtype = select_model_dtype(device)
    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    low_memory = (total_vram_gb < 40.0) or (get_cuda_free_memory_gb(device) < 40.0)

    set_seed(config.seed)
    torch.set_grad_enabled(False)

    pipeline = load_anchor_forcing_pipeline(
        config=config,
        device=device,
        af_root=repo_root,
        model_dtype=model_dtype,
    )

    mode = args.mode
    model_name = "Anchor-Forcing-EntitySink" if mode == "entity_sink" else "Anchor-Forcing-Baseline"
    default_out = "outputs_entity_sink_5samples" if mode == "entity_sink" else "outputs_baseline_5samples"
    out_dir = os.path.abspath(args.output_dir or default_out)
    vid_dir = os.path.join(out_dir, model_name, "videos")
    os.makedirs(vid_dir, exist_ok=True)

    start_idx = args.start_idx if args.start_idx is not None else int(getattr(es_yaml, "start_idx", 0))
    end_idx = args.end_idx if args.end_idx is not None else int(getattr(es_yaml, "end_idx", 5))
    b_ent = args.b_ent if args.b_ent is not None else int(getattr(es_yaml, "b_ent", 1560))
    b_dorm = args.b_dorm if args.b_dorm is not None else int(getattr(es_yaml, "b_dorm", 4680))
    m_min = args.m_min if args.m_min is not None else int(getattr(es_yaml, "m_min", 150))
    m_max = args.m_max if args.m_max is not None else int(getattr(es_yaml, "m_max", 600))
    rope_slot_mode = args.rope_slot_mode or str(getattr(es_yaml, "rope_slot_mode", "per_entity"))

    runner = None
    es_cfg = None
    if mode == "entity_sink":
        disable_recache = True if args.disable_recache else (False if args.force_recache else (total_vram_gb < 20.0))
        es_cfg = EntitySinkConfig(
            b_ent=b_ent,
            b_dorm=b_dorm,
            m_min=m_min,
            m_max=m_max,
            rope_slot_mode=rope_slot_mode,
            replace_prompt_cache=bool(getattr(es_yaml, "replace_prompt_cache", True)),
            disable_recache_after_switch=disable_recache,
            use_p1_sink_masking=bool(args.use_p1_sink_masking or getattr(es_yaml, "use_p1_sink_masking", False)),
            device_offload_dormant=(total_vram_gb < 24.0),
        )
        runner = EntitySinkRunner(pipeline, es_cfg)

    data_path = args.data_path or str(config.data_path)
    dataset = MultiTextDataset(data_path)
    dataloader = DataLoader(dataset, batch_size=1, sampler=SequentialSampler(dataset), num_workers=0)

    switch_indices: List[int] = (
        [int(config.switch_frame_indices)]
        if isinstance(config.switch_frame_indices, int)
        else [int(x) for x in str(config.switch_frame_indices).split(",") if str(x).strip()]
    )

    manifest_records = []
    telemetry_records = []
    manifest_path = os.path.join(out_dir, model_name, "interactive_manifest.json")
    telem_name = "entity_sink_telemetry.json" if mode == "entity_sink" else "baseline_telemetry.json"
    telem_path = os.path.join(out_dir, model_name, telem_name)

    for batch_data in tqdm(dataloader, total=min(end_idx, len(dataset))):
        s_idx = int(batch_data["idx"].item()) if hasattr(batch_data["idx"], "item") else int(batch_data["idx"])
        if s_idx < start_idx:
            continue
        if s_idx >= end_idx:
            break

        prompts_raw = batch_data["prompts_list"]
        prompts = [p[0] if isinstance(p, (list, tuple)) else str(p) for p in prompts_raw]
        raw_seed = int(batch_data["seed"].item()) if hasattr(batch_data["seed"], "item") else int(batch_data["seed"])
        seed = raw_seed if raw_seed > 0 else int(getattr(config, "seed", 6979))

        short_tag = re.sub(r'[<>:"/\\|?*\s]+', "_", prompts[0]).strip("_.")[:55]
        v_fname = f"interactive_{s_idx:03d}_{short_tag}_seed{seed}.mp4"
        v_path = os.path.join(vid_dir, v_fname)

        manifest_records.append({
            "index": s_idx,
            "seed": seed,
            "filename": v_fname,
            "video_path": v_path,
            "prompts": prompts,
        })

        if (not args.no_skip_existing) and os.path.exists(v_path) and os.path.getsize(v_path) > 1024:
            print(f"[Skip Story #{s_idx:03d}] Already exists: {v_fname}")
            continue

        t0 = time.time()
        gc.collect()
        torch.cuda.empty_cache()
        set_seed(seed)
        noise = torch.randn([1, config.num_output_frames, 16, 60, 104], device=device, dtype=model_dtype)

        if mode == "entity_sink":
            assert runner is not None and es_cfg is not None
            video, telem = runner.generate_interactive(
                noise=noise,
                text_prompts_list=[[p] for p in prompts],
                switch_frame_indices=switch_indices,
                low_memory=low_memory,
            )
        else:
            video = run_baseline_interactive(
                pipeline=pipeline,
                noise=noise,
                text_prompts_list=[[p] for p in prompts],
                switch_frame_indices=switch_indices,
                low_memory=low_memory,
            )
            telem = {"mode": "baseline", "events": []}

        frames = (rearrange(video, "b t c h w -> b t h w c").cpu() * 255.0)[0].to(torch.uint8)
        save_video_mp4_safe(v_path, frames, fps=16)

        if hasattr(pipeline.vae.model, "clear_cache"):
            pipeline.vae.model.clear_cache()

        telem["video_index"] = s_idx
        telem["filename"] = v_fname
        telem["elapsed_sec"] = round(time.time() - t0, 2)
        telemetry_records.append(telem)
        extra_msg = (
            f"max_active_kv={telem['max_active_kv_tokens']}/{es_cfg.c_max}"
            if mode == "entity_sink" and es_cfg is not None
            else "mode=baseline"
        )
        print(f"[Story #{s_idx:03d}] saved {v_fname} in {telem['elapsed_sec']}s | {extra_msg}")

    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest_records, mf, indent=2, ensure_ascii=False)
    if telemetry_records:
        with open(telem_path, "w", encoding="utf-8") as tf:
            json.dump(telemetry_records, tf, indent=2, ensure_ascii=False)
    print(f"Saved manifest -> {manifest_path}")

    if args.run_eval:
        try:
            pipeline.generator.to("cpu")
            pipeline.vae.to("cpu")
            torch.cuda.empty_cache()
        except Exception:
            pass
        evaluate_interactive_directory(
            video_dir=vid_dir,
            model_name=model_name,
            manifest_path=manifest_path,
            telemetry_path=telem_path if os.path.exists(telem_path) else None,
            data_path=data_path,
            latent_frames=int(config.num_output_frames),
            switch_frame_indices=switch_indices,
            device=device,
            auto_install_vbench=False,
        )


if __name__ == "__main__":
    main()
