"""CLI runner for Self-Forcing + Elastic Compositional Entity Sink (interactive 60s benchmark)."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.dirname(HERE)
SF_ROOT = os.path.join(CODE_ROOT, "Self-Forcing")
ES_PARENT = os.path.join(CODE_ROOT, "anchor_forcing_entity_sink")
for _p in (SF_ROOT, ES_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from entity_sink.config import EntitySinkConfig
from sf_patch import SelfForcingEntitySinkRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Self-Forcing + Entity Sink on interactive multi-segment prompts.")
    parser.add_argument("--config_path", default=os.path.join(SF_ROOT, "configs", "self_forcing_dmd.yaml"))
    parser.add_argument("--checkpoint_path", required=True, help="Path to Self-Forcing DMD checkpoint (e.g., self_forcing_dmd.pt).")
    parser.add_argument("--data_path", default=os.path.join(CODE_ROOT, "prompt_aware_eviction", "prompts", "interactive_benchmark.jsonl"))
    parser.add_argument("--output_dir", default=os.path.join(HERE, "output"))
    parser.add_argument("--num_videos", type=int, default=5)
    parser.add_argument("--latent_frames", type=int, default=240)
    parser.add_argument("--seed", type=int, default=6979)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--b_ent", type=int, default=1560)
    parser.add_argument("--b_dorm", type=int, default=2400)
    args = parser.parse_args()

    from pipeline.causal_inference import CausalInferencePipeline
    from torchvision.io import write_video

    config = OmegaConf.load(args.config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = CausalInferencePipeline(config, device=device)

    ckpt = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
    key = "generator_ema" if (args.use_ema and "generator_ema" in ckpt) else "generator"
    pipeline.generator.load_state_dict(ckpt[key] if isinstance(ckpt, dict) and key in ckpt else ckpt, strict=False)
    pipeline = pipeline.to(device=device, dtype=torch.bfloat16)

    cfg = EntitySinkConfig(b_ent=args.b_ent, b_dorm=args.b_dorm, replace_prompt_cache=True)
    runner = SelfForcingEntitySinkRunner(pipeline, cfg=cfg)

    with open(args.data_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()][: args.num_videos]

    video_dir = os.path.join(args.output_dir, "videos")
    os.makedirs(video_dir, exist_ok=True)
    switch_indices = [40, 80, 120, 160, 200]

    manifest = []
    with runner:
        for idx, row in enumerate(rows):
            prompts = row.get("prompts") or row.get("prompts_list")
            prompts_list = [[p] for p in prompts]
            gen = torch.Generator(device=device).manual_seed(args.seed)
            noise = torch.randn(
                [1, args.latent_frames, 16, 60, 104],
                generator=gen,
                device=device,
                dtype=torch.bfloat16,
            )
            video = runner.inference_interactive(
                noise=noise,
                text_prompts_list=prompts_list,
                switch_frame_indices=switch_indices,
            )
            frames = (video[0].permute(0, 2, 3, 1).cpu() * 255).to(torch.uint8)
            fname = f"interactive_{idx:03d}_seed{args.seed}.mp4"
            out_path = os.path.join(video_dir, fname)
            write_video(out_path, frames, fps=16)
            manifest.append({"index": idx, "filename": fname, "prompts": prompts})
            print(f"[{idx + 1}/{len(rows)}] Saved {out_path} | max_active_kv={runner.bank.telemetry['max_active_kv_tokens']}")

    with open(os.path.join(args.output_dir, "interactive_manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    with open(os.path.join(args.output_dir, "entity_sink_telemetry.json"), "w", encoding="utf-8") as tf:
        json.dump(runner.bank.telemetry, tf, indent=2)


if __name__ == "__main__":
    main()
