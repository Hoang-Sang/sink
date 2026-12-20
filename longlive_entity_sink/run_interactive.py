"""CLI runner for LongLive 1.0 + Spatial-Aware Entity Sink (interactive benchmark)."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.dirname(HERE)
LONGLIVE_ROOT = os.path.join(CODE_ROOT, "LongLive", "LongLive1.0")
for _p in (LONGLIVE_ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from entity_sink.config import EntitySinkConfig
from ll_patch import LongLiveEntitySinkRunner


def _load_longlive_weights(pipeline, config, device: torch.device) -> None:
    """Load official LongLive 1.0 generator checkpoint and optional LoRA weights."""
    gen_ckpt = getattr(config, "generator_ckpt", None)
    if gen_ckpt:
        state_dict = torch.load(gen_ckpt, map_location="cpu", weights_only=False)
        use_ema = bool(getattr(config, "use_ema", True))
        raw_gen = state_dict["generator_ema" if (use_ema and "generator_ema" in state_dict) else "generator"]
        cleaned = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in raw_gen.items()}
        missing, unexpected = pipeline.generator.load_state_dict(cleaned, strict=False)
        if missing:
            print(f"[LongLive] Missing params ({len(missing)}): {missing[:5]}")
        if unexpected:
            print(f"[LongLive] Unexpected params ({len(unexpected)}): {unexpected[:5]}")

    adapter_cfg = getattr(config, "adapter", None)
    pipeline.is_lora_enabled = False
    if adapter_cfg:
        import peft
        from utils.lora_utils import configure_lora_for_model

        pipeline.generator.model = configure_lora_for_model(
            pipeline.generator.model,
            model_name="generator",
            lora_config=adapter_cfg,
            is_main_process=True,
        )
        lora_ckpt = getattr(config, "lora_ckpt", None)
        if lora_ckpt:
            lora_sd = torch.load(lora_ckpt, map_location="cpu", weights_only=False)
            if isinstance(lora_sd, dict) and "generator_lora" in lora_sd:
                peft.set_peft_model_state_dict(pipeline.generator.model, lora_sd["generator_lora"])
            else:
                peft.set_peft_model_state_dict(pipeline.generator.model, lora_sd)
            print(f"[LongLive] Loaded LoRA checkpoint: {lora_ckpt}")
        pipeline.is_lora_enabled = True

    pipeline = pipeline.to(dtype=torch.bfloat16)
    pipeline.generator.to(device=device)
    pipeline.vae.to(device=device)
    if hasattr(pipeline, "text_encoder") and pipeline.text_encoder is not None:
        pipeline.text_encoder.to(device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LongLive 1.0 + Entity Sink on interactive multi-segment prompts.")
    parser.add_argument("--config_path", default=os.path.join(LONGLIVE_ROOT, "configs", "longlive_interactive_inference.yaml"))
    parser.add_argument("--data_path", default=os.path.join(CODE_ROOT, "prompt_aware_eviction", "prompts", "interactive_benchmark.jsonl"))
    parser.add_argument("--shot_plans_path", default=None, help="Optional JSON mapping story index -> list of per-segment shot_plan dicts.")
    parser.add_argument("--output_dir", default=os.path.join(HERE, "output"))
    parser.add_argument("--arm", choices=("stock", "empty_bank", "entity_sink"), default="entity_sink")
    parser.add_argument("--spatial", action="store_true", default=True, help="Use EntitySinkConfig.spatial_default() preset.")
    parser.add_argument("--no_spatial", dest="spatial", action="store_false")
    parser.add_argument("--num_videos", type=int, default=5)
    parser.add_argument("--latent_frames", type=int, default=240)
    parser.add_argument("--switch_frames", default="40,80,120,160,200")
    parser.add_argument("--seed", type=int, default=6979)
    parser.add_argument("--b_ent", type=int, default=1560)
    parser.add_argument("--b_dorm", type=int, default=2400)
    args = parser.parse_args()

    from pipeline.interactive_causal_inference import InteractiveCausalInferencePipeline
    from torchvision.io import write_video

    torch.set_grad_enabled(False)
    config = OmegaConf.load(args.config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = InteractiveCausalInferencePipeline(config, device=device)
    _load_longlive_weights(pipeline, config, device)

    local_attn_size = int(getattr(config.model_kwargs, "local_attn_size", 12))
    sink_size = int(getattr(config.model_kwargs, "sink_size", 3))
    c_max = local_attn_size * 1560

    cfg_kwargs = dict(
        c_max=c_max,
        local_attn_size=local_attn_size,
        sink_frames=sink_size,
        b_ent=args.b_ent,
        b_dorm=args.b_dorm,
        replace_prompt_cache=True,
        empty_bank_control=(args.arm == "empty_bank"),
    )
    cfg = EntitySinkConfig.spatial_default(**cfg_kwargs) if args.spatial else EntitySinkConfig(**cfg_kwargs)
    runner = None if args.arm == "stock" else LongLiveEntitySinkRunner(pipeline, cfg=cfg)

    with open(args.data_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()][: args.num_videos]
    shot_plans_by_idx = {}
    if args.shot_plans_path:
        with open(args.shot_plans_path, "r", encoding="utf-8") as sf:
            shot_plans_by_idx = json.load(sf)

    video_dir = os.path.join(args.output_dir, "videos")
    tel_dir = os.path.join(args.output_dir, "telemetry")
    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(tel_dir, exist_ok=True)
    switch_indices = [int(x) for x in args.switch_frames.split(",") if x.strip()]

    manifest = []
    if runner is not None:
        runner.attach()
    try:
        for idx, row in enumerate(rows):
            prompts = row.get("prompts") or row.get("prompts_list")
            prompts_list = [[p] for p in prompts]
            shot_plans = shot_plans_by_idx.get(str(idx)) or row.get("shot_plans")
            torch.manual_seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed)
            gen = torch.Generator(device=device).manual_seed(args.seed)
            noise = torch.randn(
                [1, args.latent_frames, 16, 60, 104],
                generator=gen,
                device=device,
                dtype=torch.bfloat16,
            )
            if runner is None:
                video = pipeline.inference(
                    noise=noise,
                    text_prompts_list=prompts_list,
                    switch_frame_indices=switch_indices,
                )
                max_kv = c_max
            else:
                video = runner.inference(
                    noise=noise,
                    text_prompts_list=prompts_list,
                    switch_frame_indices=switch_indices,
                    shot_plans=shot_plans,
                )
                max_kv = runner.bank.telemetry["max_active_kv_tokens"]
                with open(os.path.join(tel_dir, f"interactive_{idx:03d}_telemetry.json"), "w", encoding="utf-8") as tf:
                    json.dump(runner.bank.telemetry, tf, indent=2)
            frames = (video[0].permute(0, 2, 3, 1).cpu() * 255).to(torch.uint8)
            fname = f"interactive_{idx:03d}_{args.arm}_seed{args.seed}.mp4"
            out_path = os.path.join(video_dir, fname)
            write_video(out_path, frames, fps=16)
            manifest.append({"index": idx, "arm": args.arm, "filename": fname, "prompts": prompts})
            print(f"[{idx + 1}/{len(rows)}] ({args.arm}) Saved {out_path} | max_active_kv={max_kv}/{c_max}")
    finally:
        if runner is not None:
            runner.detach()

    with open(os.path.join(args.output_dir, "interactive_manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)


if __name__ == "__main__":
    main()
