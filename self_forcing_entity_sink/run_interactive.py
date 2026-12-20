"""CLI runner for Self-Forcing / Infinity-RoPE + Spatial-Aware Entity Sink (interactive benchmark)."""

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
for _p in (SF_ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from entity_sink.config import EntitySinkConfig
from sf_patch import SelfForcingEntitySinkRunner, build_sf_block_schedule


def _load_merged_sf_config(config_path: str, local_attn_size_override: int | None):
    """Merge Self-Forcing default_config.yaml with `config_path` and ensure finite rolling KV window."""
    cfg_dir = os.path.dirname(os.path.abspath(config_path))
    default_cfg_path = os.path.join(cfg_dir, "default_config.yaml")
    if not os.path.exists(default_cfg_path):
        default_cfg_path = os.path.join(SF_ROOT, "configs", "default_config.yaml")
    user_cfg = OmegaConf.load(config_path)
    if os.path.exists(default_cfg_path):
        config = OmegaConf.merge(OmegaConf.load(default_cfg_path), user_cfg)
    else:
        config = user_cfg

    if not hasattr(config, "model_kwargs") or config.model_kwargs is None:
        config.model_kwargs = OmegaConf.create({})
    cur_local = int(getattr(config.model_kwargs, "local_attn_size", -1))
    if local_attn_size_override is not None and local_attn_size_override > 0:
        eff_local = int(local_attn_size_override)
    elif cur_local > 0:
        eff_local = cur_local
    else:
        # Original Self-Forcing defaults to local_attn_size=-1 (21-frame non-rolling cache),
        # which overflows on >21 latent frames. Use a finite 12-frame rolling window by default.
        eff_local = 12
    config.model_kwargs.local_attn_size = eff_local
    return config, eff_local


@torch.no_grad()
def _run_stock_sf_interactive(
    pipe,
    noise: torch.Tensor,
    text_prompts_list,
    switch_frame_indices,
):
    """Run stock unmodified Self-Forcing over the exact same multi-segment prompt-switch timeline."""
    batch_size, num_frames, num_channels, height, width = noise.shape
    num_frame_per_block = int(getattr(pipe, "num_frame_per_block", 3))
    all_num_frames = build_sf_block_schedule(
        num_frames=num_frames,
        num_frame_per_block=num_frame_per_block,
        independent_first_frame=bool(getattr(pipe, "independent_first_frame", False)),
    )

    cond_list = [pipe.text_encoder(text_prompts=seg_prompts) for seg_prompts in text_prompts_list]
    pipe._initialize_kv_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
    pipe._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)

    output = torch.zeros([batch_size, num_frames, num_channels, height, width], device=noise.device, dtype=noise.dtype)
    segment_boundaries = [0] + list(switch_frame_indices) + [num_frames]
    current_start_frame = 0
    block_cursor = 0

    for seg_idx in range(len(text_prompts_list)):
        seg_end_frame = segment_boundaries[seg_idx + 1]
        cond_dict = cond_list[seg_idx]
        if seg_idx > 0:
            pipe._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)

        while current_start_frame < seg_end_frame and block_cursor < len(all_num_frames):
            cur_num_frames = all_num_frames[block_cursor]
            block_cursor += 1
            noisy_input = noise[:, current_start_frame : current_start_frame + cur_num_frames]

            for step_idx, current_timestep in enumerate(pipe.denoising_step_list):
                timestep = torch.ones([batch_size, cur_num_frames], device=noise.device, dtype=torch.int64) * current_timestep
                _, denoised_pred = pipe.generator(
                    noisy_image_or_video=noisy_input,
                    conditional_dict=cond_dict,
                    timestep=timestep,
                    kv_cache=pipe.kv_cache1,
                    crossattn_cache=pipe.crossattn_cache,
                    current_start=current_start_frame * pipe.frame_seq_length,
                )
                if step_idx < len(pipe.denoising_step_list) - 1:
                    next_t = pipe.denoising_step_list[step_idx + 1]
                    noisy_input = pipe.scheduler.add_noise(
                        denoised_pred.flatten(0, 1),
                        torch.randn_like(denoised_pred.flatten(0, 1)),
                        next_t * torch.ones([batch_size * cur_num_frames], device=noise.device, dtype=torch.long),
                    ).unflatten(0, denoised_pred.shape[:2])

            output[:, current_start_frame : current_start_frame + cur_num_frames] = denoised_pred
            context_noise = getattr(pipe.args, "context_noise", 0)
            context_timestep = torch.ones([batch_size, cur_num_frames], device=noise.device, dtype=torch.int64) * context_noise
            pipe.generator(
                noisy_image_or_video=denoised_pred,
                conditional_dict=cond_dict,
                timestep=context_timestep,
                kv_cache=pipe.kv_cache1,
                crossattn_cache=pipe.crossattn_cache,
                current_start=current_start_frame * pipe.frame_seq_length,
            )
            current_start_frame += cur_num_frames

    video = pipe.vae.decode_to_pixel(output, use_cache=False)
    return (video * 0.5 + 0.5).clamp(0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Self-Forcing + Entity Sink on interactive multi-segment prompts.")
    parser.add_argument("--config_path", default=os.path.join(SF_ROOT, "configs", "self_forcing_dmd.yaml"))
    parser.add_argument("--checkpoint_path", required=True, help="Path to Self-Forcing / Infinite-Forcing checkpoint.")
    parser.add_argument("--data_path", default=os.path.join(CODE_ROOT, "prompt_aware_eviction", "prompts", "interactive_benchmark.jsonl"))
    parser.add_argument("--shot_plans_path", default=None, help="Optional JSON mapping story index -> list of per-segment shot_plan dicts.")
    parser.add_argument("--output_dir", default=os.path.join(HERE, "output"))
    parser.add_argument("--arm", choices=("stock", "empty_bank", "entity_sink"), default="entity_sink")
    parser.add_argument("--spatial", action="store_true", default=True, help="Use EntitySinkConfig.spatial_default() preset.")
    parser.add_argument("--no_spatial", dest="spatial", action="store_false")
    parser.add_argument("--local_attn_size", type=int, default=None, help="Override rolling KV window in frames (default: config value if >0 else 12).")
    parser.add_argument("--num_videos", type=int, default=5)
    parser.add_argument("--latent_frames", type=int, default=240)
    parser.add_argument("--switch_frames", default="40,80,120,160,200")
    parser.add_argument("--seed", type=int, default=6979)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--b_ent", type=int, default=None, help="Active entity budget (default: 780 for 6-frame window, 1560 for >=12-frame window).")
    parser.add_argument("--b_dorm", type=int, default=None, help="Dormant entity budget (default: 1560 for 6-frame window, 2400 for >=12-frame window).")
    args = parser.parse_args()

    from pipeline.causal_inference import CausalInferencePipeline
    from torchvision.io import write_video

    torch.set_grad_enabled(False)
    config, eff_local = _load_merged_sf_config(args.config_path, args.local_attn_size)
    sink_size = int(getattr(config.model_kwargs, "sink_size", 0))
    c_max = eff_local * 1560
    b_ent = args.b_ent if args.b_ent is not None else (780 if eff_local <= 6 else 1560)
    b_dorm = args.b_dorm if args.b_dorm is not None else (1560 if eff_local <= 6 else 2400)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = CausalInferencePipeline(config, device=device)

    ckpt = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
    key = "generator_ema" if (args.use_ema and isinstance(ckpt, dict) and "generator_ema" in ckpt) else "generator"
    raw_sd = ckpt[key] if isinstance(ckpt, dict) and key in ckpt else ckpt
    cleaned_sd = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in raw_sd.items()}
    pipeline.generator.load_state_dict(cleaned_sd, strict=False)
    pipeline = pipeline.to(device=device, dtype=torch.bfloat16)

    cfg_kwargs = dict(
        c_max=c_max,
        local_attn_size=eff_local,
        sink_frames=sink_size,
        b_ent=b_ent,
        b_dorm=b_dorm,
        replace_prompt_cache=True,
        empty_bank_control=(args.arm == "empty_bank"),
    )
    cfg = EntitySinkConfig.spatial_default(**cfg_kwargs) if args.spatial else EntitySinkConfig(**cfg_kwargs)
    runner = None if args.arm == "stock" else SelfForcingEntitySinkRunner(pipeline, cfg=cfg)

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
                video = _run_stock_sf_interactive(
                    pipeline,
                    noise=noise,
                    text_prompts_list=prompts_list,
                    switch_frame_indices=switch_indices,
                )
                max_kv = c_max
            else:
                video = runner.inference_interactive(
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
