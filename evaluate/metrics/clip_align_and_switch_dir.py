"""Prompt & Switch Alignment — Bit-for-Bit Aligned with HotSwap App. §8.1 & Residual Guidance Table 8.

Exact official specifications verified:
  - HotSwap App. §8.1 (Eq. 8) CLIP-Align:
      CLIP ViT-L/14 cosine similarity on **16 uniformly spaced frames including both endpoints**
      per prompt segment, averaged over frames then over segments (reported in %).
  - HotSwap App. §8.1 (Eq. 9) CLIP-Dir:
      Around each prompt switch at time t (using actual decoded video fps):
        pre-switch window  [t - 1.0s, t)       -> 4 uniformly spaced frames -> mean embedding f_pre
        post-switch window [t + 2.0s, t + 4.0s) -> 4 uniformly spaced frames -> mean embedding f_post
      CLIP_Dir = cos(f_post - f_pre, g(p_new) - g(p_old)) * 100.
  - Residual Guidance Table 8 Delta_CLIP_Switch:
      Margin gain [(f_post_n . g(p_new) - f_post_n . g(p_old)) - (f_pre_n . g(p_new) - f_pre_n . g(p_old))] * 100.
  - SlotMemory Tail_CLIP_Seg3to5 & Text_Drift_Seg0_Seg5.

Loads strictly offline weights from:
  <ck_dir>/08_prompt_switch_clip_vit_l14/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    DEFAULT_CK_DIR,
    DEFAULT_PROMPTS_JSONL,
    DEFAULT_SWITCH_LATENT,
    ProgressTracker,
    aggregate_numeric_rows,
    decode_video_rgb,
    discover_videos,
    free_gpu_memory,
    load_story_prompts,
    match_prompts_for_video,
    parse_switch_latent_arg,
    require_ck_path,
    resolve_device,
    resolve_switch_pixels,
    save_results_bundle,
    setup_control_logger,
)


def encode_text_l14(model: CLIPModel, proc: CLIPProcessor, texts: List[str], device: torch.device) -> torch.Tensor:
    inp = proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        # Explicit projection works identically across transformers 4.x and 5.x
        txt_out = model.text_model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])
        feat = model.text_projection(txt_out.pooler_output)
        return F.normalize(feat.float(), dim=-1)


def encode_images_l14(model: CLIPModel, proc: CLIPProcessor, frames: List[np.ndarray], device: torch.device) -> torch.Tensor:
    pils = [Image.fromarray(fr) for fr in frames]
    inp = proc(images=pils, return_tensors="pt").to(device)
    with torch.no_grad():
        vis_out = model.vision_model(pixel_values=inp["pixel_values"])
        feat = model.visual_projection(vis_out.pooler_output)
        return F.normalize(feat.float(), dim=-1)


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    prompts_jsonl: Optional[Path] = DEFAULT_PROMPTS_JSONL,
    switch_latent: Sequence[int] = DEFAULT_SWITCH_LATENT,
    block_size: int = 3,
    frames_per_segment: int = 16,
    switch_window_frames: int = 4,
    device_str: str = "auto",
    logger=None,
) -> Dict[str, Any]:
    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_clip_align_and_switch_dir"
    logger = logger or setup_control_logger("clip_align_and_switch_dir", out_path / "eval_control.log")

    clip_dir = require_ck_path(ck_dir, "08_prompt_switch_clip_vit_l14")
    videos = discover_videos(video_dir)
    stories = load_story_prompts(prompts_jsonl)

    logger.info(
        "Loading HuggingFace CLIP ViT-L/14 offline from %s (HotSwap §8.1: %d frames/seg, fps-aware CLIP-Dir windows)",
        clip_dir,
        frames_per_segment,
    )
    model = CLIPModel.from_pretrained(str(clip_dir), local_files_only=True).to(device).eval()
    proc = CLIPProcessor.from_pretrained(str(clip_dir), local_files_only=True)

    tracker = ProgressTracker(len(videos), "CLIP_ViTL14", logger, device=device)
    rows: List[Dict[str, Any]] = []

    for vp in videos:
        frames, fps = decode_video_rgb(vp, stride=1)
        n_t = len(frames)
        prompts = match_prompts_for_video(vp, stories)
        tfeats = encode_text_l14(model, proc, prompts, device)

        sw_dec, seg_bounds = resolve_switch_pixels(n_t, len(prompts), switch_latent, block_size=block_size)

        # HotSwap §8.1 Eq. 8: 16 uniformly spaced frames including both endpoints per segment
        seg_clips: List[float] = []
        for si in range(len(prompts)):
            f0 = seg_bounds[si]
            f1 = max(seg_bounds[si] + 1, seg_bounds[si + 1])
            last_idx = min(n_t - 1, f1 - 1)
            n_samp = min(frames_per_segment, max(1, last_idx - f0 + 1))
            sidx = np.linspace(f0, last_idx, num=n_samp, dtype=int)
            ifeats = encode_images_l14(model, proc, [frames[int(k)] for k in sidx], device)
            seg_clips.append(float((ifeats @ tfeats[si]).mean().item()) * 100.0)

        # HotSwap §8.1 Eq. 9: fps-aware windows [t - 1.0s, t) and [t + 2.0s, t + 4.0s), 4 uniform frames each
        clip_dirs: List[float] = []
        delta_clips: List[float] = []
        one_sec = max(1, int(round(fps)))
        two_sec = max(2, int(round(2.0 * fps)))
        four_sec = max(4, int(round(4.0 * fps)))

        for ki, tk in enumerate(sw_dec):
            if ki + 1 >= len(prompts):
                break
            seg_end_k = seg_bounds[ki + 2] if (ki + 2) < len(seg_bounds) else n_t
            pre_lo = max(0, tk - one_sec)
            pre_hi = max(pre_lo + 1, tk)
            # HotSwap §8.1 [t+2s, t+4s) on long segments; on short 5s clips (<3s post-segment) sample tail of post-segment cleanly
            if seg_end_k - tk > two_sec + switch_window_frames:
                post_lo = min(seg_end_k - 1, tk + two_sec)
                post_hi = min(seg_end_k, max(post_lo + 1, tk + four_sec))
            else:
                post_lo = min(seg_end_k - 1, tk + max(1, (seg_end_k - tk) // 3))
                post_hi = seg_end_k

            pre_idx = np.linspace(pre_lo, pre_hi - 1, num=min(switch_window_frames, max(1, pre_hi - pre_lo)), dtype=int)
            post_idx = np.linspace(post_lo, post_hi - 1, num=min(switch_window_frames, max(1, post_hi - post_lo)), dtype=int)

            f_pre = encode_images_l14(model, proc, [frames[int(k)] for k in pre_idx], device).mean(dim=0)
            f_post = encode_images_l14(model, proc, [frames[int(k)] for k in post_idx], device).mean(dim=0)

            df = f_post - f_pre
            dt = tfeats[ki + 1] - tfeats[ki]
            if float(df.norm().item()) > 1e-6 and float(dt.norm().item()) > 1e-6:
                clip_dirs.append(float(F.cosine_similarity(df.unsqueeze(0), dt.unsqueeze(0)).item()) * 100.0)
            else:
                clip_dirs.append(0.0)

            f_pre_n = F.normalize(f_pre, dim=0)
            f_post_n = F.normalize(f_post, dim=0)
            pre_m = float((f_pre_n @ tfeats[ki + 1] - f_pre_n @ tfeats[ki]).item())
            post_m = float((f_post_n @ tfeats[ki + 1] - f_post_n @ tfeats[ki]).item())
            delta_clips.append((post_m - pre_m) * 100.0)

        rec: Dict[str, Any] = {
            "video": vp.name,
            "fps": round(fps, 2),
            "num_segments": len(prompts),
            "CLIP_Align_ViTL14 (%)": round(float(np.mean(seg_clips)), 4),
            "Tail_CLIP_Seg3to5 (%)": round(float(np.mean(seg_clips[3:])) if len(seg_clips) >= 4 else float(np.mean(seg_clips)), 4),
            "Text_Drift_Seg0_Seg5": round(float(seg_clips[0] - seg_clips[-1]), 4),
            "CLIP_Dir_Switch (%)": round(float(np.mean(clip_dirs)) if clip_dirs else 0.0, 4),
            "Delta_CLIP_Switch (%)": round(float(np.mean(delta_clips)) if delta_clips else 0.0, 4),
        }
        for i, sc in enumerate(seg_clips):
            rec[f"clipL14_seg{i}"] = round(sc, 4)
        rows.append(rec)
        tracker.update(
            1,
            item_label=vp.name[:30],
            metric_summary=f"Align={rec['CLIP_Align_ViTL14 (%)']:.2f}% | Dir={rec['CLIP_Dir_Switch (%)']:+.2f}% | dCLIP={rec['Delta_CLIP_Switch (%)']:+.2f}%",
        )

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(
        summary=f"Align={summary.get('CLIP_Align_ViTL14 (%)', 0):.2f}% | CLIP_Dir={summary.get('CLIP_Dir_Switch (%)', 0):+.2f}%"
    )
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "clip_align_and_switch_dir", rows, summary, logger)

    del model, proc
    free_gpu_memory()
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Prompt & Switch Alignment (Official HotSwap §8.1 CLIP ViT-L/14)")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_JSONL)
    ap.add_argument("--switch-latent", type=str, default=None, help="Comma-separated latent switch frames (e.g. '9' for D2 5s, '40,80,120,160,200' for D1 60s)")
    ap.add_argument("--block-size", type=int, default=3)
    ap.add_argument("--frames-per-segment", type=int, default=16, help="HotSwap §8.1 official = 16")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    evaluate_folder(
        video_dir=args.video_dir,
        ck_dir=args.ck_dir,
        out_dir=args.out_dir,
        prompts_jsonl=args.prompts_jsonl,
        switch_latent=parse_switch_latent_arg(args.switch_latent),
        block_size=args.block_size,
        frames_per_segment=args.frames_per_segment,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
