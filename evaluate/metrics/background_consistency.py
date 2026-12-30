"""Background Consistency — Bit-for-Bit Aligned with Official Vchitect/VBench.

Exact official source verified from:
  - Vchitect/VBench/vbench/background_consistency.py (stride=1, max(0.0, cos_sim), clip_transform(224))
  - Plus backward-compatible per-segment CLIP ViT-B/32 alignment (for sf-cut-100 / ll-cut-100 CSVs)

Loads strictly offline weight from:
  <ck_dir>/02_background_consistency_clip_b32/ViT-B-32.pt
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


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    prompts_jsonl: Optional[Path] = DEFAULT_PROMPTS_JSONL,
    switch_latent: Sequence[int] = DEFAULT_SWITCH_LATENT,
    device_str: str = "auto",
    frame_stride: int = 1,
    batch_size: int = 64,
    logger=None,
) -> Dict[str, Any]:
    import clip

    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_background_consistency"
    logger = logger or setup_control_logger("background_consistency", out_path / "eval_control.log")

    clip_pt = require_ck_path(ck_dir, "02_background_consistency_clip_b32/ViT-B-32.pt")
    videos = discover_videos(video_dir)
    stories = load_story_prompts(prompts_jsonl)

    logger.info("Loading official OpenAI CLIP ViT-B/32 offline from %s (stride=%d)", clip_pt, frame_stride)
    model, preprocess = clip.load(str(clip_pt), device=device)
    model.eval()

    tracker = ProgressTracker(len(videos), "BackgroundConsistency", logger, device=device)
    rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for vp in videos:
            frames, _ = decode_video_rgb(vp, stride=max(1, frame_stride))
            n_t = len(frames)
            f_chunks = []
            for i in range(0, n_t, batch_size):
                batch = torch.stack([preprocess(Image.fromarray(fr)) for fr in frames[i : i + batch_size]]).to(device)
                f_chunks.append(F.normalize(model.encode_image(batch).float(), dim=-1, p=2).cpu())
            feats = torch.cat(f_chunks, dim=0)

            # Exact official Vchitect/VBench/vbench/background_consistency.py formula (clamped at 0.0)
            if feats.shape[0] >= 2:
                sim_pre = F.cosine_similarity(feats[:-1], feats[1:], dim=-1).clamp(min=0.0)
                sim_fir = F.cosine_similarity(feats[0:1].expand_as(feats[1:]), feats[1:], dim=-1).clamp(min=0.0)
                bg_score = float((0.5 * (sim_pre + sim_fir)).mean().item()) * 100.0
            else:
                bg_score = 100.0

            rec: Dict[str, Any] = {"video": vp.name, "background_consistency": round(bg_score, 4)}

            prompts = match_prompts_for_video(vp, stories)
            if prompts:
                toks = clip.tokenize(prompts, truncate=True).to(device)
                tfeats = F.normalize(model.encode_text(toks).float(), dim=-1, p=2).cpu()
                sw_dec, _ = resolve_switch_pixels(n_t * frame_stride, len(prompts), switch_latent)
                sw_scaled = [min(n_t - 1, max(1, s // frame_stride)) for s in sw_dec]
                bounds = [0] + sw_scaled + [n_t]
                seg_vals = []
                for si in range(len(prompts)):
                    f0, f1 = bounds[si], max(bounds[si] + 1, bounds[si + 1])
                    sidx = np.linspace(f0, min(n_t - 1, f1 - 1), num=min(16, max(1, f1 - f0)), dtype=int)
                    seg_vals.append(float((feats[sidx] @ tfeats[si]).mean().item()) * 100.0)
                rec["CLIP_ViTB32_Compat (%)"] = round(float(np.mean(seg_vals)), 4)

            rows.append(rec)
            tracker.update(1, item_label=vp.name[:32], metric_summary=f"Bg={bg_score:.2f}%")

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(summary=f"mean_bg={summary.get('background_consistency', 0.0):.2f}%")
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "background_consistency", rows, summary, logger)

    del model
    free_gpu_memory()
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Background Consistency (Official Vchitect/VBench CLIP ViT-B/32)")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_JSONL)
    ap.add_argument("--switch-latent", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--stride", type=int, default=1, help="Frame stride (official VBench = 1)")
    args = ap.parse_args()
    evaluate_folder(
        video_dir=args.video_dir,
        ck_dir=args.ck_dir,
        out_dir=args.out_dir,
        prompts_jsonl=args.prompts_jsonl,
        switch_latent=parse_switch_latent_arg(args.switch_latent),
        device_str=args.device,
        frame_stride=args.stride,
    )


if __name__ == "__main__":
    main()
