"""Aesthetic Quality — Bit-for-Bit Aligned with Official Vchitect/VBench.

Exact official source verified from:
  - Vchitect/VBench/vbench/aesthetic_quality.py (stride=1, batch_size=32, clip_transform(224), score / 10.0)

Loads strictly offline weights from:
  <ck_dir>/03_aesthetic_quality_laion/ViT-L-14.pt
  <ck_dir>/03_aesthetic_quality_laion/sa_0_4_vit_l_14_linear.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    DEFAULT_CK_DIR,
    ProgressTracker,
    aggregate_numeric_rows,
    decode_video_rgb,
    discover_videos,
    free_gpu_memory,
    require_ck_path,
    resolve_device,
    save_results_bundle,
    setup_control_logger,
)


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    device_str: str = "auto",
    frame_stride: int = 1,
    batch_size: int = 32,
    logger=None,
) -> Dict[str, Any]:
    import clip

    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_aesthetic_quality"
    logger = logger or setup_control_logger("aesthetic_quality", out_path / "eval_control.log")

    clip_pt = require_ck_path(ck_dir, "03_aesthetic_quality_laion/ViT-L-14.pt")
    head_pth = require_ck_path(ck_dir, "03_aesthetic_quality_laion/sa_0_4_vit_l_14_linear.pth")
    videos = discover_videos(video_dir)

    logger.info("Loading official LAION Aesthetic v2 offline (stride=%d, bs=%d): %s + %s", frame_stride, batch_size, clip_pt, head_pth)
    clip_model, preprocess = clip.load(str(clip_pt), device=device)
    clip_model.eval()
    head = nn.Linear(768, 1)
    head.load_state_dict(torch.load(str(head_pth), map_location="cpu", weights_only=False))
    head = head.to(device).eval()

    tracker = ProgressTracker(len(videos), "AestheticQuality", logger, device=device)
    rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for vp in videos:
            frames, _ = decode_video_rgb(vp, stride=max(1, frame_stride))
            scores = []
            for i in range(0, len(frames), batch_size):
                batch = torch.stack([preprocess(Image.fromarray(fr)) for fr in frames[i : i + batch_size]]).to(device)
                feats = F.normalize(clip_model.encode_image(batch).to(torch.float32), dim=-1, p=2)
                preds = head(feats).squeeze(dim=-1)
                scores.append(preds.cpu())
            # Official VBench: (score / 10.0) in [0,1] -> reported in [0,100]%
            val_pct = float((torch.cat(scores, dim=0) / 10.0).mean().item()) * 100.0
            rows.append({"video": vp.name, "aesthetic_quality": round(val_pct, 4)})
            tracker.update(1, item_label=vp.name[:32], metric_summary=f"Aesth={val_pct:.2f}%")

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(summary=f"mean_aesthetic={summary.get('aesthetic_quality', 0.0):.2f}%")
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "aesthetic_quality", rows, summary, logger)

    del clip_model, head
    free_gpu_memory()
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Aesthetic Quality (Official Vchitect/VBench LAION v2)")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--stride", type=int, default=1, help="Frame stride (official VBench = 1)")
    args = ap.parse_args()
    evaluate_folder(args.video_dir, args.ck_dir, args.out_dir, args.device, args.stride)


if __name__ == "__main__":
    main()
