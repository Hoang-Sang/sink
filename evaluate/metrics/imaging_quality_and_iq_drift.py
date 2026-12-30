"""Imaging Quality & IQ-Drop / IQ-Drift — Bit-for-Bit Aligned with Official Vchitect/VBench & HotSwap §8.4.

Exact official source verified from:
  - Vchitect/VBench/vbench/imaging_quality.py:
      * Model: pyiqa.archs.musiq_arch.MUSIQ(pretrained_model_path=musiq_spaq_ckpt-358bb6af.pth)
      * Preprocessing: preprocess_mode='longer' -> if max(H, W) > 512, resize by 512 / max(H, W) (antialias=False), then / 255.0
      * Evaluates EVERY frame (stride=1)
  - HotSwap App. §8.4:
      * Scores EVERY frame in the first 15% (IQ_start) and last 15% (IQ_end) of the video
      * IQ_Drop_FirstLast15 = IQ_start - IQ_end (signed)
      * IQ_Drift_Abs        = |IQ_start - IQ_end|

Loads strictly offline weight from:
  <ck_dir>/04_imaging_quality_musiq/musiq_spaq_ckpt-358bb6af.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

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


def _vbench_musiq_preprocess(frame_np: np.ndarray, preprocess_mode: str = "longer") -> torch.Tensor:
    """Exact replica of Vchitect/VBench/vbench/imaging_quality.py::transform()."""
    t = torch.from_numpy(frame_np).permute(2, 0, 1).unsqueeze(0).float()  # [1, 3, H, W] in [0, 255]
    _, _, h, w = t.shape
    if preprocess_mode == "longer" and max(h, w) > 512:
        scale = 512.0 / float(max(h, w))
        t = F.interpolate(t, size=(int(scale * h), int(scale * w)), mode="bilinear", align_corners=False, antialias=False)
    elif preprocess_mode == "shorter" and min(h, w) > 512:
        scale = 512.0 / float(min(h, w))
        t = F.interpolate(t, size=(int(scale * h), int(scale * w)), mode="bilinear", align_corners=False, antialias=False)
    elif preprocess_mode not in ("longer", "shorter", "None"):
        raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode}")
    return t / 255.0


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    device_str: str = "auto",
    frame_stride: int = 1,
    preprocess_mode: str = "longer",
    logger=None,
) -> Dict[str, Any]:
    from pyiqa.archs.musiq_arch import MUSIQ

    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_imaging_quality_and_iq_drift"
    logger = logger or setup_control_logger("imaging_quality_and_iq_drift", out_path / "eval_control.log")

    musiq_pth = require_ck_path(ck_dir, "04_imaging_quality_musiq/musiq_spaq_ckpt-358bb6af.pth")
    videos = discover_videos(video_dir)

    logger.info(
        "Loading official VBench MUSIQ offline from %s (stride=%d, preprocess_mode=%s)",
        musiq_pth,
        frame_stride,
        preprocess_mode,
    )
    model = MUSIQ(pretrained_model_path=str(musiq_pth)).to(device)
    model.eval()
    model.training = False

    tracker = ProgressTracker(len(videos), "ImagingQuality_MUSIQ", logger, device=device)
    rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for vp in videos:
            frames, _ = decode_video_rgb(vp, stride=max(1, frame_stride))
            n_t = len(frames)

            scores = np.empty(n_t, dtype=np.float64)
            for i in range(n_t):
                x = _vbench_musiq_preprocess(frames[i], preprocess_mode=preprocess_mode).to(device)
                scores[i] = float(model(x).item())

            iq_mean = float(scores.mean())
            # Exact HotSwap App. §8.4: EVERY frame in first 15% vs last 15% of video
            n_edge = max(1, int(round(0.15 * n_t)))
            iq_start = float(scores[:n_edge].mean())
            iq_end = float(scores[-n_edge:].mean())
            iq_drop = iq_start - iq_end
            iq_drift = abs(iq_drop)

            rows.append({
                "video": vp.name,
                "imaging_quality": round(iq_mean, 4),
                "IQ_start_first15": round(iq_start, 4),
                "IQ_end_last15": round(iq_end, 4),
                "IQ_Drop_FirstLast15": round(iq_drop, 4),
                "IQ_Delta_EndMinusStart": round(iq_end - iq_start, 4),
                "IQ_Drift_Abs": round(iq_drift, 4),
            })
            tracker.update(1, item_label=vp.name[:32], metric_summary=f"IQ={iq_mean:.2f} | Drop={iq_drop:+.2f}")

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(
        summary=f"IQ={summary.get('imaging_quality', 0.0):.2f} | IQ_Drop={summary.get('IQ_Drop_FirstLast15', 0.0):+.2f}"
    )
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "imaging_quality_and_iq_drift", rows, summary, logger)

    del model
    free_gpu_memory()
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Imaging Quality & IQ-Drop/Drift (Official Vchitect/VBench MUSIQ + HotSwap §8.4)")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--stride", type=int, default=1, help="Frame stride (official VBench = 1)")
    ap.add_argument("--preprocess-mode", choices=["longer", "shorter", "None"], default="longer")
    args = ap.parse_args()
    evaluate_folder(args.video_dir, args.ck_dir, args.out_dir, args.device, args.stride, args.preprocess_mode)


if __name__ == "__main__":
    main()
