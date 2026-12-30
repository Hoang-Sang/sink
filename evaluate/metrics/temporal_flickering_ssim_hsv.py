"""Zero-Weight Pixel-Space Metrics (Temporal Flickering, Exact-Junction Boundary SSIM, HSV Hue Shift L1, Continuous Strided Motion L1).

No neural checkpoints required (verified against ck/07_temporal_flickering_ssim_hsv/).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as skimage_ssim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    DEFAULT_CK_DIR,
    DEFAULT_SWITCH_LATENT,
    ProgressTracker,
    aggregate_numeric_rows,
    decode_video_rgb,
    discover_videos,
    get_block_aligned_switch_pixels,
    parse_switch_latent_arg,
    save_results_bundle,
    setup_control_logger,
)


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    switch_latent: Sequence[int] = DEFAULT_SWITCH_LATENT,
    block_size: int = 3,
    motion_stride: int = 12,
    logger=None,
) -> Dict[str, Any]:
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_temporal_flickering_ssim_hsv"
    logger = logger or setup_control_logger("temporal_flickering_ssim_hsv", out_path / "eval_control.log")
    videos = discover_videos(video_dir)
    logger.info("Running zero-weight pixel metrics (Flickering, Boundary_SSIM, Hue_Shift_L1, Strided_Motion_L1) on %d videos", len(videos))

    tracker = ProgressTracker(len(videos), "Flicker_SSIM_HSV", logger)
    rows: List[Dict[str, Any]] = []

    for vp in videos:
        frames, fps = decode_video_rgb(vp, stride=1)
        n_t = len(frames)

        # 1. Temporal Flickering (official VBench formula: 1 - mean(|f_t - f_{t-1}|)/255)
        if n_t >= 2:
            diffs = [float(np.abs(frames[t].astype(np.float32) - frames[t - 1].astype(np.float32)).mean()) for t in range(1, n_t)]
            mean_all_l1 = float(np.mean(diffs))
            flicker_pct = (1.0 - mean_all_l1 / 255.0) * 100.0
        else:
            diffs = []
            mean_all_l1 = 0.0
            flicker_pct = 100.0

        # 2. Exact-Junction Boundary SSIM, Boundary L1 Ratio, and Transition Smoothness at Wan2.1 switch frames
        #    Matches benchmark protocol:
        #      - Boundary_SSIM (%): SSIM(frame[tk-1], frame[tk]) * 100
        #      - Boundary_L1_Ratio: |f[tk] - f[tk-1]| / max(0.5, mean_{j in [tk-3, tk)} |f[j] - f[j-1]|)
        #      - Transition_Smoothness (%): (1 - mean(|mean(f[tk:tk+2]) - mean(f[tk-2:tk])|) / 255) * 100
        sw_dec = sorted({
            tk for tk in get_block_aligned_switch_pixels(n_t, switch_latent, block_size=block_size)
            if 1 <= tk < n_t - 1
        }) if switch_latent else []
        b_ssims: List[float] = []
        b_ratios: List[float] = []
        trans_l1_errs: List[float] = []
        for tk in sw_dec:
            b_ssims.append(float(skimage_ssim(frames[tk - 1], frames[tk], data_range=255, channel_axis=-1)) * 100.0)
            if 4 <= tk < n_t:
                jump = float(np.abs(frames[tk].astype(np.float32) - frames[tk - 1].astype(np.float32)).mean())
                bg = float(np.mean([
                    np.abs(frames[j].astype(np.float32) - frames[j - 1].astype(np.float32)).mean()
                    for j in range(tk - 3, tk)
                ]))
                b_ratios.append(jump / max(0.5, bg))
            if 2 <= tk < n_t - 2:
                pre_m = np.mean([frames[tk - 2].astype(np.float32), frames[tk - 1].astype(np.float32)], axis=0)
                post_m = np.mean([frames[tk].astype(np.float32), frames[tk + 1].astype(np.float32)], axis=0)
                trans_l1_errs.append(float(np.abs(post_m - pre_m).mean()) / 255.0)
        b_ssim_mean = float(np.mean(b_ssims)) if b_ssims else 100.0
        boundary_l1_ratio = float(np.mean(b_ratios)) if b_ratios else 1.0
        transition_smoothness = (
            max(0.0, min(1.0, 1.0 - float(np.mean(trans_l1_errs)))) * 100.0
            if trans_l1_errs
            else flicker_pct
        )

        # 3. Pathwise-TTC 180-bin HSV Hue Shift L1 (first frame vs last frame, lower is better)
        # Uses Pillow RGB->HSV (zero cv2 NumPy-ABI fragility): PIL Hue is [0..255] mapped to 180 bins [0..180)
        hue0 = np.asarray(Image.fromarray(frames[0]).convert("HSV"))[:, :, 0]
        hue1 = np.asarray(Image.fromarray(frames[-1]).convert("HSV"))[:, :, 0]
        h_first, _ = np.histogram(hue0, bins=180, range=(0, 256))
        h_last, _ = np.histogram(hue1, bins=180, range=(0, 256))
        h_first = h_first.astype(np.float64) / max(1e-6, float(h_first.sum()))
        h_last = h_last.astype(np.float64) / max(1e-6, float(h_last.sum()))
        hue_shift_l1 = float(np.abs(h_first - h_last).sum())

        # 4. Continuous Strided Motion Magnitude (k=12 frames = 0.75s)
        s_diffs = [
            float(np.abs(frames[t + motion_stride].astype(np.float32) - frames[t].astype(np.float32)).mean()) / 255.0 * 100.0
            for t in range(0, max(0, n_t - motion_stride), motion_stride)
        ]
        strided_motion = float(np.mean(s_diffs)) if s_diffs else 0.0

        rows.append({
            "video": vp.name,
            "num_frames": n_t,
            "temporal_flickering": round(flicker_pct, 4),
            "Boundary_SSIM (%)": round(b_ssim_mean, 4),
            "Boundary_L1_Ratio": round(boundary_l1_ratio, 4),
            "Transition_Smoothness (%)": round(transition_smoothness, 4),
            "Hue_Shift_L1": round(hue_shift_l1, 4),
            "Strided_Motion_L1": round(strided_motion, 4),
        })
        tracker.update(
            1,
            item_label=vp.name[:30],
            metric_summary=f"Flick={flicker_pct:.2f}% | Trans={transition_smoothness:.2f}% | B-SSIM={b_ssim_mean:.2f}% | L1R={boundary_l1_ratio:.2f}",
        )

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(
        summary=f"Flick={summary.get('temporal_flickering', 0):.2f}% | B-SSIM={summary.get('Boundary_SSIM (%)', 0):.2f}%"
    )
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "temporal_flickering_ssim_hsv", rows, summary, logger)
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Temporal Flickering, Boundary SSIM, HSV Hue Shift, Strided Motion")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--switch-latent", type=str, default=None, help="Comma-separated switch latent frames (e.g. '9' for D2 5s, '40,80,120,160,200' for D1 60s, 'none' for single-prompt)")
    ap.add_argument("--block-size", type=int, default=3)
    ap.add_argument("--motion-stride", type=int, default=12)
    args = ap.parse_args()
    evaluate_folder(
        args.video_dir,
        args.ck_dir,
        args.out_dir,
        switch_latent=parse_switch_latent_arg(args.switch_latent),
        block_size=args.block_size,
        motion_stride=args.motion_stride,
    )


if __name__ == "__main__":
    main()
