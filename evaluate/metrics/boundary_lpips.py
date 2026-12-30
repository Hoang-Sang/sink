"""Boundary Continuity LPIPS (MemRoPE Fig. 3d consecutive/junction LPIPS + Pathwise-TTC t-LPIPS).

Loads strictly offline weights from:
  <ck_dir>/13_boundary_continuity_lpips/alex.pth
  <ck_dir>/13_boundary_continuity_lpips/alexnet-owt-7be5be79.pth
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    DEFAULT_CK_DIR,
    DEFAULT_SWITCH_LATENT,
    ProgressTracker,
    aggregate_numeric_rows,
    decode_video_rgb,
    discover_videos,
    free_gpu_memory,
    get_block_aligned_switch_pixels,
    parse_switch_latent_arg,
    require_ck_path,
    resolve_device,
    save_results_bundle,
    setup_control_logger,
)


def _to_lpips_tensor(img_np: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float().to(device)
    return (t / 127.5) - 1.0


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    switch_latent: Sequence[int] = DEFAULT_SWITCH_LATENT,
    block_size: int = 3,
    device_str: str = "auto",
    logger=None,
) -> Dict[str, Any]:
    import lpips

    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_boundary_lpips"
    logger = logger or setup_control_logger("boundary_lpips", out_path / "eval_control.log")

    alex_head = require_ck_path(ck_dir, "13_boundary_continuity_lpips/alex.pth")
    alex_tv = require_ck_path(ck_dir, "13_boundary_continuity_lpips/alexnet-owt-7be5be79.pth")

    # Stage offline torchvision alexnet checkpoint into TORCH_HOME so lpips never downloads from internet
    torch_cache = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch")) / "hub" / "checkpoints"
    torch_cache.mkdir(parents=True, exist_ok=True)
    dst_tv = torch_cache / alex_tv.name
    if not dst_tv.is_file() or dst_tv.stat().st_size != alex_tv.stat().st_size:
        shutil.copy2(alex_tv, dst_tv)

    logger.info("Loading LPIPS AlexNet offline from %s + %s", alex_head, alex_tv)
    loss_fn = lpips.LPIPS(net="alex", model_path=str(alex_head)).to(device).eval()

    videos = discover_videos(video_dir)
    tracker = ProgressTracker(len(videos), "Boundary_LPIPS", logger, device=device)
    rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for vp in videos:
            frames, _ = decode_video_rgb(vp, stride=1)
            n_t = len(frames)
            sw_dec = get_block_aligned_switch_pixels(n_t, switch_latent, block_size=block_size)

            # 1. Exact switch junction LPIPS (tk - 1, tk)
            j_vals = [
                float(loss_fn(_to_lpips_tensor(frames[tk - 1], device), _to_lpips_tensor(frames[tk], device)).item())
                for tk in sw_dec
                if 1 <= tk < n_t
            ]

            # 2. Chunk-boundary t-LPIPS every 12 decoded frames (3 latent frames)
            c_vals = [
                float(loss_fn(_to_lpips_tensor(frames[t - 1], device), _to_lpips_tensor(frames[t], device)).item())
                for t in range(12, n_t, 12)
            ]

            # 3. Strided motion LPIPS (k = 12 frames = 0.75s, Pathwise-TTC App. D)
            m_vals = [
                float(loss_fn(_to_lpips_tensor(frames[t], device), _to_lpips_tensor(frames[t + 12], device)).item())
                for t in range(0, max(0, n_t - 12), 24)
            ]

            rec = {
                "video": vp.name,
                "Switch_Boundary_LPIPS": round(float(np.mean(j_vals)) if j_vals else 0.0, 4),
                "Chunk_tLPIPS": round(float(np.mean(c_vals)) if c_vals else 0.0, 4),
                "Strided_Motion_LPIPS": round(float(np.mean(m_vals)) if m_vals else 0.0, 4),
            }
            rows.append(rec)
            tracker.update(
                1,
                item_label=vp.name[:30],
                metric_summary=f"SwLPIPS={rec['Switch_Boundary_LPIPS']:.3f} | tLPIPS={rec['Chunk_tLPIPS']:.3f} | MotLPIPS={rec['Strided_Motion_LPIPS']:.3f}",
            )

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(summary=f"Switch_LPIPS={summary.get('Switch_Boundary_LPIPS', 0):.4f}")
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "boundary_lpips", rows, summary, logger)

    del loss_fn
    free_gpu_memory()
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Boundary Continuity & Motion LPIPS")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--switch-latent", type=str, default=None)
    ap.add_argument("--block-size", type=int, default=3)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    evaluate_folder(
        args.video_dir,
        args.ck_dir,
        args.out_dir,
        switch_latent=parse_switch_latent_arg(args.switch_latent),
        block_size=args.block_size,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
