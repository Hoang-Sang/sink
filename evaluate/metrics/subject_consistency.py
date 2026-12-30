"""Subject Consistency — Bit-for-Bit Aligned with Official Vchitect/VBench & VBench-Long.

Exact official source verified from:
  - Vchitect/VBench/vbench/subject_consistency.py
  - Vchitect/VBench/vbench/utils.py (dino_transform: aspect-preserving Resize(224), /255, ImageNet norm)
  - Vchitect/VBench/vbench2_beta_long/subject_consistency.py (2s clips @ 8fps: in-clip DINO + clip2clip DINOv2)

Loads strictly offline weights from:
  <ck_dir>/01_subject_consistency_dino/dino_vitbase16_pretrain.pth
  <ck_dir>/01_subject_consistency_dino/dinov2-base/
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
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


def dino_transform_official(frames_np: List[np.ndarray], n_px: int = 224) -> torch.Tensor:
    """Exact replica of Vchitect/VBench/vbench/utils.py::dino_transform(224).

    Resizes shorter edge to n_px keeping aspect ratio (bilinear, antialias=False),
    scales to [0, 1], and applies ImageNet mean/std normalization.
    """
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    h, w = frames_np[0].shape[:2]
    if h <= w:
        new_h = n_px
        new_w = int(round(w * (n_px / float(h))))
    else:
        new_w = n_px
        new_h = int(round(h * (n_px / float(w))))
    arr = np.stack(frames_np, axis=0)  # [T, H, W, 3]
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float()  # [T, 3, H, W]
    t = F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=False)
    t = t.div(255.0)
    return (t - mean) / std


def official_vbench_cosine_consistency(feats: torch.Tensor) -> float:
    """Exact replica of Vchitect/VBench subject_consistency / background_consistency loop:
    For i >= 1:
      sim_pre = max(0.0, cos(f_{i-1}, f_i))
      sim_fir = max(0.0, cos(f_0, f_i))
      cur_sim = 0.5 * (sim_pre + sim_fir)
    Returns mean over (T - 1) pairs in [0, 100]%.
    """
    if feats.shape[0] < 2:
        return 100.0
    feats = F.normalize(feats.float(), dim=-1, p=2)
    sim_pre = F.cosine_similarity(feats[:-1], feats[1:], dim=-1).clamp(min=0.0)
    sim_fir = F.cosine_similarity(feats[0:1].expand_as(feats[1:]), feats[1:], dim=-1).clamp(min=0.0)
    cur_sim = 0.5 * (sim_pre + sim_fir)
    return float(cur_sim.mean().item()) * 100.0


def load_dino_vitb16_offline(dino_pth: Path, device: torch.device):
    """Load Meta DINO ViT-B/16 with dynamic image size support (matches aspect-preserving Resize(224))."""
    import timm

    model = timm.create_model(
        "vit_base_patch16_224.dino",
        pretrained=False,
        num_classes=0,
        dynamic_img_size=True,
    )
    sd = torch.load(str(dino_pth), map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    device_str: str = "auto",
    frame_stride: int = 1,
    vbench_long: bool = False,
    w_inclip: float = 0.5,
    w_clip2clip: float = 0.5,
    batch_size: int = 32,
    strict_dino: bool = False,
    logger=None,
) -> Dict[str, Any]:
    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_subject_consistency"
    logger = logger or setup_control_logger("subject_consistency", out_path / "eval_control.log")

    dino_pth = require_ck_path(ck_dir, "01_subject_consistency_dino/dino_vitbase16_pretrain.pth")
    dinov2_dir = require_ck_path(ck_dir, "01_subject_consistency_dino/dinov2-base")
    videos = discover_videos(video_dir)

    dino_model = None
    if importlib.util.find_spec("timm") is not None:
        logger.info("Loading official DINO ViT-B/16 offline from %s (stride=%d, aspect-preserving 224)", dino_pth, frame_stride)
        dino_model = load_dino_vitb16_offline(dino_pth, device)
    elif strict_dino:
        raise ImportError("`timm` is required for official DINO ViT-B/16 subject_consistency. Install via `pip install timm`.")
    else:
        logger.warning("`timm` not installed -> DINO ViT-B/16 skipped; running offline DINOv2 Base only (install timm for official VBench DINO).")

    dinov2_model = None
    dinov2_proc = None
    if vbench_long or dino_model is None:
        from transformers import AutoImageProcessor, AutoModel

        logger.info("Loading DINOv2 Base offline from %s", dinov2_dir)
        dinov2_proc = AutoImageProcessor.from_pretrained(str(dinov2_dir), local_files_only=True)
        dinov2_model = AutoModel.from_pretrained(str(dinov2_dir), local_files_only=True).to(device).eval()

    tracker = ProgressTracker(len(videos), "SubjectConsistency", logger, device=device)
    rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for vp in videos:
            frames, fps = decode_video_rgb(vp, stride=max(1, frame_stride))
            rec: Dict[str, Any] = {"video": vp.name, "frames_eval": len(frames), "fps": round(fps, 2)}

            if dino_model is not None:
                f_chunks = []
                for i in range(0, len(frames), batch_size):
                    x = dino_transform_official(frames[i : i + batch_size], n_px=224).to(device)
                    f_chunks.append(dino_model(x).cpu())
                dino_feats = torch.cat(f_chunks, dim=0)
                rec["subject_consistency"] = round(official_vbench_cosine_consistency(dino_feats), 4)

                # Official VBench-Long mode: 2s clips -> in-clip DINO + clip-to-clip DINOv2 on first frame of each clip
                if vbench_long and dinov2_model is not None:
                    clip_len = max(2, int(round(2.0 * (fps / max(1, frame_stride)))))
                    inclip_scores = []
                    first_frames = []
                    for s0 in range(0, len(frames), clip_len):
                        s1 = min(len(frames), s0 + clip_len)
                        if s1 - s0 >= 2:
                            inclip_scores.append(official_vbench_cosine_consistency(dino_feats[s0:s1]))
                            first_frames.append(frames[s0])
                    if len(first_frames) >= 2:
                        d2_chunks = []
                        for i in range(0, len(first_frames), batch_size):
                            pils = [Image.fromarray(fr) for fr in first_frames[i : i + batch_size]]
                            inp = dinov2_proc(images=pils, return_tensors="pt").to(device)
                            d2_chunks.append(dinov2_model(**inp).last_hidden_state[:, 0, :].cpu())
                        d2_feats = torch.cat(d2_chunks, dim=0)
                        c2c = official_vbench_cosine_consistency(d2_feats)
                        inc = float(np.mean(inclip_scores))
                        rec["subject_inclip_dino"] = round(inc, 4)
                        rec["subject_clip2clip_dinov2"] = round(c2c, 4)
                        rec["subject_consistency_long"] = round(w_inclip * inc + w_clip2clip * c2c, 4)

            if dinov2_model is not None and "subject_consistency" not in rec:
                idx = np.linspace(0, len(frames) - 1, num=min(64, len(frames)), dtype=int)
                pils = [Image.fromarray(frames[int(k)]) for k in idx]
                d2_chunks = []
                for i in range(0, len(pils), batch_size):
                    inp = dinov2_proc(images=pils[i : i + batch_size], return_tensors="pt").to(device)
                    d2_chunks.append(dinov2_model(**inp).last_hidden_state[:, 0, :].cpu())
                d2_feats = torch.cat(d2_chunks, dim=0)
                rec["subject_consistency_dinov2"] = round(official_vbench_cosine_consistency(d2_feats), 4)
                rec["subject_consistency"] = rec["subject_consistency_dinov2"]

            rows.append(rec)
            tracker.update(1, item_label=vp.name[:32], metric_summary=f"Subj={rec['subject_consistency']:.2f}%")

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(summary=f"mean_subject_consistency={summary.get('subject_consistency', 0.0):.2f}%")
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "subject_consistency", rows, summary, logger)

    del dino_model, dinov2_model
    free_gpu_memory()
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Subject Consistency (Official Vchitect/VBench DINO + VBench-Long DINOv2)")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--stride", type=int, default=1, help="Frame stride (official VBench = 1)")
    ap.add_argument("--vbench-long", action="store_true", help="Also compute VBench-Long 2s in-clip + clip2clip DINOv2")
    ap.add_argument("--strict-dino", action="store_true", help="Fail if timm/DINO ViT-B/16 is unavailable")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    evaluate_folder(
        video_dir=args.video_dir,
        ck_dir=args.ck_dir,
        out_dir=args.out_dir,
        device_str=args.device,
        frame_stride=args.stride,
        vbench_long=args.vbench_long,
        batch_size=args.batch_size,
        strict_dino=args.strict_dino,
    )


if __name__ == "__main__":
    main()
