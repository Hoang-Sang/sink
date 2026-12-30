"""Video-Text Alignment (Anchor Forcing 6x10s ViCLIP + VBench overall_consistency).

Stages offline checkpoint from:
  <ck_dir>/09_video_text_viclip/ViClip-InternVid-10M-FLT.pth
into VBench's local cache and evaluates segment-wise ViCLIP (exact Anchor Forcing Sec. 4.2 protocol).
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


def _stage_viclip_cache(viclip_pth: Path) -> Path:
    cache_root = Path(os.environ.get("VBENCH_CACHE_DIR", Path.home() / ".cache" / "vbench"))
    dst = cache_root / "ViCLIP" / "ViClip-InternVid-10M-FLT.pth"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or dst.stat().st_size != viclip_pth.stat().st_size:
        shutil.copy2(viclip_pth, dst)
    return dst


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    prompts_jsonl: Optional[Path] = DEFAULT_PROMPTS_JSONL,
    switch_latent: Sequence[int] = DEFAULT_SWITCH_LATENT,
    block_size: int = 3,
    device_str: str = "auto",
    logger=None,
) -> Dict[str, Any]:
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    from vbench.third_party.ViCLIP.viclip import ViCLIP
    from vbench.third_party.ViCLIP.simple_tokenizer import SimpleTokenizer

    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_viclip_score"
    logger = logger or setup_control_logger("viclip_score", out_path / "eval_control.log")

    viclip_pth = require_ck_path(ck_dir, "09_video_text_viclip/ViClip-InternVid-10M-FLT.pth")
    _stage_viclip_cache(viclip_pth)
    videos = discover_videos(video_dir)
    stories = load_story_prompts(prompts_jsonl)

    logger.info("Loading ViCLIP InternVid-10M-FLT offline from %s", viclip_pth)
    tokenizer = SimpleTokenizer()
    model = ViCLIP(tokenizer=tokenizer, pretrain=str(viclip_pth)).to(device).eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)

    tracker = ProgressTracker(len(videos), "ViCLIP", logger, device=device)
    rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for vp in videos:
            frames, _ = decode_video_rgb(vp, stride=1)
            n_t = len(frames)
            prompts = match_prompts_for_video(vp, stories)
            _, seg_bounds = resolve_switch_pixels(n_t, len(prompts), switch_latent, block_size=block_size)

            seg_scores: List[float] = []
            for si, pr in enumerate(prompts):
                f0, f1 = seg_bounds[si], max(seg_bounds[si] + 1, seg_bounds[si + 1])
                sidx = np.linspace(f0, min(n_t - 1, f1 - 1), num=8, dtype=int)
                clip_imgs = [
                    torch.from_numpy(np.asarray(Image.fromarray(frames[int(k)]).resize((224, 224), Image.BICUBIC), dtype=np.float32))
                    .permute(2, 0, 1)
                    / 255.0
                    for k in sidx
                ]
                vid_t = (torch.stack(clip_imgs, dim=0).unsqueeze(0).to(device) - mean) / std  # [1, 8, 3, 224, 224]
                v_feat = model.get_vid_features(vid_t)
                v_feat = v_feat / v_feat.norm(dim=-1, keepdim=True)
                t_feat = model.get_text_features(pr)
                t_feat = t_feat / t_feat.norm(dim=-1, keepdim=True)
                seg_scores.append(float((v_feat @ t_feat.T).item()) * 100.0)

            rec: Dict[str, Any] = {
                "video": vp.name,
                "ViCLIP_Mean (%)": round(float(np.mean(seg_scores)), 4),
                "ViCLIP_Tail_Seg3to5 (%)": round(float(np.mean(seg_scores[3:])) if len(seg_scores) >= 4 else float(np.mean(seg_scores)), 4),
            }
            for i, sc in enumerate(seg_scores):
                rec[f"viclip_seg{i}"] = round(sc, 4)
            rows.append(rec)
            tracker.update(1, item_label=vp.name[:30], metric_summary=f"ViCLIP={rec['ViCLIP_Mean (%)']:.2f}%")

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(summary=f"mean_ViCLIP={summary.get('ViCLIP_Mean (%)', 0.0):.2f}%")
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "viclip_score", rows, summary, logger)

    del model
    free_gpu_memory()
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Segment-Wise ViCLIP Alignment (Anchor Forcing protocol)")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_JSONL)
    ap.add_argument("--switch-latent", type=str, default=None)
    ap.add_argument("--block-size", type=int, default=3)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    evaluate_folder(
        args.video_dir,
        args.ck_dir,
        args.out_dir,
        args.prompts_jsonl,
        switch_latent=parse_switch_latent_arg(args.switch_latent),
        block_size=args.block_size,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
