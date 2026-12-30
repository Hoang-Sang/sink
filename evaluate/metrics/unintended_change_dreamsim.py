"""Unintended Background Change — Bit-for-Bit Aligned with Residual Guidance Supp. §D.2 (Table 6).

Exact official specification (Residual Guidance Supp. §D.2 Table 6):
  - For each prompt switch k at pixel frame t_k:
      * Reference frame   : last pre-switch frame `frames[max(0, t_k - 1)]`.
      * Post-switch chunks: split post-switch segment starting at t_k into chunks of `chunk_frames = 4 * block_size`
                            (12 decoded frames for Wan2.1 3-latent blocks).
      * Detection & Mask  : OWLv2 detects the changed object on pre-switch & post-switch frames;
                            SAM 2.1 (Hiera-Tiny) produces pixel-level foreground masks; union mask removes
                            the changed object so only background pixels remain.
                            (Strict fail-fast if `sam2` package is missing unless `--allow-bbox-fallback` is passed.)
      * Metrics reported  :
          - Unintended_DreamSim_bg_Switch (↓) : DreamSim(bg) between last pre-switch frame and the switch chunk (chunk 0).
          - Unintended_DreamSim_bg_Mean   (↓) : Mean DreamSim(bg) across the first 4 post-switch chunks (chunks 0..3).
          - Unintended_DreamSim_bg        (↓) : Alias of `Unintended_DreamSim_bg_Mean` for unified table compatibility.
          - DreamSim_CrossClip_Sim (%)    (↑) : Cross-clip DreamSim background similarity on 2s clip first frames
                                                (matches VBench-Long `background_consistency` clip2clip backbone).

Loads strictly offline weights from:
  <ck_dir>/12_unintended_change_owlv2_dreamsim/owlv2-base-patch16-ensemble/
  <ck_dir>/12_unintended_change_owlv2_dreamsim/dreamsim_ensemble/
  <ck_dir>/11_edit_locality_sam2/sam2.1_hiera_tiny.pt + sam2.1_hiera_t.yaml
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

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
from metrics.edit_locality_and_entity_reentry import (
    _STOPWORDS,
    apply_pixel_mask_out,
    load_sam2_predictor_offline,
    segment_boxes_with_sam2,
)


def _owlv2_detect_boxes(
    owl_mdl: Owlv2ForObjectDetection,
    owl_proc: Owlv2Processor,
    img_np: np.ndarray,
    labels: List[str],
    device: torch.device,
    thresh: float = 0.20,
) -> List[Tuple[int, int, int, int]]:
    pil = Image.fromarray(img_np)
    inp = owl_proc(text=[labels], images=pil, return_tensors="pt").to(device)
    with torch.no_grad():
        out = owl_mdl(**inp)
    res = owl_proc.post_process_object_detection(
        out, threshold=thresh, target_sizes=torch.tensor([pil.size[::-1]], device=device)
    )[0]
    h, w = img_np.shape[:2]
    boxes: List[Tuple[int, int, int, int]] = []
    for box in res["boxes"].detach().cpu().numpy():
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 > x0 + 4 and y1 > y0 + 4:
            boxes.append((x0, y0, x1, y1))
    return boxes


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    prompts_jsonl: Optional[Path] = DEFAULT_PROMPTS_JSONL,
    entity_query: Optional[str] = None,
    switch_latent: Sequence[int] = DEFAULT_SWITCH_LATENT,
    block_size: int = 3,
    num_post_chunks: int = 4,
    allow_bbox_fallback: bool = False,
    device_str: str = "auto",
    logger=None,
) -> Dict[str, Any]:
    from dreamsim import dreamsim

    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_unintended_change_dreamsim"
    logger = logger or setup_control_logger("unintended_change_dreamsim", out_path / "eval_control.log")

    owl_dir = require_ck_path(ck_dir, "12_unintended_change_owlv2_dreamsim/owlv2-base-patch16-ensemble")
    ds_dir = require_ck_path(ck_dir, "12_unintended_change_owlv2_dreamsim/dreamsim_ensemble")
    sam2_dir = require_ck_path(ck_dir, "11_edit_locality_sam2")

    sam2_predictor = load_sam2_predictor_offline(sam2_dir, device, allow_bbox_fallback=allow_bbox_fallback, logger=logger)
    mask_mode = "sam2.1_pixel" if sam2_predictor is not None else "bbox_fallback"

    videos = discover_videos(video_dir)
    stories = load_story_prompts(prompts_jsonl)

    logger.info(
        "Loading OWLv2 (%s) & DreamSim (%s) offline | mask_mode=%s | post_chunks=%d",
        owl_dir.name,
        ds_dir.name,
        mask_mode,
        num_post_chunks,
    )
    owl_proc = Owlv2Processor.from_pretrained(str(owl_dir), local_files_only=True)
    owl_mdl = Owlv2ForObjectDetection.from_pretrained(str(owl_dir), local_files_only=True).to(device).eval()
    ds_model, ds_preprocess = dreamsim(pretrained=True, device=str(device), cache_dir=str(ds_dir))

    chunk_frames = 4 * block_size  # 12 decoded frames per 3-latent Wan2.1 chunk
    tracker = ProgressTracker(len(videos), "Unintended_DreamSim", logger, device=device)
    rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for vp in videos:
            frames, fps = decode_video_rgb(vp, stride=1)
            n_t = len(frames)
            prompts = match_prompts_for_video(vp, stories)
            sw_dec, seg_bounds = resolve_switch_pixels(n_t, len(prompts), switch_latent, block_size=block_size)

            switch_chunk_dists: List[float] = []
            mean_4chunk_dists: List[float] = []

            for ki, tk in enumerate(sw_dec):
                if ki + 1 >= len(prompts):
                    break
                # Exact Residual Guidance §D.2: last pre-switch frame vs switch chunk & 4 post-switch chunks
                f_pre = frames[max(0, tk - 1)]
                seg_end = seg_bounds[ki + 2]

                if entity_query:
                    lbls = [s.strip() for s in entity_query.split(".") if s.strip()]
                else:
                    wa = set(re.findall(r"[a-zA-Z]{3,}", prompts[ki].lower())) - _STOPWORDS
                    wb = set(re.findall(r"[a-zA-Z]{3,}", prompts[ki + 1].lower())) - _STOPWORDS
                    lbls = sorted(wa ^ wb)[:4] or ["person", "object"]

                boxes_pre = _owlv2_detect_boxes(owl_mdl, owl_proc, f_pre, lbls, device)
                mask_pre = segment_boxes_with_sam2(sam2_predictor, f_pre, boxes_pre)

                per_chunk_ds: List[float] = []
                for c_idx in range(num_post_chunks):
                    c_lo = tk + c_idx * chunk_frames
                    if c_lo >= seg_end:
                        break
                    c_hi = min(seg_end, c_lo + chunk_frames)
                    f_post = frames[(c_lo + c_hi - 1) // 2]

                    boxes_post = _owlv2_detect_boxes(owl_mdl, owl_proc, f_post, lbls, device)
                    mask_post = segment_boxes_with_sam2(sam2_predictor, f_post, boxes_post)
                    union_mask = mask_pre | mask_post

                    m_pre, m_post = apply_pixel_mask_out([f_pre, f_post], union_mask)
                    t1 = ds_preprocess(Image.fromarray(m_pre)).to(device)
                    t2 = ds_preprocess(Image.fromarray(m_post)).to(device)
                    per_chunk_ds.append(float(ds_model(t1, t2).item()))

                if per_chunk_ds:
                    switch_chunk_dists.append(per_chunk_ds[0])
                    mean_4chunk_dists.append(float(np.mean(per_chunk_ds)))

            # Cross-clip DreamSim similarity across 2s clip first frames (matches VBench-Long clip2clip)
            step_2s = max(1, int(round(2.0 * fps)))
            clip_idx = list(range(0, n_t, step_2s))
            cc_sims = []
            for i in range(len(clip_idx) - 1):
                t1 = ds_preprocess(Image.fromarray(frames[clip_idx[i]])).to(device)
                t2 = ds_preprocess(Image.fromarray(frames[clip_idx[i + 1]])).to(device)
                cc_sims.append((1.0 - float(ds_model(t1, t2).item())) * 100.0)

            mean_bg = float(np.mean(mean_4chunk_dists)) if mean_4chunk_dists else 0.0
            sw_bg = float(np.mean(switch_chunk_dists)) if switch_chunk_dists else 0.0
            rec = {
                "video": vp.name,
                "mask_mode": mask_mode,
                "Unintended_DreamSim_bg_Switch": round(sw_bg, 4),
                "Unintended_DreamSim_bg_Mean": round(mean_bg, 4),
                "Unintended_DreamSim_bg": round(mean_bg, 4),
                "DreamSim_CrossClip_Sim (%)": round(float(np.mean(cc_sims)) if cc_sims else 100.0, 4),
            }
            rows.append(rec)
            tracker.update(
                1,
                item_label=vp.name[:30],
                metric_summary=f"SwitchBG={sw_bg:.3f} | Mean4BG={mean_bg:.3f} | CrossSim={rec['DreamSim_CrossClip_Sim (%)']:.1f}%",
            )

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(
        summary=f"SwitchBG={summary.get('Unintended_DreamSim_bg_Switch', 0):.4f} | Mean4BG={summary.get('Unintended_DreamSim_bg_Mean', 0):.4f}"
    )
    summary["mask_mode"] = mask_mode
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "unintended_change_dreamsim", rows, summary, logger)

    del owl_mdl, ds_model, sam2_predictor
    free_gpu_memory()
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Official Residual Guidance §D.2 Unintended Background Change (OWLv2 + SAM 2.1 + DreamSim)")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_JSONL)
    ap.add_argument("--switch-latent", type=str, default=None)
    ap.add_argument("--entity-query", type=str, default=None, help="Optional dot-separated object labels")
    ap.add_argument("--block-size", type=int, default=3)
    ap.add_argument("--num-post-chunks", type=int, default=4, help="Residual Guidance Table 6 official = 4 chunks")
    ap.add_argument("--allow-bbox-fallback", action="store_true", help="Allow bbox masking if official `sam2` is not installed")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    evaluate_folder(
        video_dir=args.video_dir,
        ck_dir=args.ck_dir,
        out_dir=args.out_dir,
        prompts_jsonl=args.prompts_jsonl,
        switch_latent=parse_switch_latent_arg(args.switch_latent),
        entity_query=args.entity_query,
        block_size=args.block_size,
        num_post_chunks=args.num_post_chunks,
        allow_bbox_fallback=args.allow_bbox_fallback,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
