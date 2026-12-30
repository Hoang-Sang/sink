"""HotSwap Edit Locality (Delta_CLIP_I & Delta_DINO) + Entity Re-Entry DINOv2 Identity.

Bit-for-Bit Aligned with HotSwap App. §8.2:
  - Around each prompt switch at time t (actual decoded fps):
      Pre-switch window  : [t - 1.0s, t - 0.5s) -> 4 uniformly spaced frames (excluding transition)
      Post-switch window : [t + 0.5s, t + 1.0s) -> 4 uniformly spaced frames (excluding transition)
  - Grounding DINO (Swin-T) detects the highest-scoring bounding box on the middle frame of each
    window (pre-window queried with old prompt content; post-window queried with new prompt content).
  - SAM 2.1 (Hiera-Tiny) refines each bounding box into a pixel-level foreground mask, taking the
    union mask M = M_pre U M_post to mask out the edited subject across both 4-frame windows.
    (Strict fail-fast if `sam2` package is missing unless `--allow-bbox-fallback` is explicitly passed.)
  - Window-averaged and L2 re-normalized embeddings:
      Delta_CLIP_I = cos(mean_norm(CLIP_L14(masked_pre)), mean_norm(CLIP_L14(masked_post)))
                   - cos(mean_norm(CLIP_L14(full_pre)),   mean_norm(CLIP_L14(full_post)))
      Delta_DINO   = cos(mean_norm(DINO_B16(masked_pre)), mean_norm(DINO_B16(masked_post)))
                   - cos(mean_norm(DINO_B16(full_pre)),   mean_norm(DINO_B16(full_post)))
    where DINO_B16 is Meta DINO ViT-B/16 with exact VBench aspect-preserving Resize(224).
  - Also computes Entity Re-Entry DINOv2 Crop Identity across segments (Birth-to-Return).

Loads strictly offline weights from:
  <ck_dir>/10_edit_locality_grounding_dino/
  <ck_dir>/11_edit_locality_sam2/sam2.1_hiera_tiny.pt + sam2.1_hiera_t.yaml
  <ck_dir>/01_subject_consistency_dino/dino_vitbase16_pretrain.pth
  <ck_dir>/01_subject_consistency_dino/dinov2-base/
  <ck_dir>/08_prompt_switch_clip_vit_l14/
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    CLIPModel,
    CLIPProcessor,
)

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
from metrics.subject_consistency import dino_transform_official, load_dino_vitb16_offline

_STOPWORDS = {
    "the", "and", "with", "into", "from", "over", "under", "beside", "near", "then",
    "that", "this", "while", "through", "across", "around", "about", "after", "before",
    "there", "their", "where", "which", "becomes", "turns", "changes", "now", "still",
    "slowly", "quickly", "suddenly", "begins", "starts", "continues", "camera", "scene",
}


def extract_directional_queries(prompt_old: str, prompt_new: str) -> Tuple[str, str]:
    """Return (old_query, new_query) for Grounding DINO: old-only words for pre-window, new-only words for post-window."""
    wa = set(re.findall(r"[a-zA-Z]{3,}", prompt_old.lower())) - _STOPWORDS
    wb = set(re.findall(r"[a-zA-Z]{3,}", prompt_new.lower())) - _STOPWORDS
    old_only = sorted(wa - wb)[:4]
    new_only = sorted(wb - wa)[:4]
    sym_diff = sorted(wa ^ wb)[:4]
    q_old = " . ".join(old_only or sym_diff) + " ." if (old_only or sym_diff) else "person . subject . object ."
    q_new = " . ".join(new_only or sym_diff) + " ." if (new_only or sym_diff) else "person . subject . object ."
    return q_old, q_new


def load_sam2_predictor_offline(sam2_dir: Path, device: torch.device, allow_bbox_fallback: bool, logger):
    """Load official Meta SAM 2.1 (Hiera-Tiny) image predictor strictly offline."""
    sam2_pt = require_ck_path(sam2_dir, "sam2.1_hiera_tiny.pt")
    sam2_yaml = require_ck_path(sam2_dir, "sam2.1_hiera_t.yaml")

    if importlib.util.find_spec("sam2") is None:
        if allow_bbox_fallback:
            logger.warning(
                "SAM 2.1 package (`sam2`) not installed -> using --allow-bbox-fallback (NOT official HotSwap pixel mask!). "
                "Install official SAM 2 via `pip install git+https://github.com/facebookresearch/sam2.git`."
            )
            return None
        raise ImportError(
            "Official HotSwap §8.2 / Residual Guidance §D.2 requires Meta SAM 2.1 pixel masks, but `sam2` is not installed.\n"
            f"Offline checkpoint is already staged at: {sam2_pt}\n"
            "Install `sam2` (`pip install git+https://github.com/facebookresearch/sam2.git`) or explicitly pass `--allow-bbox-fallback`."
        )

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    # Hydra inside `sam2` resolves package-relative config names like "configs/sam2.1/sam2.1_hiera_t.yaml"
    try:
        sam2_model = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", str(sam2_pt), device=str(device))
    except Exception:
        sam2_model = build_sam2(str(sam2_yaml), str(sam2_pt), device=str(device))
    logger.info("Loaded official SAM 2.1 Hiera-Tiny pixel predictor offline from %s", sam2_pt)
    return SAM2ImagePredictor(sam2_model)


def segment_boxes_with_sam2(
    sam2_predictor,
    img_np: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
) -> np.ndarray:
    """Return boolean [H, W] pixel mask covering all detected boxes via SAM 2.1 (or bbox mask if fallback enabled)."""
    h, w = img_np.shape[:2]
    union_mask = np.zeros((h, w), dtype=bool)
    if not boxes:
        return union_mask

    if sam2_predictor is None:
        for x0, y0, x1, y1 in boxes:
            union_mask[y0:y1, x0:x1] = True
        return union_mask

    sam2_predictor.set_image(img_np)
    for x0, y0, x1, y1 in boxes:
        box_arr = np.array([x0, y0, x1, y1], dtype=np.float32)
        masks, scores, _ = sam2_predictor.predict(box=box_arr[None, :], multimask_output=True)
        best_idx = int(np.argmax(scores))
        union_mask |= masks[best_idx].astype(bool)
    return union_mask


def apply_pixel_mask_out(frames_np: List[np.ndarray], mask: np.ndarray, fill_value: int = 128) -> List[np.ndarray]:
    """Zero/neutralize foreground pixels in `mask` across all frames in a window (background-only view)."""
    out = []
    for fr in frames_np:
        cp = fr.copy()
        if mask.any():
            cp[mask] = fill_value
        out.append(cp)
    return out


def _detect_boxes_ranked(
    gdino_model,
    gdino_proc,
    img_np: np.ndarray,
    text_query: str,
    device: torch.device,
    box_thresh: float = 0.28,
) -> List[Tuple[Tuple[int, int, int, int], float]]:
    pil = Image.fromarray(img_np)
    inp = gdino_proc(images=pil, text=text_query, return_tensors="pt").to(device)
    with torch.no_grad():
        out = gdino_model(**inp)
    res = gdino_proc.post_process_grounded_object_detection(
        out, inp["input_ids"], threshold=box_thresh, text_threshold=0.25, target_sizes=[pil.size[::-1]]
    )[0]
    h, w = img_np.shape[:2]
    scored: List[Tuple[Tuple[int, int, int, int], float]] = []
    for box, score in zip(res["boxes"].detach().cpu().numpy(), res["scores"].detach().cpu().numpy()):
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 > x0 + 4 and y1 > y0 + 4:
            scored.append(((x0, y0, x1, y1), float(score)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def _window_embed_clip_l14(model: CLIPModel, proc: CLIPProcessor, imgs: List[np.ndarray], device: torch.device) -> torch.Tensor:
    """Embed a window of frames with CLIP ViT-L/14, average, and L2 re-normalize (HotSwap §8.2)."""
    inp = proc(images=[Image.fromarray(im) for im in imgs], return_tensors="pt").to(device)
    with torch.no_grad():
        vis = model.vision_model(pixel_values=inp["pixel_values"]).pooler_output
        emb = F.normalize(model.visual_projection(vis).float(), dim=-1)
    return F.normalize(emb.mean(dim=0), dim=0)


def _window_embed_dino_b16(dino_model, imgs: List[np.ndarray], device: torch.device) -> torch.Tensor:
    """Embed a window of frames with official DINO ViT-B/16 (VBench Resize 224), average, and L2 re-normalize."""
    x = dino_transform_official(imgs, n_px=224).to(device)
    with torch.no_grad():
        emb = F.normalize(dino_model(x).float(), dim=-1)
    return F.normalize(emb.mean(dim=0), dim=0)


def _embed_dinov2(model, proc, imgs: List[np.ndarray], device: torch.device) -> torch.Tensor:
    inp = proc(images=[Image.fromarray(im) for im in imgs], return_tensors="pt").to(device)
    with torch.no_grad():
        cls = model(**inp).last_hidden_state[:, 0, :]
        return F.normalize(cls.float(), dim=-1)


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    prompts_jsonl: Optional[Path] = DEFAULT_PROMPTS_JSONL,
    entity_query: Optional[str] = None,
    switch_latent: Sequence[int] = DEFAULT_SWITCH_LATENT,
    block_size: int = 3,
    window_frames: int = 4,
    allow_bbox_fallback: bool = False,
    allow_dinov2_fallback: bool = False,
    device_str: str = "auto",
    logger=None,
) -> Dict[str, Any]:
    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_edit_locality_and_entity_reentry"
    logger = logger or setup_control_logger("edit_locality_and_entity_reentry", out_path / "eval_control.log")

    gdino_dir = require_ck_path(ck_dir, "10_edit_locality_grounding_dino")
    sam2_dir = require_ck_path(ck_dir, "11_edit_locality_sam2")
    dino_pth = require_ck_path(ck_dir, "01_subject_consistency_dino/dino_vitbase16_pretrain.pth")
    dinov2_dir = require_ck_path(ck_dir, "01_subject_consistency_dino/dinov2-base")
    clip_dir = require_ck_path(ck_dir, "08_prompt_switch_clip_vit_l14")

    sam2_predictor = load_sam2_predictor_offline(sam2_dir, device, allow_bbox_fallback=allow_bbox_fallback, logger=logger)

    dino_b16 = None
    if importlib.util.find_spec("timm") is not None:
        logger.info("Loading official DINO ViT-B/16 offline from %s for HotSwap §8.2 Delta_DINO", dino_pth)
        dino_b16 = load_dino_vitb16_offline(dino_pth, device)
    elif allow_dinov2_fallback:
        logger.warning("`timm` not installed -> using --allow-dinov2-fallback for Delta_DINO (NOT official DINO ViT-B/16!).")
    else:
        raise ImportError(
            "Official HotSwap §8.2 Delta_DINO requires Meta DINO ViT-B/16 (`timm` package).\n"
            "Install `timm` (`pip install timm`) or explicitly pass `--allow-dinov2-fallback`."
        )

    logger.info("Loading Grounding-DINO (%s), DINOv2 (%s), CLIP ViT-L/14 (%s) offline", gdino_dir.name, dinov2_dir.name, clip_dir.name)
    gdino_proc = AutoProcessor.from_pretrained(str(gdino_dir), local_files_only=True)
    gdino_mdl = AutoModelForZeroShotObjectDetection.from_pretrained(str(gdino_dir), local_files_only=True).to(device).eval()
    d2_proc = AutoImageProcessor.from_pretrained(str(dinov2_dir), local_files_only=True)
    d2_mdl = AutoModel.from_pretrained(str(dinov2_dir), local_files_only=True).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained(str(clip_dir), local_files_only=True)
    clip_mdl = CLIPModel.from_pretrained(str(clip_dir), local_files_only=True).to(device).eval()

    videos = discover_videos(video_dir)
    stories = load_story_prompts(prompts_jsonl)
    tracker = ProgressTracker(len(videos), "EditLocality_ReEntry", logger, device=device)
    rows: List[Dict[str, Any]] = []

    mask_mode = "sam2.1_pixel" if sam2_predictor is not None else "bbox_fallback"
    dino_mode = "dino_vitb16_official" if dino_b16 is not None else "dinov2_fallback"

    for vp in videos:
        frames, fps = decode_video_rgb(vp, stride=1)
        n_t = len(frames)
        prompts = match_prompts_for_video(vp, stories)
        sw_dec, _ = resolve_switch_pixels(n_t, len(prompts), switch_latent, block_size=block_size)

        # HotSwap §8.2 exact windows: [t - 1.0s, t - 0.5s) and [t + 0.5s, t + 1.0s), 4 uniform frames each
        half_sec = max(1, int(round(0.5 * fps)))
        one_sec = max(2, int(round(1.0 * fps)))

        d_clip_is: List[float] = []
        d_dinos: List[float] = []

        for ki, tk in enumerate(sw_dec):
            if ki + 1 >= len(prompts):
                break
            pre_lo = max(0, tk - one_sec)
            pre_hi = max(pre_lo + 1, tk - half_sec)
            post_lo = min(n_t - 1, tk + half_sec)
            post_hi = min(n_t, max(post_lo + 1, tk + one_sec))

            pre_idx = np.linspace(pre_lo, pre_hi - 1, num=min(window_frames, max(1, pre_hi - pre_lo)), dtype=int)
            post_idx = np.linspace(post_lo, post_hi - 1, num=min(window_frames, max(1, post_hi - post_lo)), dtype=int)
            pre_win = [frames[int(k)] for k in pre_idx]
            post_win = [frames[int(k)] for k in post_idx]

            # Middle frame of each window for Grounding DINO highest-scoring box + SAM 2.1 pixel mask
            mid_pre = pre_win[len(pre_win) // 2]
            mid_post = post_win[len(post_win) // 2]

            if entity_query:
                q_old = q_new = entity_query
            else:
                q_old, q_new = extract_directional_queries(prompts[ki], prompts[ki + 1])

            top_pre = _detect_boxes_ranked(gdino_mdl, gdino_proc, mid_pre, q_old, device)[:1]
            top_post = _detect_boxes_ranked(gdino_mdl, gdino_proc, mid_post, q_new, device)[:1]

            mask_pre = segment_boxes_with_sam2(sam2_predictor, mid_pre, [b for b, _ in top_pre])
            mask_post = segment_boxes_with_sam2(sam2_predictor, mid_post, [b for b, _ in top_post])
            union_mask = mask_pre | mask_post

            m_pre_win = apply_pixel_mask_out(pre_win, union_mask)
            m_post_win = apply_pixel_mask_out(post_win, union_mask)

            # CLIP ViT-L/14 window-averaged & L2 re-normalized Delta_CLIP_I
            c_pre_full = _window_embed_clip_l14(clip_mdl, clip_proc, pre_win, device)
            c_post_full = _window_embed_clip_l14(clip_mdl, clip_proc, post_win, device)
            c_pre_mask = _window_embed_clip_l14(clip_mdl, clip_proc, m_pre_win, device)
            c_post_mask = _window_embed_clip_l14(clip_mdl, clip_proc, m_post_win, device)
            d_clip_is.append(float((c_pre_mask @ c_post_mask - c_pre_full @ c_post_full).item()))

            # DINO ViT-B/16 (official HotSwap §8.2) window-averaged & L2 re-normalized Delta_DINO
            if dino_b16 is not None:
                d_pre_full = _window_embed_dino_b16(dino_b16, pre_win, device)
                d_post_full = _window_embed_dino_b16(dino_b16, post_win, device)
                d_pre_mask = _window_embed_dino_b16(dino_b16, m_pre_win, device)
                d_post_mask = _window_embed_dino_b16(dino_b16, m_post_win, device)
            else:
                d_pre_full = F.normalize(_embed_dinov2(d2_mdl, d2_proc, pre_win, device).mean(dim=0), dim=0)
                d_post_full = F.normalize(_embed_dinov2(d2_mdl, d2_proc, post_win, device).mean(dim=0), dim=0)
                d_pre_mask = F.normalize(_embed_dinov2(d2_mdl, d2_proc, m_pre_win, device).mean(dim=0), dim=0)
                d_post_mask = F.normalize(_embed_dinov2(d2_mdl, d2_proc, m_post_win, device).mean(dim=0), dim=0)
            d_dinos.append(float((d_pre_mask @ d_post_mask - d_pre_full @ d_post_full).item()))

        # Entity Re-Entry Birth-to-Return DINOv2 Crop Identity across segments
        seg_bounds = [0] + sw_dec + [n_t]
        q_ent = entity_query or "person . child . man . woman . animal ."
        crop_feats: List[torch.Tensor] = []
        detected_segs = 0
        for si in range(len(seg_bounds) - 1):
            mid = (seg_bounds[si] + seg_bounds[si + 1]) // 2
            fr = frames[min(n_t - 1, mid)]
            ranked = _detect_boxes_ranked(gdino_mdl, gdino_proc, fr, q_ent, device, box_thresh=0.30)
            if ranked:
                detected_segs += 1
                x0, y0, x1, y1 = ranked[0][0]
                crop_feats.append(_embed_dinov2(d2_mdl, d2_proc, [fr[y0:y1, x0:x1]], device)[0])

        reentry_id = (
            float(torch.stack([(crop_feats[0] @ f) for f in crop_feats[1:]]).mean().item()) * 100.0
            if len(crop_feats) >= 2
            else 0.0
        )
        det_rate = 100.0 * detected_segs / max(1, len(seg_bounds) - 1)

        rec = {
            "video": vp.name,
            "mask_mode": mask_mode,
            "dino_mode": dino_mode,
            "Delta_CLIP_I": round(float(np.mean(d_clip_is)) if d_clip_is else 0.0, 4),
            "Delta_DINO": round(float(np.mean(d_dinos)) if d_dinos else 0.0, 4),
            "Entity_ReEntry_DINOv2 (%)": round(reentry_id, 4),
            "Entity_Detect_Rate (%)": round(det_rate, 2),
        }
        rows.append(rec)
        tracker.update(
            1,
            item_label=vp.name[:28],
            metric_summary=f"dCLIP-I={rec['Delta_CLIP_I']:+.3f} | dDINO={rec['Delta_DINO']:+.3f} | ReID={reentry_id:.1f}%",
        )

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(
        summary=f"dCLIP-I={summary.get('Delta_CLIP_I', 0):+.4f} | dDINO={summary.get('Delta_DINO', 0):+.4f} | ReID={summary.get('Entity_ReEntry_DINOv2 (%)', 0):.2f}%"
    )
    summary["mask_mode"] = mask_mode
    summary["dino_mode"] = dino_mode
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "edit_locality_and_entity_reentry", rows, summary, logger)

    del gdino_mdl, d2_mdl, clip_mdl, dino_b16, sam2_predictor
    free_gpu_memory()
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Official HotSwap §8.2 Edit Locality (SAM 2.1 + DINO-B/16 + CLIP-L/14) & Entity Re-Entry")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_JSONL)
    ap.add_argument("--switch-latent", type=str, default=None)
    ap.add_argument("--entity-query", type=str, default=None, help="Optional dot-separated Grounding-DINO query")
    ap.add_argument("--allow-bbox-fallback", action="store_true", help="Allow bbox masking if official `sam2` is not installed")
    ap.add_argument("--allow-dinov2-fallback", action="store_true", help="Allow DINOv2 fallback if `timm` (DINO-B/16) is not installed")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    evaluate_folder(
        video_dir=args.video_dir,
        ck_dir=args.ck_dir,
        out_dir=args.out_dir,
        prompts_jsonl=args.prompts_jsonl,
        switch_latent=parse_switch_latent_arg(args.switch_latent),
        entity_query=args.entity_query,
        allow_bbox_fallback=args.allow_bbox_fallback,
        allow_dinov2_fallback=args.allow_dinov2_fallback,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
