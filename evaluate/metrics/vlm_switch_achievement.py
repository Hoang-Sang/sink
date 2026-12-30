"""VLM Switch Achievement Judge — Bit-for-Bit Aligned with Residual Guidance Supp. §C.2–C.3.

Exact official specification (Residual Guidance Supp. §C.2–C.3, Qwen3-VL-8B-Instruct):
  - For each prompt switch k at pixel frame t_k with post-switch segment [t_k, seg_end):
      * Reference frame : last pre-switch frame `frames[max(0, t_k - 1)]`.
      * Sliding window  : 2 chunks (8 uniformly sampled frames over `2 * chunk_frames` decoded frames,
                          where `chunk_frames = 4 * block_size = 12` frames for Wan2.1 3-latent blocks),
                          striding by 1 chunk (`chunk_frames = 12` frames) across the post-switch segment.
      * Decision rule   : Single forward pass extracting exact next-token logits for `Yes` vs `No`:
                          `P(yes) = softmax([logit_yes, logit_no])[0] > 0.5`.
      * Switch achieved : `ok = 1` if ANY sliding window in the post-switch segment yields `P(yes) > 0.5`.
  - Optional Upper-Bound Normalization (Residual Guidance Supp. §C.3):
      * Pass `--upper-bound-dir <path>` containing single-prompt control videos rendered directly from
        each post-switch prompt to compute `VLM_Switch_Achievement_Normalized (%) = 100 * (both / ub_ok)`.

Loads strictly offline weights from:
  <ck_dir>/14_vlm_judge_qwen3_vl_8b/
Requires ~18-22 GB GPU VRAM in BF16.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _resolve_yes_no_token_ids(tokenizer) -> Tuple[List[int], List[int]]:
    """Resolve single-token IDs for Yes/No variants from Qwen3-VL tokenizer for exact logit softmax."""
    yes_ids: List[int] = []
    no_ids: List[int] = []
    for tok_str in ("Yes", "yes", "YES"):
        ids = tokenizer.encode(tok_str, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in yes_ids:
            yes_ids.append(ids[0])
    for tok_str in ("No", "no", "NO"):
        ids = tokenizer.encode(tok_str, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in no_ids:
            no_ids.append(ids[0])
    if not yes_ids or not no_ids:
        raise RuntimeError(f"Could not resolve single-token Yes/No IDs (yes={yes_ids}, no={no_ids}).")
    return yes_ids, no_ids


def _score_window_p_yes(
    model,
    processor,
    yes_ids: List[int],
    no_ids: List[int],
    pre_frame: Optional[np.ndarray],
    window_frames: List[np.ndarray],
    old_prompt: Optional[str],
    new_prompt: str,
    device: torch.device,
) -> float:
    """Compute exact P(yes) = softmax([logit_yes, logit_no])[0] from Qwen3-VL next-token logits."""
    imgs: List[Image.Image] = []
    if pre_frame is not None:
        imgs.append(Image.fromarray(pre_frame))
    imgs.extend(Image.fromarray(f) for f in window_frames)

    content: List[Dict[str, Any]] = [{"type": "image", "image": im} for im in imgs]
    if pre_frame is not None and old_prompt is not None:
        prompt_text = (
            f"Image 1 is the last frame before a prompt switch (previous prompt: '{old_prompt}'). "
            f"Images 2-{len(imgs)} are a 2-chunk video clip generated after switching to the new prompt: '{new_prompt}'. "
            "Has the video achieved the requested change or content described in the new prompt? "
            "Answer with a single word: Yes or No."
        )
    else:
        prompt_text = (
            f"Images 1-{len(imgs)} are frames from a generated video for the prompt: '{new_prompt}'. "
            "Does the video depict the content or action described in the prompt? "
            "Answer with a single word: Yes or No."
        )
    content.append({"type": "text", "text": prompt_text})

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=imgs, padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :].float()

    # Exact binary softmax over Yes vs No next-token logits
    logit_yes = torch.logsumexp(logits[yes_ids], dim=0)
    logit_no = torch.logsumexp(logits[no_ids], dim=0)
    probs = torch.softmax(torch.stack([logit_yes, logit_no]), dim=0)
    return float(probs[0].item())


def _sliding_windows_over_segment(
    frames: List[np.ndarray],
    seg_start: int,
    seg_end: int,
    chunk_frames: int = 12,
    window_chunks: int = 2,
    frames_per_window: int = 8,
) -> List[List[np.ndarray]]:
    """Residual Guidance Supp. §C.2 sliding window: 2 chunks (8 frames), stride 1 chunk across post-switch segment."""
    n_t = len(frames)
    seg_start = max(0, min(n_t - 1, seg_start))
    seg_end = max(seg_start + 1, min(n_t, seg_end))
    win_len = max(2, window_chunks * chunk_frames)
    stride = max(1, chunk_frames)

    windows: List[List[np.ndarray]] = []
    pos = seg_start
    while pos < seg_end:
        w_end = min(seg_end, pos + win_len)
        idx = np.linspace(pos, w_end - 1, num=min(frames_per_window, max(1, w_end - pos)), dtype=int)
        windows.append([frames[int(k)] for k in idx])
        if w_end >= seg_end:
            break
        pos += stride
    return windows


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    prompts_jsonl: Optional[Path] = DEFAULT_PROMPTS_JSONL,
    upper_bound_dir: Optional[Path] = None,
    switch_latent: Sequence[int] = DEFAULT_SWITCH_LATENT,
    block_size: int = 3,
    window_chunks: int = 2,
    frames_per_window: int = 8,
    p_yes_threshold: float = 0.5,
    device_str: str = "auto",
    logger=None,
) -> Dict[str, Any]:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_vlm_switch_achievement"
    logger = logger or setup_control_logger("vlm_switch_achievement", out_path / "eval_control.log")

    vlm_dir = require_ck_path(ck_dir, "14_vlm_judge_qwen3_vl_8b")
    videos = discover_videos(video_dir)
    stories = load_story_prompts(prompts_jsonl)
    ub_videos = {p.name: p for p in discover_videos(upper_bound_dir)} if upper_bound_dir else {}

    logger.info(
        "Loading Qwen3-VL-8B-Instruct offline from %s (Residual Guidance §C.2: sliding %d-chunk/%d-frame windows, P(yes)>%.2f)",
        vlm_dir,
        window_chunks,
        frames_per_window,
        p_yes_threshold,
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(str(vlm_dir), local_files_only=True)
    yes_ids, no_ids = _resolve_yes_no_token_ids(processor.tokenizer)
    logger.info("Resolved exact logit token IDs | yes=%s | no=%s", yes_ids, no_ids)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(vlm_dir),
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
        local_files_only=True,
    ).eval()

    chunk_frames = 4 * block_size  # 12 decoded frames per 3-latent Wan2.1 chunk
    tracker = ProgressTracker(len(videos), "VLM_SwitchAchievement", logger, device=device)
    rows: List[Dict[str, Any]] = []

    for vp in videos:
        frames, _ = decode_video_rgb(vp, stride=1)
        n_t = len(frames)
        prompts = match_prompts_for_video(vp, stories)
        sw_dec, seg_bounds = resolve_switch_pixels(n_t, len(prompts), switch_latent, block_size=block_size)

        # Optional single-prompt upper-bound video (same filename in upper_bound_dir)
        ub_frames = decode_video_rgb(ub_videos[vp.name], stride=1)[0] if vp.name in ub_videos else None

        oks: List[int] = []
        ub_oks: List[int] = []
        max_probs: List[float] = []
        rec: Dict[str, Any] = {"video": vp.name, "num_switches": len(sw_dec)}

        for ki, tk in enumerate(sw_dec):
            if ki + 1 >= len(prompts):
                break
            # Exact Residual Guidance §C.2: last pre-switch frame vs sliding 2-chunk (8-frame) windows
            pre_f = frames[max(0, tk - 1)]
            seg_end = seg_bounds[ki + 2]
            windows = _sliding_windows_over_segment(
                frames,
                seg_start=tk,
                seg_end=seg_end,
                chunk_frames=chunk_frames,
                window_chunks=window_chunks,
                frames_per_window=frames_per_window,
            )

            best_p = 0.0
            achieved = 0
            for win in windows:
                p_yes = _score_window_p_yes(
                    model, processor, yes_ids, no_ids, pre_f, win, prompts[ki], prompts[ki + 1], device
                )
                if p_yes > best_p:
                    best_p = p_yes
                if p_yes > p_yes_threshold:
                    achieved = 1
                    break

            oks.append(achieved)
            max_probs.append(best_p)
            rec[f"sw{ki}_ok"] = achieved
            rec[f"sw{ki}_p_yes"] = round(best_p, 4)

            if ub_frames is not None:
                ub_wins = _sliding_windows_over_segment(
                    ub_frames, 0, len(ub_frames), chunk_frames=chunk_frames, window_chunks=window_chunks, frames_per_window=frames_per_window
                )
                ub_hit = 0
                for uw in ub_wins:
                    if _score_window_p_yes(model, processor, yes_ids, no_ids, None, uw, None, prompts[ki + 1], device) > p_yes_threshold:
                        ub_hit = 1
                        break
                ub_oks.append(ub_hit)
                rec[f"sw{ki}_ub_ok"] = ub_hit

        ach_pct = (100.0 * sum(oks) / len(oks)) if oks else 0.0
        rec["VLM_Switch_Achievement (%)"] = round(ach_pct, 2)
        rec["VLM_Mean_Max_P_Yes"] = round(float(np.mean(max_probs)) if max_probs else 0.0, 4)
        if ub_oks and sum(ub_oks) > 0:
            both = sum(1 for a, b in zip(oks, ub_oks) if a == 1 and b == 1)
            rec["VLM_Switch_Achievement_Normalized (%)"] = round(100.0 * both / sum(ub_oks), 2)

        rows.append(rec)
        tracker.update(
            1,
            item_label=vp.name[:30],
            metric_summary=f"VLM_Achv={ach_pct:.1f}% ({sum(oks)}/{len(oks)}) | meanP={rec['VLM_Mean_Max_P_Yes']:.2f}",
        )

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(summary=f"mean_VLM_Achievement={summary.get('VLM_Switch_Achievement (%)', 0):.2f}%")
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "vlm_switch_achievement", rows, summary, logger)

    del model, processor
    free_gpu_memory()
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Official Residual Guidance §C.2 Qwen3-VL-8B Switch Achievement Judge")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_JSONL)
    ap.add_argument("--switch-latent", type=str, default=None)
    ap.add_argument("--upper-bound-dir", type=Path, default=None, help="Optional single-prompt upper-bound video folder (RG §C.3)")
    ap.add_argument("--block-size", type=int, default=3)
    ap.add_argument("--p-yes-threshold", type=float, default=0.5)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    evaluate_folder(
        video_dir=args.video_dir,
        ck_dir=args.ck_dir,
        out_dir=args.out_dir,
        prompts_jsonl=args.prompts_jsonl,
        switch_latent=parse_switch_latent_arg(args.switch_latent),
        upper_bound_dir=args.upper_bound_dir,
        block_size=args.block_size,
        p_yes_threshold=args.p_yes_threshold,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
