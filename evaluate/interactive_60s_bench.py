"""Big Suite 2: Full Interactive Multi-Prompt 60s Benchmark Suite (Exp2_Interactive_100x60s & Exp3_Prompt4_Pilot).

Orchestrates staged, low-VRAM evaluation on a folder of interactive streaming videos:
  1. VBench 7-Dim Core (Official_Q7, LongLive_Q5, AF_Q6, NonDyn_6Mean + 7 individual dims)
  2. Pixel Continuity & Drift (Boundary_SSIM, Hue_Shift_L1, Strided_Motion_L1)
  3. CLIP ViT-L/14 Prompt & Switch Suite (CLIP_Align, Tail_CLIP, Text_Drift, CLIP_Dir_Switch, Delta_CLIP_Switch)
  4. MUSIQ Long-Horizon Quality Drift (IQ_Drop_FirstLast15, IQ_Drift_Abs)
  5. Optional CLIP ViT-B/32 Compat (m02), Boundary LPIPS (m12), Anchor-Forcing ViCLIP (m09), Qwen3-VL-8B Switch Judge (m13)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DEFAULT_CK_DIR,
    DEFAULT_PROMPTS_JSONL,
    DEFAULT_SWITCH_LATENT,
    ProgressTracker,
    aggregate_numeric_rows,
    compute_vbench_aggregates,
    discover_videos,
    parse_switch_latent_arg,
    resolve_device,
    save_results_bundle,
    setup_control_logger,
)
import vbench_eval
from metrics import (
    background_consistency,
    imaging_quality_and_iq_drift,
    temporal_flickering_ssim_hsv,
    clip_align_and_switch_dir,
    viclip_score,
    boundary_lpips,
    vlm_switch_achievement,
)


def run_suite(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    prompts_jsonl: Optional[Path] = DEFAULT_PROMPTS_JSONL,
    switch_latent: Sequence[int] = DEFAULT_SWITCH_LATENT,
    vbench_engine: str = "official_vbench",
    skip_vbench: bool = False,
    with_clip_b32: bool = True,
    with_musiq_drift: bool = True,
    with_lpips: bool = False,
    with_viclip: bool = False,
    with_vlm: bool = False,
    device_str: str = "auto",
    logger=None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_suite_interactive_60s"
    logger = logger or setup_control_logger("interactive_60s_bench", out_path / "eval_control.log")

    videos = discover_videos(video_dir)
    merged: Dict[str, Dict[str, Any]] = {vp.name: {"video": vp.name} for vp in videos}

    plan = []
    if not skip_vbench:
        plan.append(("Stage1_VBench7", lambda: vbench_eval.run_suite(video_dir, ck_dir, out_path / "stage1_vbench", engine=vbench_engine, device_str=device_str, logger=logger)))
    plan.append(("Stage2_Pixel_SSIM_HSV", lambda: temporal_flickering_ssim_hsv.evaluate_folder(video_dir, ck_dir, out_path / "stage2_pixel", switch_latent=switch_latent, logger=logger)))
    plan.append(("Stage3_CLIP_ViTL14", lambda: clip_align_and_switch_dir.evaluate_folder(video_dir, ck_dir, out_path / "stage3_clip_l14", prompts_jsonl=prompts_jsonl, switch_latent=switch_latent, device_str=device_str, logger=logger)))
    if with_musiq_drift:
        plan.append(("Stage4_MUSIQ_Drift", lambda: imaging_quality_and_iq_drift.evaluate_folder(video_dir, ck_dir, out_path / "stage4_musiq", device_str=device_str, logger=logger)))
    if with_clip_b32:
        plan.append(("Stage5_CLIP_B32_Compat", lambda: background_consistency.evaluate_folder(video_dir, ck_dir, out_path / "stage5_clip_b32", prompts_jsonl=prompts_jsonl, switch_latent=switch_latent, device_str=device_str, logger=logger)))
    if with_lpips:
        plan.append(("Stage6_Boundary_LPIPS", lambda: boundary_lpips.evaluate_folder(video_dir, ck_dir, out_path / "stage6_lpips", switch_latent=switch_latent, device_str=device_str, logger=logger)))
    if with_viclip:
        plan.append(("Stage7_ViCLIP", lambda: viclip_score.evaluate_folder(video_dir, ck_dir, out_path / "stage7_viclip", prompts_jsonl=prompts_jsonl, switch_latent=switch_latent, device_str=device_str, logger=logger)))
    if with_vlm:
        plan.append(("Stage8_Qwen3VL_8B", lambda: vlm_switch_achievement.evaluate_folder(video_dir, ck_dir, out_path / "stage8_vlm", prompts_jsonl=prompts_jsonl, switch_latent=switch_latent, device_str=device_str, logger=logger)))

    logger.info("Interactive Suite | stages=%d | videos=%d | video_dir=%s", len(plan), len(videos), video_dir)
    tracker = ProgressTracker(len(plan), "Interactive60s_Bench", logger, device=device)

    for st_name, fn in plan:
        res = fn()
        for r in res["rows"]:
            vn = r["video"]
            if vn in merged:
                for k, v in r.items():
                    if k != "video":
                        merged[vn][k] = v
        tracker.update(1, item_label=st_name)

    rows = []
    for vp in videos:
        rec = merged[vp.name]
        rec.update({k: round(v, 4) for k, v in compute_vbench_aggregates(rec).items()})
        if "Official_Q7 (%)" in rec and "VLM_Switch_Achievement (%)" in rec:
            rec["RG_Overall (%)"] = round((4.0 * rec["Official_Q7 (%)"] + rec["VLM_Switch_Achievement (%)"]) / 5.0, 4)
        rows.append(rec)

    summary = aggregate_numeric_rows(rows)
    summary.update({k: round(v, 4) for k, v in compute_vbench_aggregates(summary).items()})
    if "Official_Q7 (%)" in summary and "VLM_Switch_Achievement (%)" in summary:
        summary["RG_Overall (%)"] = round((4.0 * summary["Official_Q7 (%)"] + summary["VLM_Switch_Achievement (%)"]) / 5.0, 4)
    summary["num_videos"] = len(rows)
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    tracker.finish(
        summary=f"Q5={summary.get('LongLive_Q5 (%)', 0):.2f}% | CLIP_L14={summary.get('CLIP_Align_ViTL14 (%)', 0):.2f}% | CLIP_Dir={summary.get('CLIP_Dir_Switch (%)', 0):+.2f}%"
    )
    save_results_bundle(out_path, "interactive_60s_suite", rows, summary, logger)
    return {"rows": rows, "summary": summary, "out_dir": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Big Suite 2: Full Interactive Multi-Prompt 60s Benchmark Suite")
    ap.add_argument("--video-dir", type=Path, required=True, help="Path to folder containing MP4 videos")
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_JSONL)
    ap.add_argument("--switch-latent", type=str, default=None, help="Comma-separated latent switch frames (e.g. '9' for D2 5s, '40,80,120,160,200' for D1 60s, '120,240,360,480,600' for D4 180s)")
    ap.add_argument("--vbench-engine", choices=["official_vbench", "official_vbench_long", "modular"], default="official_vbench")
    ap.add_argument("--skip-vbench", action="store_true", help="Skip VBench 7-dim (useful for fast CLIP/SSIM/HSV pilot)")
    ap.add_argument("--no-clip-b32", action="store_true")
    ap.add_argument("--no-musiq", action="store_true")
    ap.add_argument("--with-lpips", action="store_true")
    ap.add_argument("--with-viclip", action="store_true")
    ap.add_argument("--with-vlm", action="store_true", help="Also run Qwen3-VL-8B Switch Achievement judge (~20 GB VRAM)")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    run_suite(
        video_dir=args.video_dir,
        ck_dir=args.ck_dir,
        out_dir=args.out_dir,
        prompts_jsonl=args.prompts_jsonl,
        switch_latent=parse_switch_latent_arg(args.switch_latent),
        vbench_engine=args.vbench_engine,
        skip_vbench=args.skip_vbench,
        with_clip_b32=not args.no_clip_b32,
        with_musiq_drift=not args.no_musiq,
        with_lpips=args.with_lpips,
        with_viclip=args.with_viclip,
        with_vlm=args.with_vlm,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
