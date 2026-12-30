"""Master Experiment Evaluator CLI: run any evaluation suite on one or multiple model video folders + export colored Excel & Markdown tables.

Examples:
  # 1. Fast zero-extra-pip offline suite (DINOv2 + Flickering + Boundary_SSIM + HSV + Strided_Motion + CLIP_L14 + GroundingDINO Locality/ReEntry)
  python evaluate_all.py --video-dir /path/to/videos --suite fast_offline

  # 2. Full Official VBench 7-Dim Suite (requires vbench/pyiqa/clip installed, loads weights offline from --ck-dir)
  python evaluate_all.py --video-dir /path/to/videos --suite vbench

  # 3. Full Interactive 60s Suite matching Interactive-100 benchmark
  python evaluate_all.py --video-dir /path/to/videos --suite interactive

  # 4. Multi-model side-by-side comparison -> auto-exports colored Excel table!
  python evaluate_all.py --models SF_Control=/path/to/ctrl SF_Ours=/path/to/ours --suite fast_offline --out-dir /path/to/eval_compare
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DEFAULT_CK_DIR,
    DEFAULT_PROMPTS_JSONL,
    DEFAULT_SWITCH_LATENT,
    ProgressTracker,
    aggregate_numeric_rows,
    discover_videos,
    parse_switch_latent_arg,
    resolve_device,
    save_results_bundle,
    setup_control_logger,
)
import interactive_60s_bench
import hotswap_locality_and_reentry
import vbench_eval
from metrics import (
    subject_consistency,
    temporal_flickering_ssim_hsv,
    clip_align_and_switch_dir,
    edit_locality_and_entity_reentry,
    vlm_switch_achievement,
)


def _run_fast_offline(
    video_dir: Path,
    ck_dir: Path,
    out_dir: Path,
    prompts_jsonl: Optional[Path],
    switch_latent,
    device_str: str,
    logger,
) -> Dict[str, Any]:
    """Runs 100% locally with standard torch+transformers+av+cv2+skimage (zero external vbench/pyiqa/clip install needed)."""
    videos = discover_videos(video_dir)
    merged: Dict[str, Dict[str, Any]] = {vp.name: {"video": vp.name} for vp in videos}
    stages = [
        ("Pixel_SSIM_HSV", lambda: temporal_flickering_ssim_hsv.evaluate_folder(video_dir, ck_dir, out_dir / "pixel_ssim_hsv", switch_latent=switch_latent, logger=logger)),
        ("SubjectConsistency", lambda: subject_consistency.evaluate_folder(video_dir, ck_dir, out_dir / "subject_consistency", device_str=device_str, logger=logger)),
        ("CLIP_ViTL14", lambda: clip_align_and_switch_dir.evaluate_folder(video_dir, ck_dir, out_dir / "clip_align_and_switch_dir", prompts_jsonl=prompts_jsonl, switch_latent=switch_latent, device_str=device_str, logger=logger)),
        ("GDINO_Locality", lambda: edit_locality_and_entity_reentry.evaluate_folder(video_dir, ck_dir, out_dir / "edit_locality", prompts_jsonl=prompts_jsonl, switch_latent=switch_latent, allow_bbox_fallback=True, allow_dinov2_fallback=True, device_str=device_str, logger=logger)),
    ]
    tracker = ProgressTracker(len(stages), "FastOffline_Bench", logger, device=resolve_device(device_str))
    for st_name, fn in stages:
        res = fn()
        for r in res["rows"]:
            vn = r["video"]
            if vn in merged:
                for k, v in r.items():
                    if k != "video":
                        merged[vn][k] = v
        tracker.update(1, item_label=st_name)
    rows = [merged[vp.name] for vp in videos]
    summary = aggregate_numeric_rows(rows)
    summary["num_videos"] = len(rows)
    summary["elapsed_sec"] = round(tracker.finish(summary=f"FastOffline complete on {len(rows)} videos"), 2)
    save_results_bundle(out_dir, "fast_offline_suite", rows, summary, logger)
    return {"rows": rows, "summary": summary, "out_dir": str(out_dir)}


def _export_colored_excel(results_by_model: Dict[str, Dict[str, Any]], xlsx_path: Path, logger) -> None:
    """Export publication-style colored comparison Excel matching experiment_tables_formatted.xlsx."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Eval_Summary"

    all_metrics: List[str] = []
    for res in results_by_model.values():
        for k, v in res["summary"].items():
            if isinstance(v, (int, float)) and k not in all_metrics:
                all_metrics.append(k)

    headers = ["Model / Folder"] + all_metrics
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    hdr_fill = PatternFill("solid", fgColor="1E3A5F")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    ours_fill = PatternFill("solid", fgColor="FFD966")
    ours_font = Font(name="Calibri", size=10, bold=True, color="38761D")
    base_fill = PatternFill("solid", fgColor="FFF2CC")
    alt_fill = PatternFill("solid", fgColor="D9EAD3")

    for c_idx, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c_idx, value=h)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws.row_dimensions[1].height = 28

    for r_idx, (mname, res) in enumerate(results_by_model.items(), 2):
        is_ours = any(tok in mname.lower() for tok in ("ours", "sink", "looped"))
        fill = ours_fill if is_ours else (base_fill if r_idx % 2 == 0 else alt_fill)
        font = ours_font if is_ours else Font(name="Calibri", size=10, color="111827")
        c0 = ws.cell(row=r_idx, column=1, value=mname)
        c0.fill = fill
        c0.font = Font(name="Calibri", size=10, bold=is_ours, color="38761D" if is_ours else "111827")
        c0.alignment = Alignment(horizontal="left", vertical="center")
        c0.border = border
        for c_idx, mk in enumerate(all_metrics, 2):
            val = res["summary"].get(mk, "")
            cell = ws.cell(row=r_idx, column=c_idx, value=round(val, 2) if isinstance(val, float) else val)
            cell.fill = fill
            cell.font = font
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = border
        ws.row_dimensions[r_idx].height = 21

    for c_idx, h in enumerate(headers, 1):
        ws.column_dimensions[get_column_letter(c_idx)].width = max(14, min(28, len(str(h)) + 4))

    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(xlsx_path))
    logger.info("SAVED formatted Excel report -> %s", xlsx_path)


def _export_markdown_summary(results_by_model: Dict[str, Dict[str, Any]], md_path: Path, logger) -> None:
    metrics: List[str] = []
    for res in results_by_model.values():
        for k, v in res["summary"].items():
            if isinstance(v, (int, float)) and k not in metrics:
                metrics.append(k)
    mnames = list(results_by_model.keys())
    lines = [
        "# Evaluation Results Summary",
        "",
        "| Metric | " + " | ".join(mnames) + " |",
        "| :--- | " + " | ".join([":---:"] * len(mnames)) + " |",
    ]
    for mk in metrics:
        vals = []
        for mn in mnames:
            v = results_by_model[mn]["summary"].get(mk, "")
            vals.append(f"{v:.2f}" if isinstance(v, float) else str(v))
        lines.append(f"| `{mk}` | " + " | ".join(vals) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("SAVED Markdown summary -> %s", md_path)


def _parse_models(video_dir: Optional[Path], models_arg: Optional[List[str]]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    if models_arg:
        for item in models_arg:
            if "=" in item:
                name, p = item.split("=", 1)
                out.append((name.strip(), Path(p.strip())))
            else:
                p = Path(item.strip())
                out.append((p.name, p))
    elif video_dir is not None:
        out.append((video_dir.name, video_dir))
    else:
        raise ValueError("Provide either --video-dir <path> or --models Name1=Path1 Name2=Path2")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Master Offline Video Evaluation CLI (calls experiment/ck/)")
    ap.add_argument("--video-dir", type=Path, default=None, help="Single folder of MP4 videos to evaluate")
    ap.add_argument("--models", nargs="+", default=None, help="Multiple models: NameA=PathA NameB=PathB")
    ap.add_argument(
        "--suite",
        choices=["fast_offline", "vbench", "interactive", "locality", "vlm", "full"],
        default="interactive",
        help="Evaluation suite matching experiment_tables_formatted.xlsx",
    )
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR, help="Offline weights directory (experiment/ck)")
    ap.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_JSONL)
    ap.add_argument("--switch-latent", type=str, default=None, help="Comma-separated latent switch frames (e.g. '9' for D2 5s, '40,80,120,160,200' for D1 60s, '120,240,360,480,600' for D4 180s)")
    ap.add_argument("--with-overall-consistency", action="store_true", help="Also run official VBench overall_consistency (ViCLIP) in vbench suite")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for logs, CSV, JSON, MD, XLSX")
    ap.add_argument("--vbench-engine", choices=["official_vbench", "official_vbench_long", "modular"], default="official_vbench")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    switch_latent = parse_switch_latent_arg(args.switch_latent)

    targets = _parse_models(args.video_dir, args.models)
    out_root = args.out_dir or (targets[0][1] / f"_eval_master_{args.suite}")
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_control_logger("evaluate_all", out_root / "eval_control.log")

    t_all = time.perf_counter()
    logger.info("MASTER START | suite=%s | models=%d | ck_dir=%s | out_dir=%s", args.suite, len(targets), args.ck_dir, out_root)
    master_tracker = ProgressTracker(len(targets), f"Master_{args.suite}", logger, device=resolve_device(args.device))
    results_by_model: Dict[str, Dict[str, Any]] = {}

    for mname, vdir in targets:
        mdir = out_root / mname
        logger.info("=== Evaluating Model '%s' from %s ===", mname, vdir)
        if args.suite == "fast_offline":
            res = _run_fast_offline(vdir, args.ck_dir, mdir, args.prompts_jsonl, switch_latent, args.device, logger)
        elif args.suite == "vbench":
            res = vbench_eval.run_suite(
                vdir, args.ck_dir, mdir, engine=args.vbench_engine,
                with_overall_consistency=args.with_overall_consistency, prompts_jsonl=args.prompts_jsonl,
                device_str=args.device, logger=logger,
            )
        elif args.suite == "interactive":
            res = interactive_60s_bench.run_suite(
                vdir, args.ck_dir, mdir, prompts_jsonl=args.prompts_jsonl, switch_latent=switch_latent,
                vbench_engine=args.vbench_engine, device_str=args.device, logger=logger,
            )
        elif args.suite == "locality":
            res = hotswap_locality_and_reentry.run_suite(
                vdir, args.ck_dir, mdir, prompts_jsonl=args.prompts_jsonl, switch_latent=switch_latent,
                with_musiq=True, with_dreamsim=True, device_str=args.device, logger=logger,
            )
        elif args.suite == "vlm":
            res = vlm_switch_achievement.evaluate_folder(
                vdir, args.ck_dir, mdir, prompts_jsonl=args.prompts_jsonl, switch_latent=switch_latent,
                device_str=args.device, logger=logger,
            )
        elif args.suite == "full":
            r_int = interactive_60s_bench.run_suite(
                vdir,
                args.ck_dir,
                mdir / "interactive",
                prompts_jsonl=args.prompts_jsonl,
                switch_latent=switch_latent,
                vbench_engine=args.vbench_engine,
                with_lpips=True,
                with_viclip=True,
                with_vlm=True,
                device_str=args.device,
                logger=logger,
            )
            r_loc = hotswap_locality_and_reentry.run_suite(
                vdir,
                args.ck_dir,
                mdir / "locality",
                prompts_jsonl=args.prompts_jsonl,
                switch_latent=switch_latent,
                with_musiq=False,
                with_dreamsim=True,
                device_str=args.device,
                logger=logger,
            )
            comb_summary = dict(r_int["summary"])
            comb_summary.update(r_loc["summary"])
            res = {"rows": r_int["rows"], "summary": comb_summary, "out_dir": str(mdir)}
        else:
            raise ValueError(args.suite)

        results_by_model[mname] = res
        master_tracker.update(1, item_label=mname)

    _export_colored_excel(results_by_model, out_root / f"comparison_{args.suite}.xlsx", logger)
    _export_markdown_summary(results_by_model, out_root / f"comparison_{args.suite}.md", logger)
    (out_root / f"comparison_{args.suite}.json").write_text(
        json.dumps({k: v["summary"] for k, v in results_by_model.items()}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    master_tracker.finish(summary=f"All {len(targets)} model folder(s) evaluated in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
