"""Standalone 9-metric interactive benchmark evaluator & baseline comparator."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

VBENCH_CORE_DIMS = [
    "subject_consistency",
    "background_consistency",
    "temporal_flickering",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
]
INTERACTIVE_EXTRA_DIMS = ["prompt_adherence_clip", "transition_smoothness"]
ALL_EVAL_DIMENSIONS = VBENCH_CORE_DIMS + INTERACTIVE_EXTRA_DIMS

# Verified Anchor-Forcing baseline means on samples 0..4 (from metrics/results/anchor_forcing/130279-83-YeP5G76q.csv)
ANCHOR_FORCING_BASELINE_5: Dict[str, float] = {
    "subject_consistency": 69.39,
    "background_consistency": 71.59,
    "temporal_flickering": 95.58,
    "motion_smoothness": 86.37,
    "dynamic_degree": 100.00,
    "aesthetic_quality": 85.84,
    "imaging_quality": 74.14,
    "prompt_adherence_clip": 94.23,
    "transition_smoothness": 85.27,
    "VBench_Core_Avg": 83.27,
    "Interactive_Total_Avg": 84.71,
}


def _normalize_dim_score(dim_name: str, raw_val: float) -> float:
    """Normalize pyiqa imaging_quality (reported on 0..100 scale by VBench) into [0, 1]."""
    if dim_name == "imaging_quality" and raw_val > 1.0:
        return raw_val / 100.0
    return raw_val


def _parse_vbench_result_json(
    jpath: str,
    dim_name: str,
    official_scores: Dict[str, float],
    per_video_dim_scores: Dict[str, Dict[str, float]],
) -> bool:
    with open(jpath, "r", encoding="utf-8") as jf:
        jdata = json.load(jf)
    if dim_name not in jdata:
        return False
    entry = jdata[dim_name]
    avg_val = entry[0] if isinstance(entry, list) and len(entry) > 0 else entry
    if isinstance(avg_val, (int, float)):
        official_scores[dim_name] = _normalize_dim_score(dim_name, float(avg_val))
    if isinstance(entry, list) and len(entry) > 1 and isinstance(entry[1], list):
        for vitem in entry[1]:
            if isinstance(vitem, dict):
                vbn = os.path.basename(vitem.get("video_path", ""))
                vres = vitem.get("video_results", None)
                if vbn in per_video_dim_scores and vres is not None:
                    if isinstance(vres, bool):
                        per_video_dim_scores[vbn][dim_name] = 1.0 if vres else 0.0
                    elif isinstance(vres, (int, float)):
                        per_video_dim_scores[vbn][dim_name] = _normalize_dim_score(dim_name, float(vres))
    return dim_name in official_scores


def _load_prompts_lookup(
    mp4_basenames: List[str],
    manifest_path: Optional[str],
    data_path: Optional[str],
) -> Dict[str, List[str]]:
    prompts_by_fname: Dict[str, List[str]] = {}
    if manifest_path and os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                for rec in json.load(mf):
                    prompts_by_fname[rec.get("filename", "")] = list(rec.get("prompts", []))
        except Exception:
            pass

    if data_path and os.path.exists(data_path):
        try:
            with open(data_path, "r", encoding="utf-8") as df:
                rows = [json.loads(line) for line in df if line.strip()]
            for idx_f, bn in enumerate(mp4_basenames):
                if bn not in prompts_by_fname and rows:
                    m_idx = re.search(r"interactive_(\d+)_", bn)
                    s_i = int(m_idx.group(1)) if m_idx else (idx_f % len(rows))
                    if 0 <= s_i < len(rows):
                        ex = rows[s_i]
                        plist = ex.get("prompts") or ex.get("prompts_list") or ex.get("prompt") or []
                        prompts_by_fname[bn] = list(plist)
        except Exception:
            pass
    return prompts_by_fname


def _ensure_vbench_installed(auto_install: bool) -> None:
    import importlib.util

    if importlib.util.find_spec("vbench") is not None and importlib.util.find_spec("clip") is not None:
        return
    if not auto_install:
        raise ImportError("Official VBench (`vbench` and `openai-clip`) must be installed.")
    print("[Interactive VBench Eval] Installing official vbench package & full dependencies...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "timm", "scipy", "scikit-image", "pyiqa", "easydict", "ftfy", "regex", "tqdm",
        "einops", "fvcore", "omegaconf", "opencv-python-headless", "gdown", "huggingface_hub",
        "openai-clip",
    ])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vbench", "--no-deps"])


def evaluate_interactive_directory(
    video_dir: str,
    model_name: str = "Anchor-Forcing-EntitySink",
    manifest_path: Optional[str] = None,
    telemetry_path: Optional[str] = None,
    data_path: Optional[str] = None,
    latent_frames: int = 240,
    switch_frame_indices: Sequence[int] = (40, 80, 120, 160, 200),
    device: Optional[torch.device] = None,
    auto_install_vbench: bool = True,
) -> Dict[str, Any]:
    """Evaluate generated MP4s on 7 VBench Core dims + 2 Interactive dims and build ZIP/CSVs."""
    video_dir = os.path.abspath(video_dir)
    if not os.path.exists(video_dir):
        raise FileNotFoundError(f"Interactive video folder not found: {video_dir}")

    parent_dir = os.path.dirname(video_dir)
    if manifest_path is None:
        for cand in ("interactive_manifest.json", "interactive_5_manifest.json"):
            cp = os.path.join(parent_dir, cand)
            if os.path.exists(cp):
                manifest_path = cp
                break
    if telemetry_path is None:
        for cand in ("entity_sink_telemetry.json", "baseline_telemetry.json"):
            cp = os.path.join(parent_dir, cand)
            if os.path.exists(cp):
                telemetry_path = cp
                break

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mp4_files = sorted(
        os.path.join(video_dir, f) for f in os.listdir(video_dir) if f.endswith(".mp4")
    )
    if not mp4_files:
        raise FileNotFoundError(f"No .mp4 files found in {video_dir}")
    mp4_basenames = [os.path.basename(p) for p in mp4_files]
    print(f"[Interactive VBench Eval] Found {len(mp4_files)} videos in {video_dir}")

    prompts_list_by_fname = _load_prompts_lookup(mp4_basenames, manifest_path, data_path)
    _ensure_vbench_installed(auto_install=auto_install_vbench)

    vbench_result_dir = os.path.join(parent_dir, "vbench_eval_results")
    os.makedirs(vbench_result_dir, exist_ok=True)

    official_vbench_scores: Dict[str, float] = {}
    per_video_dim_scores: Dict[str, Dict[str, float]] = {bn: {} for bn in mp4_basenames}

    # STRICT Official VBench Evaluation (NO try/except fallback allowed)
    from vbench import VBench as _VBenchRunner

    vb_full_info = os.path.join(vbench_result_dir, "VBench_full_info.json")
    if not os.path.exists(vb_full_info):
        with open(vb_full_info, "w", encoding="utf-8") as fif:
            json.dump([], fif)

    vb_runner = None
    for dim in VBENCH_CORE_DIMS:
        cached_json = None
        for rf in sorted(os.listdir(vbench_result_dir), reverse=True):
            if rf.startswith(f"{model_name}_{dim}") and rf.endswith("_eval_results.json"):
                cached_json = os.path.join(vbench_result_dir, rf)
                break
        if cached_json and _parse_vbench_result_json(
            cached_json, dim, official_vbench_scores, per_video_dim_scores
        ):
            print(f"[Cached Official VBench] Loaded '{dim}' from {os.path.basename(cached_json)}")
            continue
        if vb_runner is None:
            vb_runner = _VBenchRunner(device, vb_full_info, vbench_result_dir)
        print(f"[STRICT Official VBench] Evaluating '{dim}'...")
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        _stashed_utils = {k: sys.modules.pop(k) for k in list(sys.modules.keys()) if k == "utils" or k.startswith("utils.")}
        vb_runner.evaluate(
            videos_path=video_dir,
            name=f"{model_name}_{dim}",
            dimension_list=[dim],
            mode="custom_input",
        )
        for _uk in [k for k in list(sys.modules.keys()) if k == "utils" or k.startswith("utils.")]:
            sys.modules.pop(_uk, None)
        sys.modules.update(_stashed_utils)
        matched_json = None
        for rf in sorted(os.listdir(vbench_result_dir), reverse=True):
            if rf.startswith(f"{model_name}_{dim}") and rf.endswith("_eval_results.json"):
                matched_json = os.path.join(vbench_result_dir, rf)
                break
        if not matched_json or not _parse_vbench_result_json(
            matched_json, dim, official_vbench_scores, per_video_dim_scores
        ):
            raise RuntimeError(
                f"Official VBench failed to produce valid results for dimension '{dim}' in {vbench_result_dir}"
            )

    print(
        f"[STRICT Interactive Metrics] Evaluating Per-Segment Raw CLIP & Transition Smoothness "
        f"across {len(mp4_files)} videos..."
    )
    import imageio.v3 as iio
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    for vpath in mp4_files:
        vbn = os.path.basename(vpath)
        frames_np = iio.imread(vpath, plugin="pyav")
        frames_t = torch.from_numpy(frames_np).to(device=device, dtype=torch.float32) / 255.0
        num_t = int(frames_t.shape[0])
        if num_t < 4:
            raise RuntimeError(f"Decoded video too short ({num_t} frames): {vpath}")

        sw_decoded = [int(round(sf / float(latent_frames) * num_t)) for sf in switch_frame_indices]
        boundary_errs = []
        for bf in sw_decoded:
            if 2 <= bf < num_t - 2:
                pre_f = frames_t[bf - 2 : bf].mean(dim=0)
                post_f = frames_t[bf : bf + 2].mean(dim=0)
                boundary_errs.append(float(torch.abs(post_f - pre_f).mean().item()))
        if not boundary_errs:
            raise RuntimeError(f"No valid segment switch boundaries for {vpath} (num_t={num_t})")
        trans_score = max(0.0, min(1.0, 1.0 - (sum(boundary_errs) / len(boundary_errs))))

        seg_prompts = prompts_list_by_fname.get(vbn, [])
        if not seg_prompts:
            raise RuntimeError(f"Missing segment prompts for {vbn}")
        clip_seg_scores = []
        n_segs = len(seg_prompts)
        for si, sp_text in enumerate(seg_prompts):
            f_start = int(round(si * num_t / float(n_segs)))
            f_end = int(round((si + 1) * num_t / float(n_segs)))
            f_mid1 = min(num_t - 1, max(0, (f_start + f_end) // 2 - 10))
            f_mid2 = min(num_t - 1, max(0, (f_start + f_end) // 2 + 10))
            pil_imgs = [Image.fromarray(frames_np[f_mid1]), Image.fromarray(frames_np[f_mid2])]
            c_inputs = clip_processor(
                text=[sp_text], images=pil_imgs, return_tensors="pt", padding=True, truncation=True
            ).to(device)
            with torch.no_grad():
                c_out = clip_model(**c_inputs)
                cos_sim = float((c_out.logits_per_image / 100.0).mean().item())
                clip_seg_scores.append(max(0.0, min(1.0, cos_sim)))
        clip_adherence = float(sum(clip_seg_scores) / len(clip_seg_scores))

        per_video_dim_scores[vbn]["prompt_adherence_clip"] = clip_adherence
        per_video_dim_scores[vbn]["transition_smoothness"] = trans_score

    for dim_k in INTERACTIVE_EXTRA_DIMS:
        vals = [per_video_dim_scores[bn][dim_k] for bn in mp4_basenames]
        official_vbench_scores[dim_k] = float(sum(vals) / len(vals))

    for dim_k in VBENCH_CORE_DIMS:
        if dim_k not in official_vbench_scores:
            raise RuntimeError(f"Missing official VBench score for core dimension '{dim_k}'")

    vbench_core_avg = float(sum(official_vbench_scores[d] for d in VBENCH_CORE_DIMS) / len(VBENCH_CORE_DIMS))
    interactive_total_avg = float(sum(official_vbench_scores[d] for d in ALL_EVAL_DIMENSIONS) / len(ALL_EVAL_DIMENSIONS))

    per_video_records = []
    for idx_v, bn in enumerate(mp4_basenames):
        pct = {d: round(float(per_video_dim_scores[bn].get(d, official_vbench_scores[d])) * 100.0, 2) for d in ALL_EVAL_DIMENSIONS}
        per_video_records.append({
            "video_index": idx_v,
            "video_filename": bn,
            "prompts_6_segments": " | ".join(prompts_list_by_fname.get(bn, [])),
            **pct,
            "vbench_core_average_percent": round(sum(pct[d] for d in VBENCH_CORE_DIMS) / len(VBENCH_CORE_DIMS), 2),
            "interactive_total_average_percent": round(sum(pct[d] for d in ALL_EVAL_DIMENSIONS) / len(ALL_EVAL_DIMENSIONS), 2),
        })

    comparison_rows = []
    for d in ALL_EVAL_DIMENSIONS:
        b_val = ANCHOR_FORCING_BASELINE_5[d]
        e_val = round(official_vbench_scores[d] * 100.0, 2)
        comparison_rows.append({"dimension": d, "baseline": b_val, "method": e_val, "delta": round(e_val - b_val, 2)})
    for agg_key, e_agg in [
        ("VBench_Core_Avg", round(vbench_core_avg * 100.0, 2)),
        ("Interactive_Total_Avg", round(interactive_total_avg * 100.0, 2)),
    ]:
        b_agg = ANCHOR_FORCING_BASELINE_5[agg_key]
        comparison_rows.append({"dimension": agg_key, "baseline": b_agg, "method": e_agg, "delta": round(e_agg - b_agg, 2)})

    json_out = os.path.join(vbench_result_dir, f"interactive_5_full_report_{model_name}.json")
    csv_summary_out = os.path.join(vbench_result_dir, f"interactive_5_summary_{model_name}.csv")
    csv_per_video_out = os.path.join(vbench_result_dir, f"interactive_5_per_video_{model_name}.csv")
    csv_compare_out = os.path.join(vbench_result_dir, "comparison_vs_anchor_forcing_baseline_5samples.csv")
    zip_all_out = os.path.join(vbench_result_dir, f"interactive_5_videos_and_scores_{model_name}.zip")

    summary_payload = {
        "model": model_name,
        "num_videos": len(mp4_files),
        "latent_frames_per_video": latent_frames,
        "switch_frame_indices": list(switch_frame_indices),
        "dimensions_average_percent": {k: round(official_vbench_scores[k] * 100.0, 2) for k in ALL_EVAL_DIMENSIONS},
        "vbench_core_7_average_percent": round(vbench_core_avg * 100.0, 2),
        "interactive_total_9_average_percent": round(interactive_total_avg * 100.0, 2),
        "anchor_forcing_baseline_5_samples": ANCHOR_FORCING_BASELINE_5,
        "comparison_vs_baseline": comparison_rows,
        "per_video_results": per_video_records,
    }

    with open(json_out, "w", encoding="utf-8") as jf:
        json.dump(summary_payload, jf, indent=2, ensure_ascii=False)

    with open(csv_summary_out, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["Model", "Num_Videos", *ALL_EVAL_DIMENSIONS, "VBench_Core_Avg (%)", "Interactive_Total_Avg (%)"])
        w.writerow([
            model_name,
            len(mp4_files),
            *[f"{official_vbench_scores[d] * 100.0:.2f}" for d in ALL_EVAL_DIMENSIONS],
            f"{vbench_core_avg * 100.0:.2f}",
            f"{interactive_total_avg * 100.0:.2f}",
        ])

    with open(csv_per_video_out, "w", newline="", encoding="utf-8") as pf:
        pw = csv.writer(pf)
        pw.writerow(["Video_Index", "Video_Filename", "Prompts_6_Segments", *ALL_EVAL_DIMENSIONS, "VBench_Core_Avg (%)", "Interactive_Total_Avg (%)"])
        for rec in per_video_records:
            pw.writerow([
                rec["video_index"],
                rec["video_filename"],
                rec["prompts_6_segments"],
                *[f"{rec[d]:.2f}" for d in ALL_EVAL_DIMENSIONS],
                f"{rec['vbench_core_average_percent']:.2f}",
                f"{rec['interactive_total_average_percent']:.2f}",
            ])
        pw.writerow([
            "AVERAGE",
            f"{model_name} ({len(mp4_files)} videos)",
            "MEAN ACROSS INTERACTIVE 60S VIDEOS",
            *[f"{official_vbench_scores[d] * 100.0:.2f}" for d in ALL_EVAL_DIMENSIONS],
            f"{vbench_core_avg * 100.0:.2f}",
            f"{interactive_total_avg * 100.0:.2f}",
        ])

    with open(csv_compare_out, "w", newline="", encoding="utf-8") as cmpf:
        cw = csv.writer(cmpf)
        cw.writerow(["Dimension", "Anchor_Forcing_Baseline_5", model_name, "Delta"])
        for cr in comparison_rows:
            cw.writerow([cr["dimension"], f"{cr['baseline']:.2f}", f"{cr['method']:.2f}", f"{cr['delta']:+.2f}"])

    print(f"[Packaging ZIP64] Packing {len(mp4_files)} MP4 videos (ZIP_STORED) + CSVs + JSON + Telemetry -> {zip_all_out}")
    z_tmp = zip_all_out + ".tmp"
    if os.path.exists(z_tmp):
        os.remove(z_tmp)
    with zipfile.ZipFile(z_tmp, "w", allowZip64=True) as zf:
        for fp in [csv_per_video_out, csv_summary_out, csv_compare_out, json_out, manifest_path, telemetry_path]:
            if fp and os.path.exists(fp):
                zf.write(fp, arcname=os.path.basename(fp), compress_type=zipfile.ZIP_DEFLATED)
        for vp in mp4_files:
            zf.write(vp, arcname=os.path.join("interactive_5_videos", os.path.basename(vp)), compress_type=zipfile.ZIP_STORED)
    with zipfile.ZipFile(z_tmp, "r") as zv:
        bad = zv.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC32 integrity check failed on member: {bad}")
    os.replace(z_tmp, zip_all_out)

    print("\n" + "=" * 78)
    print(f" Interactive Benchmark vs. Anchor-Forcing Baseline ({len(mp4_files)} videos)")
    print("=" * 78)
    for cr in comparison_rows:
        print(f"  * {cr['dimension']:<26}: Base={cr['baseline']:6.2f}% | {model_name}={cr['method']:6.2f}% | Delta={cr['delta']:+6.2f}%")
    print("=" * 78)

    return {
        "model_name": model_name,
        "mp4_files": mp4_files,
        "vbench_result_dir": vbench_result_dir,
        "json_out": json_out,
        "csv_summary_out": csv_summary_out,
        "csv_per_video_out": csv_per_video_out,
        "csv_compare_out": csv_compare_out,
        "zip_all_out": zip_all_out,
        "manifest_path": manifest_path,
        "telemetry_path": telemetry_path,
        "comparison_rows": comparison_rows,
        "per_video_records": per_video_records,
        "summary_payload": summary_payload,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate interactive generated videos against Anchor-Forcing baseline.")
    p.add_argument("--video_dir", type=str, required=True)
    p.add_argument("--model_name", type=str, default="Anchor-Forcing-EntitySink")
    p.add_argument("--manifest_path", type=str, default=None)
    p.add_argument("--telemetry_path", type=str, default=None)
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--latent_frames", type=int, default=240)
    p.add_argument("--switch_frame_indices", type=str, default="40,80,120,160,200")
    p.add_argument("--no_auto_install", action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    sw = [int(x) for x in str(args.switch_frame_indices).split(",") if x.strip()]
    evaluate_interactive_directory(
        video_dir=args.video_dir,
        model_name=args.model_name,
        manifest_path=args.manifest_path,
        telemetry_path=args.telemetry_path,
        data_path=args.data_path,
        latent_frames=args.latent_frames,
        switch_frame_indices=sw,
        auto_install_vbench=not args.no_auto_install,
    )


if __name__ == "__main__":
    main()
