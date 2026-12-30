"""Official VBench & VBench-Long 7-Dim (+ optional Overall Consistency) Evaluation Suite.

Pre-stages ALL offline weights from --ck-dir (or EVAL_CK_DIR) and supports:
  - --engine official_vbench      : Exact `Vchitect/VBench` (`from vbench import VBench`, short/whole-video)
  - --engine official_vbench_long : Exact `Vchitect/VBench/vbench2_beta_long` (`VBenchLong`, 2s clips @ 8fps,
                                    intra-clip DINO/CLIP + cross-clip DINOv2/DreamSim — used by LongLive,
                                    MemFlow, Anchor Forcing, MemRoPE, HotSwap!)
  - --engine modular              : Bit-for-bit aligned per-metric scripts sequentially (low VRAM)

Computes all 4 literature aggregates: Official_Q7 (%), LongLive_Q5 (%), AF_Q6 (%), NonDyn_6Mean (%).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DEFAULT_CK_DIR,
    DEFAULT_PROMPTS_JSONL,
    VBENCH_CORE_7_DIMS,
    ProgressTracker,
    aggregate_numeric_rows,
    compute_vbench_aggregates,
    discover_videos,
    free_gpu_memory,
    install_pyav_decord_shim_if_needed,
    load_story_prompts,
    match_prompts_for_video,
    require_ck_path,
    resolve_device,
    save_results_bundle,
    setup_control_logger,
)


def stage_all_vbench_offline_weights(ck_dir: Path, logger) -> None:
    """Stage ALL official VBench & VBench-Long weights offline from experiment/ck/ into local caches."""
    vb_cache = Path(os.environ.get("VBENCH_CACHE_DIR", Path.home() / ".cache" / "vbench"))
    clip_cache = Path.home() / ".cache" / "clip"
    torch_cache = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch")) / "hub" / "checkpoints"

    copies = [
        (require_ck_path(ck_dir, "01_subject_consistency_dino/dino_vitbase16_pretrain.pth"), torch_cache / "dino_vitbase16_pretrain.pth"),
        (require_ck_path(ck_dir, "02_background_consistency_clip_b32/ViT-B-32.pt"), clip_cache / "ViT-B-32.pt"),
        (require_ck_path(ck_dir, "03_aesthetic_quality_laion/ViT-L-14.pt"), clip_cache / "ViT-L-14.pt"),
        (require_ck_path(ck_dir, "03_aesthetic_quality_laion/sa_0_4_vit_l_14_linear.pth"), vb_cache / "aesthetic_model" / "emb_reader" / "sa_0_4_vit_l_14_linear.pth"),
        (require_ck_path(ck_dir, "04_imaging_quality_musiq/musiq_spaq_ckpt-358bb6af.pth"), vb_cache / "pyiqa_model" / "musiq_spaq_ckpt-358bb6af.pth"),
        (require_ck_path(ck_dir, "05_motion_smoothness_amt/amt-s.pth"), vb_cache / "amt_model" / "amt-s.pth"),
        (require_ck_path(ck_dir, "06_dynamic_degree_raft/raft-things.pth"), vb_cache / "raft_model" / "models" / "raft-things.pth"),
    ]
    for src, dst in copies:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)

    # Also stage DreamSim ensemble into ~/.cache for VBenchLong background_consistency clip2clip
    ds_src = ck_dir / "12_unintended_change_owlv2_dreamsim" / "dreamsim_ensemble"
    if ds_src.is_dir():
        ds_dst = Path.home() / ".cache"
        for item in ds_src.iterdir():
            target = ds_dst / item.name
            if item.is_file() and (not target.is_file() or target.stat().st_size != item.stat().st_size):
                shutil.copy2(item, target)
            elif item.is_dir() and not target.exists():
                shutil.copytree(item, target)

    # Also stage ViCLIP checkpoint for optional official VBench `overall_consistency` (VBench 5s / MovieGenBench)
    viclip_src = ck_dir / "09_video_text_viclip" / "ViClip-InternVid-10M-FLT.pth"
    if viclip_src.is_file():
        viclip_dst = vb_cache / "ViCLIP" / "ViClip-InternVid-10M-FLT.pth"
        viclip_dst.parent.mkdir(parents=True, exist_ok=True)
        if not viclip_dst.is_file() or viclip_dst.stat().st_size != viclip_src.stat().st_size:
            shutil.copy2(viclip_src, viclip_dst)

    logger.info("Staged all offline VBench + VBench-Long checkpoints from %s into local caches.", ck_dir)


def _run_official_vbench_engine(
    videos: List[Path],
    ck_dir: Path,
    out_path: Path,
    device,
    use_long: bool,
    logger,
    with_overall_consistency: bool = False,
    prompts_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    install_pyav_decord_shim_if_needed()
    stage_all_vbench_offline_weights(ck_dir, logger)

    stage_dir = out_path / "_vbench_stage_videos"
    res_dir = out_path / "_vbench_raw_results"
    shutil.rmtree(stage_dir, ignore_errors=True)
    shutil.rmtree(res_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    for vp in videos:
        shutil.copy2(vp, stage_dir / vp.name)

    full_info = res_dir / "VBench_full_info.json"
    full_info.write_text("[]", encoding="utf-8")

    if use_long:
        from vbench2_beta_long import VBenchLong

        vb = VBenchLong(device, str(full_info), str(res_dir))
        eval_mode = "long_custom_input"
        eval_kwargs = dict(
            use_semantic_splitting=False,
            clip_length_config="clip_length_mix.yaml",
            imaging_quality_preprocessing_mode="longer",
            sb_clip2clip_feat_extractor="dinov2",
            bg_clip2clip_feat_extractor="dreamsim",
            w_inclip=0.5,
            w_clip2clip=0.5,
        )
        stage_label = "VBenchLong_7Dim"
    else:
        from vbench import VBench

        vb = VBench(device, str(full_info), str(res_dir))
        eval_mode = "custom_input"
        eval_kwargs = dict(imaging_quality_preprocessing_mode="longer")
        stage_label = "VBench_7Dim"

    dims_to_run = list(VBENCH_CORE_7_DIMS) + (["overall_consistency"] if with_overall_consistency else [])
    stories = load_story_prompts(prompts_path) if (with_overall_consistency and prompts_path) else []
    prompt_map = {str(stage_dir / vp.name): match_prompts_for_video(vp, stories)[0] for vp in videos} if (with_overall_consistency and stories) else {}

    scores_by_vid: Dict[str, Dict[str, Any]] = {vp.name: {"video": vp.name} for vp in videos}
    tracker = ProgressTracker(len(dims_to_run), stage_label, logger, device=device)

    for dim in dims_to_run:
        tag = f"{stage_label.lower()}_{dim}"
        vb.evaluate(
            videos_path=str(stage_dir),
            name=tag,
            prompt_list=prompt_map if (dim == "overall_consistency" and prompt_map) else [],
            dimension_list=[dim],
            local=False,
            mode=eval_mode,
            **eval_kwargs,
        )
        jfiles = sorted(res_dir.glob(f"{tag}*_eval_results.json"))
        assert jfiles, f"Missing VBench result JSON for {dim} in {res_dir}"
        raw_res = json.loads(jfiles[-1].read_text(encoding="utf-8"))[dim]
        entries = raw_res[1] if isinstance(raw_res, list) and len(raw_res) > 1 else []
        vals = []
        for ent in entries:
            vpath_str = ent.get("video_path", "")
            bn = Path(vpath_str).name
            # VBenchLong may key clips as <stem>-0.mp4 -> map back to parent video name if needed
            if bn not in scores_by_vid:
                matched = next((v.name for v in videos if bn.startswith(v.stem)), None)
                bn = matched or bn
            raw_v = float(ent["video_results"])
            pct_v = raw_v if (dim == "imaging_quality" and raw_v > 1.0) else raw_v * 100.0
            if bn in scores_by_vid:
                scores_by_vid[bn].setdefault(f"_{dim}_vals", []).append(pct_v)
                vals.append(pct_v)
        for bn in scores_by_vid:
            vlist = scores_by_vid[bn].pop(f"_{dim}_vals", None)
            if vlist:
                scores_by_vid[bn][dim] = round(float(np.mean(vlist)), 4)
        mean_d = float(np.mean(vals)) if vals else float(raw_res[0]) * (1.0 if dim == "imaging_quality" and float(raw_res[0]) > 1.0 else 100.0)
        tracker.update(1, item_label=dim, metric_summary=f"mean={mean_d:.2f}%")
        free_gpu_memory()

    tracker.finish(summary=f"7 official dims ({stage_label}) completed on {len(videos)} videos")
    shutil.rmtree(stage_dir, ignore_errors=True)
    del vb
    free_gpu_memory()

    rows = []
    for vp in videos:
        rec = scores_by_vid[vp.name]
        rec.update({k: round(v, 4) for k, v in compute_vbench_aggregates(rec).items()})
        rows.append(rec)
    return rows


def _run_modular_vbench_engine(
    videos: List[Path],
    video_dir: Path,
    ck_dir: Path,
    out_path: Path,
    device_str: str,
    logger,
    with_overall_consistency: bool = False,
    prompts_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    from metrics import (
        aesthetic_quality,
        background_consistency,
        dynamic_degree,
        imaging_quality_and_iq_drift,
        motion_smoothness,
        subject_consistency,
        temporal_flickering_ssim_hsv,
        viclip_score,
    )

    stages = [
        ("subject_consistency", lambda: subject_consistency.evaluate_folder(video_dir, ck_dir, out_path / "subject", device_str=device_str, frame_stride=1, logger=logger)),
        ("background_consistency", lambda: background_consistency.evaluate_folder(video_dir, ck_dir, out_path / "background", device_str=device_str, frame_stride=1, logger=logger)),
        ("aesthetic_quality", lambda: aesthetic_quality.evaluate_folder(video_dir, ck_dir, out_path / "aesthetic", device_str=device_str, frame_stride=1, logger=logger)),
        ("imaging_quality_and_iq_drift", lambda: imaging_quality_and_iq_drift.evaluate_folder(video_dir, ck_dir, out_path / "imaging", device_str=device_str, frame_stride=1, logger=logger)),
        ("motion_smoothness", lambda: motion_smoothness.evaluate_folder(video_dir, ck_dir, out_path / "motion", device_str=device_str, logger=logger)),
        ("dynamic_degree", lambda: dynamic_degree.evaluate_folder(video_dir, ck_dir, out_path / "dynamic", device_str=device_str, logger=logger)),
        ("temporal_flickering", lambda: temporal_flickering_ssim_hsv.evaluate_folder(video_dir, ck_dir, out_path / "flicker", logger=logger)),
    ]
    if with_overall_consistency:
        stages.append(("overall_consistency", lambda: viclip_score.evaluate_folder(video_dir, ck_dir, out_path / "overall_consistency", prompts_jsonl=prompts_path, switch_latent=[], device_str=device_str, logger=logger)))

    merged: Dict[str, Dict[str, Any]] = {vp.name: {"video": vp.name} for vp in videos}
    tracker = ProgressTracker(len(stages), "VBench_Modular", logger, device=resolve_device(device_str))
    for st_name, fn in stages:
        res = fn()
        for r in res["rows"]:
            vn = r["video"]
            if vn in merged:
                for k, v in r.items():
                    if k != "video":
                        merged[vn][k] = v
        tracker.update(1, item_label=st_name)
    tracker.finish(summary=f"Modular official-aligned VBench-7 finished on {len(videos)} videos")

    rows = []
    for vp in videos:
        rec = merged[vp.name]
        rec.update({k: round(v, 4) for k, v in compute_vbench_aggregates(rec).items()})
        rows.append(rec)
    return rows


def run_suite(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    engine: str = "official_vbench",
    with_overall_consistency: bool = False,
    prompts_jsonl: Optional[Path] = None,
    device_str: str = "auto",
    logger=None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / f"_eval_{engine}"
    logger = logger or setup_control_logger("vbench_eval", out_path / "eval_control.log")
    videos = discover_videos(video_dir)
    logger.info("VBench Suite | engine=%s | videos=%d | video_dir=%s | ck_dir=%s", engine, len(videos), video_dir, ck_dir)

    if engine == "official_vbench":
        rows = _run_official_vbench_engine(
            videos, ck_dir, out_path, device, use_long=False, logger=logger,
            with_overall_consistency=with_overall_consistency, prompts_path=prompts_jsonl,
        )
    elif engine == "official_vbench_long":
        rows = _run_official_vbench_engine(
            videos, ck_dir, out_path, device, use_long=True, logger=logger,
            with_overall_consistency=with_overall_consistency, prompts_path=prompts_jsonl,
        )
    elif engine == "modular":
        rows = _run_modular_vbench_engine(
            videos, video_dir, ck_dir, out_path, device_str, logger,
            with_overall_consistency=with_overall_consistency, prompts_path=prompts_jsonl,
        )
    else:
        raise ValueError(f"Unknown engine: {engine} (use 'official_vbench', 'official_vbench_long', or 'modular')")

    summary = aggregate_numeric_rows(rows)
    summary.update({k: round(v, 4) for k, v in compute_vbench_aggregates(summary).items()})
    summary["engine"] = engine
    summary["num_videos"] = len(rows)
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    save_results_bundle(out_path, f"vbench_7dim_{engine}", rows, summary, logger)
    return {"rows": rows, "summary": summary, "out_dir": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Official VBench & VBench-Long 7-Dim Evaluation Suite")
    ap.add_argument("--video-dir", type=Path, required=True, help="Path to folder containing MP4 videos")
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR, help="Path to offline checkpoints (experiment/ck)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for logs, CSV, JSON")
    ap.add_argument(
        "--engine",
        choices=["official_vbench", "official_vbench_long", "modular"],
        default="official_vbench",
        help="official_vbench (5s/whole), official_vbench_long (VBenchLong 2s clips + DINOv2/DreamSim), or modular",
    )
    ap.add_argument("--with-overall-consistency", action="store_true", help="Also run official VBench overall_consistency (ViCLIP)")
    ap.add_argument("--prompts-jsonl", type=Path, default=None, help="Optional prompts file (.txt/.json/.jsonl) for overall_consistency")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    run_suite(
        args.video_dir,
        args.ck_dir,
        args.out_dir,
        args.engine,
        with_overall_consistency=args.with_overall_consistency,
        prompts_jsonl=args.prompts_jsonl,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
