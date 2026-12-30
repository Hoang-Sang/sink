"""Big Suite 3: Spatial Edit Locality (HotSwap) + Entity Re-Entry Identity + Unintended BG Drift (Exp1 & Exp4).

Runs:
  1. m08 CLIP ViT-L/14: CLIP_Align, CLIP_Dir_Switch, Delta_CLIP_Switch
  2. m10 Grounding-DINO + SAM 2.1 + DINOv2: Delta_CLIP_I, Delta_DINO, Entity_ReEntry_DINOv2, Entity_Detect_Rate
  3. Optional m04 MUSIQ: IQ_Drop_FirstLast15, IQ_Drift_Abs
  4. Optional m11 OWLv2 + DreamSim: Unintended_DreamSim_bg, DreamSim_CrossClip_Sim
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
    discover_videos,
    parse_switch_latent_arg,
    resolve_device,
    save_results_bundle,
    setup_control_logger,
)
from metrics import (
    imaging_quality_and_iq_drift,
    clip_align_and_switch_dir,
    edit_locality_and_entity_reentry,
    unintended_change_dreamsim,
)


def run_suite(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    prompts_jsonl: Optional[Path] = DEFAULT_PROMPTS_JSONL,
    switch_latent: Sequence[int] = DEFAULT_SWITCH_LATENT,
    entity_query: Optional[str] = None,
    with_musiq: bool = False,
    with_dreamsim: bool = False,
    allow_bbox_fallback: bool = False,
    allow_dinov2_fallback: bool = False,
    device_str: str = "auto",
    logger=None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_suite_locality_reentry"
    logger = logger or setup_control_logger("hotswap_locality_and_reentry", out_path / "eval_control.log")

    videos = discover_videos(video_dir)
    merged: Dict[str, Dict[str, Any]] = {vp.name: {"video": vp.name} for vp in videos}

    plan = [
        ("Stage1_CLIP_Dir", lambda: clip_align_and_switch_dir.evaluate_folder(video_dir, ck_dir, out_path / "stage1_clip_l14", prompts_jsonl=prompts_jsonl, switch_latent=switch_latent, device_str=device_str, logger=logger)),
        ("Stage2_GDINO_Locality_ReEntry", lambda: edit_locality_and_entity_reentry.evaluate_folder(video_dir, ck_dir, out_path / "stage2_locality", prompts_jsonl=prompts_jsonl, switch_latent=switch_latent, entity_query=entity_query, allow_bbox_fallback=allow_bbox_fallback, allow_dinov2_fallback=allow_dinov2_fallback, device_str=device_str, logger=logger)),
    ]
    if with_musiq:
        plan.append(("Stage3_MUSIQ_IQDrop", lambda: imaging_quality_and_iq_drift.evaluate_folder(video_dir, ck_dir, out_path / "stage3_musiq", device_str=device_str, logger=logger)))
    if with_dreamsim:
        plan.append(("Stage4_OWLv2_DreamSim", lambda: unintended_change_dreamsim.evaluate_folder(video_dir, ck_dir, out_path / "stage4_dreamsim", prompts_jsonl=prompts_jsonl, switch_latent=switch_latent, entity_query=entity_query, allow_bbox_fallback=allow_bbox_fallback, device_str=device_str, logger=logger)))

    tracker = ProgressTracker(len(plan), "HotSwap_Locality_ReEntry", logger, device=device)
    for st_name, fn in plan:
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
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    tracker.finish(
        summary=f"CLIP_Dir={summary.get('CLIP_Dir_Switch (%)', 0):+.2f}% | dDINO={summary.get('Delta_DINO', 0):+.4f} | ReID={summary.get('Entity_ReEntry_DINOv2 (%)', 0):.2f}%"
    )
    save_results_bundle(out_path, "locality_and_reentry_suite", rows, summary, logger)
    return {"rows": rows, "summary": summary, "out_dir": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Big Suite 3: HotSwap Locality + Entity Re-Entry + DreamSim(bg)")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_JSONL)
    ap.add_argument("--switch-latent", type=str, default=None)
    ap.add_argument("--entity-query", type=str, default=None)
    ap.add_argument("--with-musiq", action="store_true")
    ap.add_argument("--with-dreamsim", action="store_true")
    ap.add_argument("--allow-bbox-fallback", action="store_true", help="Allow bbox fallback if official `sam2` is missing")
    ap.add_argument("--allow-dinov2-fallback", action="store_true", help="Allow DINOv2 fallback if `timm` (DINO-B/16) is missing")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    run_suite(
        video_dir=args.video_dir,
        ck_dir=args.ck_dir,
        out_dir=args.out_dir,
        prompts_jsonl=args.prompts_jsonl,
        switch_latent=parse_switch_latent_arg(args.switch_latent),
        entity_query=args.entity_query,
        with_musiq=args.with_musiq,
        with_dreamsim=args.with_dreamsim,
        allow_bbox_fallback=args.allow_bbox_fallback,
        allow_dinov2_fallback=args.allow_dinov2_fallback,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
