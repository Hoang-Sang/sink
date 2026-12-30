"""Dynamic Degree (Official VBench RAFT-Things Optical Flow).

Stages offline checkpoint from:
  <ck_dir>/06_dynamic_degree_raft/raft-things.pth
into VBench's local cache directory and runs official VBench `dynamic_degree`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    DEFAULT_CK_DIR,
    ProgressTracker,
    aggregate_numeric_rows,
    discover_videos,
    free_gpu_memory,
    install_pyav_decord_shim_if_needed,
    require_ck_path,
    resolve_device,
    save_results_bundle,
    setup_control_logger,
)


def _stage_raft_cache(raft_pth: Path) -> Path:
    cache_root = Path(os.environ.get("VBENCH_CACHE_DIR", Path.home() / ".cache" / "vbench"))
    dst = cache_root / "raft_model" / "models" / "raft-things.pth"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or dst.stat().st_size != raft_pth.stat().st_size:
        shutil.copy2(raft_pth, dst)
    return dst


def evaluate_folder(
    video_dir: Path,
    ck_dir: Path = DEFAULT_CK_DIR,
    out_dir: Optional[Path] = None,
    device_str: str = "auto",
    logger=None,
) -> Dict[str, Any]:
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    install_pyav_decord_shim_if_needed()
    from vbench import VBench

    device = resolve_device(device_str)
    out_path = Path(out_dir) if out_dir else Path(video_dir) / "_eval_dynamic_degree"
    logger = logger or setup_control_logger("dynamic_degree", out_path / "eval_control.log")

    raft_pth = require_ck_path(ck_dir, "06_dynamic_degree_raft/raft-things.pth")
    staged = _stage_raft_cache(raft_pth)
    logger.info("Staged offline RAFT weight %s -> %s", raft_pth, staged)

    videos = discover_videos(video_dir)
    stage_dir = out_path / "_stage_videos"
    res_dir = out_path / "_vbench_raw"
    shutil.rmtree(stage_dir, ignore_errors=True)
    shutil.rmtree(res_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    for vp in videos:
        shutil.copy2(vp, stage_dir / vp.name)

    full_info = res_dir / "VBench_full_info.json"
    full_info.write_text("[]", encoding="utf-8")

    tracker = ProgressTracker(len(videos), "DynamicDegree_RAFT", logger, device=device)
    vb = VBench(device, str(full_info), str(res_dir))
    tag = "dynamic_degree"
    vb.evaluate(
        videos_path=str(stage_dir),
        name=tag,
        prompt_list=[],
        dimension_list=["dynamic_degree"],
        local=False,
        mode="custom_input",
    )

    jfiles = sorted(res_dir.glob(f"{tag}*_eval_results.json"))
    assert jfiles, f"Missing VBench dynamic_degree output JSON in {res_dir}"
    entries = json.loads(jfiles[-1].read_text(encoding="utf-8"))["dynamic_degree"][1]

    rows: List[Dict[str, Any]] = []
    for ent in entries:
        vname = Path(ent["video_path"]).name
        val = float(ent["video_results"]) * 100.0
        rows.append({"video": vname, "dynamic_degree": round(val, 4)})
        tracker.update(1, item_label=vname[:32], metric_summary=f"Dyn={val:.1f}%")

    summary = aggregate_numeric_rows(rows)
    elapsed = tracker.finish(summary=f"mean_dynamic={summary.get('dynamic_degree', 0.0):.2f}%")
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["num_videos"] = len(rows)
    save_results_bundle(out_path, "dynamic_degree", rows, summary, logger)

    shutil.rmtree(stage_dir, ignore_errors=True)
    del vb
    free_gpu_memory()
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Official VBench Dynamic Degree (RAFT)")
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--ck-dir", type=Path, default=DEFAULT_CK_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    evaluate_folder(args.video_dir, args.ck_dir, args.out_dir, args.device)


if __name__ == "__main__":
    main()
