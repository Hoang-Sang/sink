"""Shared offline checkpoint routing, video I/O, terminal progress (% / Elapsed / ETA), control logging, and VBench aggregation."""

from __future__ import annotations

import csv
import gc
import importlib.util
import json
import logging
import math
import os
import re
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import av
import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_CK_CANDIDATES = [
    *([Path(os.environ["EVAL_CK_DIR"])] if os.environ.get("EVAL_CK_DIR") else []),
    _THIS_DIR.parent / "ck",
    _THIS_DIR.parent / "checkpoints" / "metrics",
    *([_THIS_DIR.parents[2] / "experiment" / "ck"] if len(_THIS_DIR.parents) >= 3 else []),
]
DEFAULT_CK_DIR = next((p for p in _CK_CANDIDATES if p.is_dir()), _THIS_DIR.parent / "checkpoints" / "metrics")

_PROMPT_CANDIDATES = [
    *([Path(os.environ["EVAL_PROMPTS_PATH"])] if os.environ.get("EVAL_PROMPTS_PATH") else []),
    _THIS_DIR.parent / "prompts" / "interactive_benchmark.jsonl",
    *([_THIS_DIR.parents[1] / "code" / "anchor_forcing_entity_sink" / "prompts" / "interactive_benchmark.jsonl"] if len(_THIS_DIR.parents) >= 2 else []),
    *([_THIS_DIR.parents[1] / "dataset" / "test" / "01_memflow_interactive_100" / "interactive_benchmark.jsonl"] if len(_THIS_DIR.parents) >= 2 else []),
    *([_THIS_DIR.parents[2] / "dataset" / "test" / "01_memflow_interactive_100" / "interactive_benchmark.jsonl"] if len(_THIS_DIR.parents) >= 3 else []),
]
DEFAULT_PROMPTS_JSONL = next((p for p in _PROMPT_CANDIDATES if p.is_file()), _THIS_DIR.parent / "prompts" / "interactive_benchmark.jsonl")
DEFAULT_SWITCH_LATENT = [40, 80, 120, 160, 200]

# Official VBench min-max normalization bounds & weights (vbench/scripts/cal_final_score.py)
VBENCH_CORE_7_DIMS: List[str] = [
    "subject_consistency",
    "background_consistency",
    "temporal_flickering",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
]
VBENCH_Q5_DIMS: List[str] = [
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "aesthetic_quality",
    "imaging_quality",
]
VBENCH_AF_Q6_DIMS: List[str] = [
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
]
VBENCH_NONDYN_6_DIMS: List[str] = [
    "subject_consistency",
    "background_consistency",
    "temporal_flickering",
    "motion_smoothness",
    "aesthetic_quality",
    "imaging_quality",
]
VBENCH_BOUNDS: Dict[str, Tuple[float, float]] = {
    "subject_consistency": (0.1462, 1.0),
    "background_consistency": (0.2615, 1.0),
    "temporal_flickering": (0.6293, 1.0),
    "motion_smoothness": (0.7060, 0.9975),
    "dynamic_degree": (0.0, 1.0),
    "aesthetic_quality": (0.0, 1.0),
    "imaging_quality": (0.0, 1.0),
    "overall_consistency": (0.0, 0.3640),
}
VBENCH_WEIGHTS: Dict[str, float] = {
    "subject_consistency": 1.0,
    "background_consistency": 1.0,
    "temporal_flickering": 1.0,
    "motion_smoothness": 1.0,
    "dynamic_degree": 0.5,
    "aesthetic_quality": 1.0,
    "imaging_quality": 1.0,
}


def fmt_hms(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def gpu_mem_str(device: torch.device) -> str:
    if device.type != "cuda" or not torch.cuda.is_available():
        return "CPU"
    alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    tot = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    return f"VRAM {alloc:.1f}/{tot:.1f}GB (peak {peak:.1f}GB)"


def resolve_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def free_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def setup_control_logger(name: str, log_file: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
    """Create a structured control logger writing to both stdout and an optional persistent run log file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(log_file), mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class ProgressTracker:
    """Terminal progress bar + control-log heartbeat displaying %, count, elapsed time, ETA, speed, and VRAM."""

    def __init__(
        self,
        total: int,
        stage_name: str,
        logger: logging.Logger,
        device: Optional[torch.device] = None,
        bar_width: int = 24,
        log_every: int = 1,
    ) -> None:
        self.total = max(1, int(total))
        self.stage_name = stage_name
        self.logger = logger
        self.device = device or resolve_device("auto")
        self.bar_width = bar_width
        self.log_every = max(1, int(log_every))
        self.done = 0
        self.t0 = time.perf_counter()
        self.logger.info(
            "START stage='%s' | total=%d | device=%s | %s",
            self.stage_name,
            self.total,
            self.device,
            gpu_mem_str(self.device),
        )

    def update(self, step: int = 1, item_label: str = "", metric_summary: str = "") -> None:
        self.done = min(self.total, self.done + step)
        elapsed = time.perf_counter() - self.t0
        pct = 100.0 * self.done / float(self.total)
        rate = self.done / max(1e-6, elapsed)
        eta = (self.total - self.done) / max(1e-6, rate)
        filled = int(round(self.bar_width * self.done / float(self.total)))
        bar = "#" * filled + "-" * (self.bar_width - filled)
        extra = f" | {item_label}" if item_label else ""
        if metric_summary:
            extra += f" | {metric_summary}"
        line = (
            f"\r[{self.stage_name}] [{bar}] {pct:6.2f}% ({self.done}/{self.total}) | "
            f"Elapsed {fmt_hms(elapsed)} | ETA {fmt_hms(eta)} | {rate:.2f}/s | "
            f"{gpu_mem_str(self.device)}{extra}"
        )
        sys.stdout.write(line)
        sys.stdout.flush()

        if self.done == self.total or (self.done % self.log_every == 0):
            sys.stdout.write("\n")
            sys.stdout.flush()
            self.logger.info(
                "PROGRESS [%s] %6.2f%% (%d/%d) | elapsed=%s | eta=%s | rate=%.2f/s | %s%s",
                self.stage_name,
                pct,
                self.done,
                self.total,
                fmt_hms(elapsed),
                fmt_hms(eta),
                rate,
                gpu_mem_str(self.device),
                extra,
            )

    def finish(self, summary: str = "") -> float:
        elapsed = time.perf_counter() - self.t0
        self.logger.info(
            "DONE stage='%s' | completed=%d/%d | total_time=%s | %s%s",
            self.stage_name,
            self.done,
            self.total,
            fmt_hms(elapsed),
            gpu_mem_str(self.device),
            f" | {summary}" if summary else "",
        )
        return elapsed


def require_ck_path(ck_dir: Path, relative_subpath: str) -> Path:
    """Strictly resolve an offline checkpoint path under ck_dir; raise immediately if missing."""
    target = Path(ck_dir) / relative_subpath
    if not target.exists():
        raise FileNotFoundError(
            f"Required offline metric checkpoint not found: {target}\n"
            f"Expected under --ck-dir={ck_dir}. Verify experiment/ck/weights_manifest.json."
        )
    return target


def discover_videos(video_dir: Path, extensions: Tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")) -> List[Path]:
    """Recursively or directly find sorted video files inside video_dir."""
    vdir = Path(video_dir)
    if vdir.is_file() and vdir.suffix.lower() in extensions:
        return [vdir]
    if not vdir.is_dir():
        raise FileNotFoundError(f"Video directory does not exist: {vdir}")
    vids = sorted(
        p for p in vdir.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions and not p.name.endswith(".tmp.mp4")
    )
    if not vids:
        raise RuntimeError(f"No video files ({extensions}) found in: {vdir}")
    return vids


def decode_video_rgb(video_path: Path, max_frames: Optional[int] = None, stride: int = 1) -> Tuple[List[np.ndarray], float]:
    """Decode video frames as RGB uint8 numpy arrays using PyAV."""
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else 16.0
    frames: List[np.ndarray] = []
    for idx, frame in enumerate(container.decode(video=0)):
        if stride > 1 and (idx % stride != 0):
            continue
        frames.append(frame.to_ndarray(format="rgb24"))
        if max_frames is not None and len(frames) >= max_frames:
            break
    container.close()
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from video: {video_path}")
    return frames, fps


def install_pyav_decord_shim_if_needed() -> None:
    """Lossless PyAV reader for Python 3.13+ where `decord` wheel is unavailable (exact RGB match to decord)."""
    if "decord" in sys.modules or importlib.util.find_spec("decord") is not None:
        return

    class _PyAVNDArray(np.ndarray):
        def asnumpy(self) -> np.ndarray:
            return np.asarray(self)

    class _PyAVVideoReader:
        def __init__(self, uri: str, ctx=None, width: int = -1, height: int = -1, num_threads: int = 0, fault_tol: int = -1):
            container = av.open(str(uri))
            st = container.streams.video[0]
            self._fps = float(st.average_rate) if st.average_rate else 16.0
            frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
            container.close()
            assert frames, f"Decoded 0 frames from {uri}"
            arr = np.stack(frames, axis=0)
            if width > 0 and height > 0 and (arr.shape[2] != width or arr.shape[1] != height):
                t = torch.from_numpy(arr).permute(0, 3, 1, 2).float()
                arr = (
                    torch.nn.functional.interpolate(t, size=(height, width), mode="bilinear", align_corners=False)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .contiguous()
                    .numpy()
                )
            self._frames = np.ascontiguousarray(arr, dtype=np.uint8)

        def __len__(self) -> int:
            return int(self._frames.shape[0])

        def get_avg_fps(self) -> float:
            return float(self._fps)

        def seek(self, pos: int) -> None:
            return None

        def __getitem__(self, idx):
            return self._frames[idx].view(_PyAVNDArray)

        def get_batch(self, indices):
            idx_np = indices.long().cpu().numpy() if isinstance(indices, torch.Tensor) else np.asarray(indices, dtype=np.int64)
            return self._frames[idx_np].view(_PyAVNDArray)

    dec_mod = types.ModuleType("decord")
    dec_mod.VideoReader = _PyAVVideoReader
    dec_mod.cpu = lambda idx=0: f"cpu({idx})"
    dec_mod.gpu = lambda idx=0: f"gpu({idx})"
    dec_mod.bridge = types.SimpleNamespace(set_bridge=lambda *a, **kw: None)
    sys.modules["decord"] = dec_mod


def parse_switch_latent_arg(raw: Optional[str], default: Sequence[int] = DEFAULT_SWITCH_LATENT) -> List[int]:
    """Parse comma-separated latent switch indices (e.g. '9', '40,80,120,160,200', '120,240,360,480,600', or 'none')."""
    if raw is None:
        return list(default)
    s = raw.strip().lower()
    if s in ("", "none", "null", "[]"):
        return []
    return [int(tok.strip()) for tok in s.split(",") if tok.strip()]


def get_block_aligned_switch_pixels(
    num_pixel_frames: int,
    switch_latent_indices: Sequence[int] = DEFAULT_SWITCH_LATENT,
    block_size: int = 3,
) -> List[int]:
    """Exact Wan2.1 causal 3D-VAE block-aligned switch pixel frames.

    Examples (block_size=3):
      - D2 5s   (81f,  switch=[9])                    -> eff=[9]                     -> pixel=[33]
      - D1 60s  (957f, switch=[40,80,120,160,200])    -> eff=[42,81,120,162,201]     -> pixel=[165,321,477,645,801]
      - D4 180s (2877f,switch=[120,240,360,480,600])  -> eff=[120,240,360,480,600]   -> pixel=[477,957,1437,1917,2397]
    """
    eff_lat = [int(math.ceil(sf / float(block_size)) * block_size) for sf in switch_latent_indices]
    return [min(num_pixel_frames - 1, max(1, 1 + 4 * (sf - 1))) for sf in eff_lat]


def resolve_switch_pixels(
    num_pixel_frames: int,
    num_prompts: int,
    switch_latent_indices: Sequence[int] = DEFAULT_SWITCH_LATENT,
    block_size: int = 3,
) -> Tuple[List[int], List[int]]:
    """Return `(switch_pixel_frames, segment_bounds)` cleanly for ANY video length (5s, 10s, 60s, 180s).

    - Single-prompt video (`num_prompts <= 1`): returns `([], [0, num_pixel_frames])`.
    - Multi-prompt video with matching `switch_latent_indices` that fit inside the video:
      uses exact Wan2.1 causal 3D-VAE block-aligned switch frames.
    - Otherwise (e.g. default 60s switches passed on a 5s 2-prompt clip): falls back cleanly to
      exact uniform segment boundaries (so 5s D2 and 10s D3 NEVER get wiped to `sw_dec = []`!).
    """
    if num_prompts <= 1 or num_pixel_frames < 2:
        return [], [0, num_pixel_frames]
    n_sw = num_prompts - 1
    if switch_latent_indices and len(switch_latent_indices) >= n_sw:
        cand_sw = get_block_aligned_switch_pixels(num_pixel_frames, switch_latent_indices[:n_sw], block_size=block_size)
        # Accept block-aligned switch frames if strictly monotonic and strictly inside (0, num_pixel_frames - 1)
        if all(0 < s < num_pixel_frames - 1 for s in cand_sw) and all(cand_sw[i] < cand_sw[i + 1] for i in range(len(cand_sw) - 1)):
            return cand_sw, [0] + cand_sw + [num_pixel_frames]
    # Uniform boundary fallback (e.g., 5s 81f with 2 prompts -> pixel 40, or StoryEval 10s 161f)
    bounds = np.linspace(0, num_pixel_frames, num=num_prompts + 1, dtype=int).tolist()
    sw_unif = [max(1, min(num_pixel_frames - 2, b)) for b in bounds[1:-1]]
    return sw_unif, [0] + sw_unif + [num_pixel_frames]


def load_story_prompts(prompts_path: Optional[Path], audio_only_policy: str = "carry_prev") -> List[List[str]]:
    """Load prompts from D1 (.jsonl), D2 (.txt/.json), D3 StoryEval (.json), D4 StreamAV-Bench (.json), or D5/D6 (.txt)."""
    if prompts_path is None or not Path(prompts_path).is_file():
        return []
    pth = Path(prompts_path)
    suf = pth.suffix.lower()

    if suf == ".jsonl":
        stories: List[List[str]] = []
        with open(pth, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ex = json.loads(line)
                plist = ex.get("prompts") or ex.get("prompts_list") or ex.get("prompt")
                if isinstance(plist, str):
                    stories.append([plist])
                elif isinstance(plist, list):
                    stories.append([str(x) for x in plist])
        return stories

    if suf == ".json":
        obj = json.loads(pth.read_text(encoding="utf-8"))
        # D3 StoryEval dict keyed by mp4 filename: {"clip.mp4": {"prompt": ..., "event_list": [...]}}
        if isinstance(obj, dict) and obj and all(isinstance(v, dict) and ("prompt" in v or "event_list" in v) for v in list(obj.values())[:5]):
            out: List[List[str]] = []
            for v in obj.values():
                ev = v.get("event_list")
                if isinstance(ev, list) and ev:
                    out.append([str(x) for x in ev])
                elif "prompt" in v:
                    out.append([str(v["prompt"])])
            return out
        items = obj if isinstance(obj, list) else obj.get("data", list(obj.values()))
        out = []
        for item in items:
            if isinstance(item, str):
                out.append([item])
            elif isinstance(item, dict):
                # D4 StreamAV-Bench Interactive Track (initial_prompt + updates with visual_prompt / Audio-only policy)
                if "updates" in item:
                    p0 = item.get("initial_prompt") or item.get("prompt") or ""
                    if isinstance(p0, dict):
                        p0 = p0.get("visual_prompt") or p0.get("prompt") or ""
                    cur = str(p0).strip()
                    seq = [cur]
                    for u in item.get("updates", []):
                        utype = str(u.get("update_type") or u.get("type") or "").lower()
                        if ("audio-only" in utype or utype == "audio") and audio_only_policy == "carry_prev":
                            seq.append(cur)
                        else:
                            up = str(u.get("visual_prompt") or u.get("prompt") or cur).strip()
                            cur = up or cur
                            seq.append(cur)
                    out.append(seq)
                elif "prompts" in item or "prompts_list" in item:
                    pl = item.get("prompts") or item.get("prompts_list")
                    out.append([str(x) for x in pl] if isinstance(pl, list) else [str(pl)])
                elif "prompt" in item:
                    out.append([str(item["prompt"])])
        return out

    # Plain-text prompt file (1 prompt per line; supports ' | ' multi-prompt delimiter)
    stories = []
    for line in pth.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if " | " in line:
            stories.append([seg.strip() for seg in line.split(" | ") if seg.strip()])
        else:
            stories.append([line])
    return stories


def match_prompts_for_video(video_path: Path, stories: List[List[str]], fallback_prompt: Optional[str] = None) -> List[str]:
    """Match a video filename (story003, interactive_003, dyna_000, I-0001, 003_, etc.) to its prompt list."""
    stem = video_path.stem
    if stories:
        # StreamAV-Bench 1-indexed IDs (I-0001 -> index 0)
        m_av = re.search(r"(?:^|[_-])I-(\d+)", stem)
        if m_av:
            idx = int(m_av.group(1)) - 1
            if 0 <= idx < len(stories):
                return stories[idx]
        m = re.search(r"(?:story|prompt|interactive|dyna|vid|video|idx|item|clip)[_-]?(\d+)", stem, flags=re.IGNORECASE)
        if m:
            idx = int(m.group(1))
            if 0 <= idx < len(stories):
                return stories[idx]
        m2 = re.match(r"^(\d+)[_-]", stem)
        if m2:
            idx = int(m2.group(1))
            if 0 <= idx < len(stories):
                return stories[idx]
        if len(stories) == 1:
            return stories[0]
    if fallback_prompt:
        return [fallback_prompt]
    clean = re.sub(r"[_-]+", " ", stem).strip()
    return [clean]


def norm_vbench_dim(dim: str, val_01: float) -> float:
    lo, hi = VBENCH_BOUNDS[dim]
    return (val_01 - lo) / (hi - lo)


def compute_vbench_aggregates(dim_scores_pct: Dict[str, Any]) -> Dict[str, float]:
    """Compute all literature-standard VBench aggregates from 0..100% (or 0..1) dimension scores."""
    numeric: Dict[str, float] = {
        k: float(v)
        for k, v in dim_scores_pct.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(float(v))
    }
    is_pct = any(numeric[d] > 1.5 for d in VBENCH_CORE_7_DIMS if d in numeric)
    d01 = {k: (v / 100.0 if is_pct else v) for k, v in numeric.items()}
    out: Dict[str, float] = {}
    if all(d in d01 for d in VBENCH_CORE_7_DIMS):
        num = sum(norm_vbench_dim(d, d01[d]) * VBENCH_WEIGHTS[d] for d in VBENCH_CORE_7_DIMS)
        den = sum(VBENCH_WEIGHTS[d] for d in VBENCH_CORE_7_DIMS)
        out["Official_Q7 (%)"] = (num / den) * 100.0
    if all(d in d01 for d in VBENCH_Q5_DIMS):
        out["LongLive_Q5 (%)"] = (sum(norm_vbench_dim(d, d01[d]) for d in VBENCH_Q5_DIMS) / 5.0) * 100.0
    if all(d in d01 for d in VBENCH_AF_Q6_DIMS):
        num = sum(norm_vbench_dim(d, d01[d]) * VBENCH_WEIGHTS[d] for d in VBENCH_AF_Q6_DIMS)
        den = sum(VBENCH_WEIGHTS[d] for d in VBENCH_AF_Q6_DIMS)
        out["AF_Q6 (%)"] = (num / den) * 100.0
    if all(d in d01 for d in VBENCH_NONDYN_6_DIMS):
        out["NonDyn_6Mean (%)"] = sum(d01[d] * 100.0 for d in VBENCH_NONDYN_6_DIMS) / 6.0
    # Interactive_Total_Avg (%): exact 9-metric interactive mean (7 VBench dims + Transition_Smoothness + CLIP)
    trans_key = "Transition_Smoothness (%)" if "Transition_Smoothness (%)" in numeric else ("transition_smoothness" if "transition_smoothness" in numeric else None)
    clip_key = next((k for k in ("CLIP_Align_ViTL14 (%)", "CLIP_ViTB32_Compat (%)", "prompt_adherence_clip") if k in numeric), None)
    if all(d in d01 for d in VBENCH_CORE_7_DIMS) and trans_key is not None and clip_key is not None:
        nine_vals = [d01[d] * 100.0 for d in VBENCH_CORE_7_DIMS] + [numeric[trans_key], numeric[clip_key]]
        out["Interactive_Total_Avg (%)"] = sum(nine_vals) / 9.0
    if all(d in d01 for d in VBENCH_CORE_7_DIMS) and trans_key is not None and "CLIP_ViTB32_Compat (%)" in numeric:
        nine_b32 = [d01[d] * 100.0 for d in VBENCH_CORE_7_DIMS] + [numeric[trans_key], numeric["CLIP_ViTB32_Compat (%)"]]
        out["Interactive_Total_Avg_B32 (%)"] = sum(nine_b32) / 9.0
    return out


def aggregate_numeric_rows(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute mean across all numeric keys present in per-video metric dictionaries."""
    if not rows:
        return {}
    keys = [k for k in rows[0].keys() if isinstance(rows[0][k], (int, float)) and not isinstance(rows[0][k], bool)]
    summary: Dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and isinstance(r[k], (int, float)) and not math.isnan(float(r[k]))]
        if vals:
            summary[k] = round(float(np.mean(vals)), 4)
    return summary


def save_results_bundle(
    out_dir: Path,
    tag: str,
    rows: List[Dict[str, Any]],
    summary: Dict[str, Any],
    logger: logging.Logger,
) -> Tuple[Path, Path]:
    """Write per-video CSV and aggregate JSON atomically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{tag}_per_video.csv"
    json_path = out_dir / f"{tag}_summary.json"

    if rows:
        fieldnames: List[str] = []
        for r in rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        tmp_csv = csv_path.with_suffix(".csv.tmp")
        with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        os.replace(tmp_csv, csv_path)

    tmp_json = json_path.with_suffix(".json.tmp")
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    os.replace(tmp_json, json_path)

    logger.info("SAVED per-video CSV -> %s", csv_path)
    logger.info("SAVED summary JSON  -> %s", json_path)
    return csv_path, json_path
