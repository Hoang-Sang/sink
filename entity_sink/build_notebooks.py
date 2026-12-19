"""Deterministic generator for lightweight GitHub-clone notebooks (Kaggle, Colab, Molab)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
NB_DIR = PKG_DIR / "notebooks"

OUT_KAGGLE = NB_DIR / "kaggle_5samples.ipynb"
OUT_COLAB = NB_DIR / "colab_5samples.ipynb"
OUT_MOLAB = NB_DIR / "molab_5samples.ipynb"


def _to_source_lines(code_str: str) -> list[str]:
    lines = code_str.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1][:-1]
    return lines


def _write_nb(out_path: Path, md_lines: list[str], code_sources: list[str], colab_gpu: str = "T4") -> Path:
    for idx, src in enumerate(code_sources):
        ast.parse(src, filename=f"{out_path.name}:cell_{idx}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": md_lines}]
        + [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": _to_source_lines(src),
            }
            for src in code_sources
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": colab_gpu, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


_REPO_HELPER_CODE = '''
def _is_valid_repo_dir(path: str) -> bool:
    return bool(
        path
        and os.path.exists(os.path.join(path, "configs", "interactive_inference.yaml"))
        and os.path.exists(os.path.join(path, "entity_sink", "__init__.py"))
    )


def _sync_or_locate_repo(github_url: str, target_dir: str, branch: str = "main", extra_candidates=()) -> str:
    if github_url:
        if os.path.exists(os.path.join(target_dir, ".git")):
            print(f"[Setup] Hard-syncing repo to latest origin/{branch} ({github_url})...")
            subprocess.check_call(["git", "-C", target_dir, "remote", "set-url", "origin", github_url])
            subprocess.check_call(["git", "-C", target_dir, "fetch", "origin", branch])
            subprocess.check_call(["git", "-C", target_dir, "checkout", "-B", branch, f"origin/{branch}"])
            subprocess.check_call(["git", "-C", target_dir, "reset", "--hard", f"origin/{branch}"])
        else:
            _saved_ckpt = None
            _ckpt_dir = os.path.join(target_dir, "ckpt")
            if os.path.isdir(_ckpt_dir) and not os.path.islink(_ckpt_dir):
                _saved_ckpt = target_dir + "_ckpt_backup"
                if os.path.exists(_saved_ckpt):
                    shutil.rmtree(_saved_ckpt, ignore_errors=True)
                shutil.move(_ckpt_dir, _saved_ckpt)
            if os.path.exists(target_dir):
                shutil.rmtree(target_dir, ignore_errors=True)
            print(f"[Setup] Cloning latest origin/{branch} from {github_url} -> {target_dir}...")
            subprocess.check_call(["git", "clone", "--branch", branch, github_url, target_dir])
            if _saved_ckpt and os.path.exists(_saved_ckpt):
                shutil.move(_saved_ckpt, _ckpt_dir)

        _head_info = subprocess.check_output(
            ["git", "-C", target_dir, "log", "-1", "--oneline"], text=True
        ).strip()
        print(f"[Synced Latest] {target_dir} @ {_head_info}")
        return target_dir

    for cand in [target_dir, *extra_candidates]:
        if _is_valid_repo_dir(cand):
            print(f"[Reuse] Existing repo found locally at {cand}")
            return cand

    raise RuntimeError(
        "Repository not found! Please push this repo to GitHub and set REPO_GITHUB_URL "
        "at the top of Cell 0 (or upload/attach the repo folder at REPO_ROOT)."
    )
'''


def _shared_shims_cell(header_block: str, output_root_expr: str, is_marimo: bool = False) -> str:
    output_init = (
        ""
        if is_marimo
        else f'''if "OUTPUT_ROOT" not in globals():
    OUTPUT_ROOT = {output_root_expr}
os.makedirs(OUTPUT_ROOT, exist_ok=True)
'''
    )
    wan_lookup = (
        "_shared_wan = WAN_MODEL_DIR"
        if is_marimo
        else '_shared_wan = globals().get("WAN_MODEL_DIR", os.path.join(CODE_ROOT, "wan_models", "Wan2.1-T2V-1.3B"))'
    )
    return header_block + f'''
# ============================================================================
# Cell 1: Configure Paths, Video Reader / Tensor Shims & Dtype-Safe SDPA Fallback
import torch
import numpy as np
from omegaconf import OmegaConf

{output_init}
if not hasattr(torch.Tensor, "asnumpy"):
    torch.Tensor.asnumpy = lambda self: self.detach().cpu().numpy()

if "decord" not in sys.modules or getattr(sys.modules["decord"], "VideoReader", object) is object:
    try:
        import decord as _decord_mod
        _ = _decord_mod.VideoReader
    except Exception:
        class _PyAVVideoReader:
            def __init__(self, uri, ctx=None, width=-1, height=-1, num_threads=0, fault_tol=-1):
                import imageio.v3 as _iio
                _arr = _iio.imread(uri, plugin="pyav")
                _t = torch.from_numpy(_arr)
                if width > 0 and height > 0 and (_t.shape[2] != width or _t.shape[1] != height):
                    _t = torch.nn.functional.interpolate(
                        _t.permute(0, 3, 1, 2).float(), size=(height, width), mode="bilinear", align_corners=False
                    ).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
                self._frames = _t
                self._fps = 16.0
            def __len__(self):
                return int(self._frames.shape[0])
            def __getitem__(self, idx):
                return self._frames[idx]
            def get_batch(self, indices):
                _idx = indices.long().tolist() if isinstance(indices, torch.Tensor) else [int(_i) for _i in indices]
                return self._frames[_idx]
            def get_avg_fps(self):
                return float(self._fps)
            def seek(self, pos):
                pass
        _decord = types.ModuleType("decord")
        _decord.VideoReader = _PyAVVideoReader
        _decord.cpu = lambda *a, **kw: None
        _decord.gpu = lambda *a, **kw: None
        _decord.bridge = types.SimpleNamespace(set_bridge=lambda *a, **kw: None)
        sys.modules["decord"] = _decord

try:
    import torchvision.io as _tvio
    if not hasattr(_tvio, "write_video"):
        _tvio.write_video = lambda *a, **kw: None
except Exception:
    pass

# Link Wan2.1-T2V-1.3B into REPO_ROOT/wan_models/Wan2.1-T2V-1.3B cleanly
{wan_lookup}
_repo_wan_parent = os.path.join(REPO_ROOT, "wan_models")
_repo_wan_target = os.path.join(_repo_wan_parent, "Wan2.1-T2V-1.3B")
if os.path.isdir(_shared_wan) and not os.path.exists(_repo_wan_target):
    os.makedirs(_repo_wan_parent, exist_ok=True)
    try:
        os.symlink(_shared_wan, _repo_wan_target)
    except Exception:
        pass

for _mod_name in list(sys.modules.keys()):
    if _mod_name.split(".")[0] in ("pipeline", "utils", "wan", "model", "demo_utils", "entity_sink"):
        sys.modules.pop(_mod_name, None)

if REPO_ROOT in sys.path:
    sys.path.remove(REPO_ROOT)
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

WORKSPACE_READY = (
    os.path.exists(os.path.join(REPO_ROOT, "configs", "interactive_inference.yaml"))
    and os.path.exists(os.path.join(REPO_ROOT, "entity_sink", "__init__.py"))
)
print(f"CODE_ROOT    : {{CODE_ROOT}}")
print(f"REPO_ROOT    : {{REPO_ROOT}}")
print(f"OUTPUT_ROOT  : {{OUTPUT_ROOT}}")
print(f"Workspace OK : {{WORKSPACE_READY}}")
print(f"CUDA ready   : {{torch.cuda.is_available()}}")

try:
    from entity_sink.loader import install_sdpa_dtype_safe_fallback as _install_sdpa_fallback
    if _install_sdpa_fallback():
        print("[INFO] flash_attn_varlen_func not available -> installed dtype-safe PyTorch SDPA fallback")
except Exception as _e:
    print(f"[WARN] SDPA fallback check: {{_e}}")

try:
    import utils.dataset as _udataset
    if not hasattr(_udataset, "MultiTextDataset"):
        from torch.utils.data import Dataset as _TorchDataset
        class _MultiTextDataset(_TorchDataset):
            def __init__(self, jsonl_path: str, field: str = "prompts", cache_dir=None):
                with open(jsonl_path, "r", encoding="utf-8") as _f:
                    self.ds = [json.loads(_l) for _l in _f if _l.strip()]
                self.field = field
            def __len__(self):
                return len(self.ds)
            def __getitem__(self, idx: int):
                _ex = self.ds[idx]
                _plist = _ex.get(self.field) or _ex.get("prompts_list") or _ex.get("prompt")
                return {{
                    "idx": idx,
                    "prompts_list": list(_plist),
                    "seed": _ex["seed"] if _ex.get("seed", None) is not None else -1,
                    "num": _ex["num"] if _ex.get("num", None) is not None else -1,
                }}
        _udataset.MultiTextDataset = _MultiTextDataset
except Exception as _e_ds:
    print(f"[WARN] MultiTextDataset shim check: {{_e_ds}}")
'''


def _shared_pipeline_load_cell(platform: str) -> str:
    sidebar_hook = ""
    if platform == "molab":
        sidebar_hook = '''
def find_molab_sandbox_dir():
    _sdir = os.environ.get("PWD")
    if _sdir and os.path.exists(os.path.join(_sdir, "notebook.py")):
        return _sdir
    for _rs in [os.path.expanduser("~"), "/root", "/home", "/app", "/workspace", "/tmp"]:
        if _rs and os.path.exists(_rs):
            for _dp, _dn, _fn in os.walk(_rs):
                if "notebook.py" in _fn and "pyproject.toml" in _fn:
                    return _dp
    return None
'''
    copy_sidebar_call = '''
    try:
        _sandbox_dir = find_molab_sandbox_dir()
        if _sandbox_dir and os.path.exists(_sandbox_dir):
            _sidebar_path = os.path.join(_sandbox_dir, os.path.basename(path))
            if os.path.abspath(path) != os.path.abspath(_sidebar_path):
                shutil.copy2(path, _sidebar_path)
                print(f"[Molab FILES Sidebar] Video copied to sidebar: {_sidebar_path}")
    except Exception:
        pass
''' if platform == "molab" else ""

    dtype_expr = (
        "torch.bfloat16"
        if platform == "molab"
        else "(torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)"
    )

    return f'''# ============================================================================
# Cell 2: Load Anchor-Forcing Weights & Attach Elastic Entity Sink (Skip Baseline)
import importlib as _importlib
from einops import rearrange

if not WORKSPACE_READY or not torch.cuda.is_available():
    raise RuntimeError("Please ensure Cell 1 succeeded and NVIDIA GPU is enabled!")

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)
_importlib.invalidate_caches()

from utils.memory import get_cuda_free_memory_gb
from utils.misc import set_seed
from entity_sink import (
    EntitySinkConfig,
    EntitySinkRunner,
    load_anchor_forcing_pipeline,
    save_video_mp4_safe,
)
{sidebar_hook}
def save_video_mp4(path: str, frames_thwc, fps: int = 16):
    save_video_mp4_safe(path, frames_thwc, fps=fps)
{copy_sidebar_call}
CONFIG_PATH = os.path.join(REPO_ROOT, "configs", "interactive_inference.yaml")
config = OmegaConf.load(CONFIG_PATH)

def _find_ckpt(candidates):
    for _p in candidates:
        if _p and os.path.exists(_p):
            return _p
    return None

_base_found = _find_ckpt([
    FOUND_AF_BASE,
    os.path.join(REPO_ROOT, "ckpt", "base.pt"),
    os.path.join(REPO_ROOT, "ckpt", "longlive_base.pt"),
    os.path.join(CODE_ROOT, "Anchor-Forcing", "ckpt", "base.pt"),
    os.path.join(CODE_ROOT, "Anchor-Forcing", "ckpt", "longlive_base.pt"),
])
_lora_found = _find_ckpt([
    FOUND_AF_LORA,
    os.path.join(REPO_ROOT, "ckpt", "final.pt"),
    os.path.join(REPO_ROOT, "ckpt", "lora.pt"),
    os.path.join(CODE_ROOT, "Anchor-Forcing", "ckpt", "final.pt"),
    os.path.join(CODE_ROOT, "Anchor-Forcing", "ckpt", "lora.pt"),
])
if _base_found:
    config.generator_ckpt = _base_found
if _lora_found:
    config.lora_ckpt = _lora_found

# Guard peft against incompatible preinstalled torchao (e.g. Kaggle torchao==0.10.0 vs peft>=0.16 check)
try:
    import peft.import_utils as _piu_ao
    _orig_ao_fn = getattr(_piu_ao, "is_torchao_available", None)
    if callable(_orig_ao_fn):
        def _safe_ao_fn():
            try:
                return bool(_orig_ao_fn())
            except Exception:
                return False
        _piu_ao.is_torchao_available = _safe_ao_fn
        for _mn_ao in ("peft.tuners.lora.torchao", "peft.tuners.lora.model", "peft.tuners.lora.config", "peft.tuners.tuners_utils", "peft.mapping_func"):
            try:
                _m_ao = _importlib.import_module(_mn_ao)
                if hasattr(_m_ao, "is_torchao_available"):
                    setattr(_m_ao, "is_torchao_available", _safe_ao_fn)
                if hasattr(_m_ao, "dispatch_torchao") and hasattr(_m_ao.dispatch_torchao, "__globals__"):
                    _m_ao.dispatch_torchao.__globals__["is_torchao_available"] = _safe_ao_fn
            except Exception:
                pass
except Exception:
    pass

torch.cuda.set_device(0)
device = torch.device("cuda:0")
MODEL_DTYPE = {dtype_expr}
TOTAL_VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
low_memory = (TOTAL_VRAM_GB < 40.0) or (get_cuda_free_memory_gb(device) < 40.0)
print(f"[GPU] {{torch.cuda.get_device_name(0)}} | VRAM={{TOTAL_VRAM_GB:.1f}} GB | capability={{torch.cuda.get_device_capability(0)}} | dtype={{MODEL_DTYPE}} | low_memory={{low_memory}}")
set_seed(config.seed)
torch.set_grad_enabled(False)

pipeline = load_anchor_forcing_pipeline(
    config=config,
    device=device,
    af_root=REPO_ROOT,
    model_dtype=MODEL_DTYPE,
)

ENTITY_SINK_CFG = EntitySinkConfig(
    b_ent=1560,
    b_dorm=4680,
    m_min=150,
    m_max=600,
    rope_slot_mode="per_entity",
    replace_prompt_cache=True,
    disable_recache_after_switch=(TOTAL_VRAM_GB < 20.0),
    use_p1_sink_masking=False,
    device_offload_dormant=(TOTAL_VRAM_GB < 24.0),
)
runner = EntitySinkRunner(pipeline, ENTITY_SINK_CFG)
print(
    f"[Ready] EntitySinkRunner attached (baseline static sink & prompt_cache skipped) | "
    f"cpu_t5={{getattr(pipeline.text_encoder, '_keep_on_cpu', False)}} | ckpt={{config.generator_ckpt}}"
)
'''


def _shared_inference_cell() -> str:
    return '''# ============================================================================
# Cell 3: Run First 5 Samples with Entity Sink Only (Baseline Skipped)
import gc as _gc
import time as _time
from utils.dataset import MultiTextDataset as _InteractiveMultiTextDataset
from torch.utils.data import DataLoader as _IntDataLoader, SequentialSampler as _IntSeqSampler

START_IDX = 0
END_IDX = 5
INTERACTIVE_LATENT_FRAMES = 240
INTERACTIVE_SWITCH_INDICES = [40, 80, 120, 160, 200]
INTERACTIVE_DEFAULT_SEED = 6979
INTERACTIVE_MODEL_NAME = "Anchor-Forcing-EntitySink"

_int_candidates = [
    BENCHMARK_JSONL_PATH,
    os.path.join(CODE_ROOT, "benchmark_prompts", "prompts", "bench", "interactive_benchmark.jsonl"),
    os.path.join(REPO_ROOT, "ckpt", "prompts", "bench", "interactive_benchmark.jsonl"),
    os.path.join(REPO_ROOT, "inference", "interactive_case.jsonl"),
]
INTERACTIVE_DATA_PATH = next((_p for _p in _int_candidates if _p and os.path.exists(_p)), None)
if INTERACTIVE_DATA_PATH is None:
    from huggingface_hub import hf_hub_download as _hf_dl_int
    _bdir = os.path.join(CODE_ROOT, "benchmark_prompts")
    os.makedirs(_bdir, exist_ok=True)
    INTERACTIVE_DATA_PATH = _hf_dl_int(
        repo_id="young98/AnchorForcing",
        filename="prompts/bench/interactive_benchmark.jsonl",
        local_dir=_bdir,
    )

interactive_dataset = _InteractiveMultiTextDataset(INTERACTIVE_DATA_PATH)
interactive_dataloader = _IntDataLoader(
    interactive_dataset, batch_size=1, sampler=_IntSeqSampler(interactive_dataset), num_workers=0, drop_last=False
)

INTERACTIVE_VIDEO_DIR = os.path.join(OUTPUT_ROOT, INTERACTIVE_MODEL_NAME, "videos")
os.makedirs(INTERACTIVE_VIDEO_DIR, exist_ok=True)
MANIFEST_PATH = os.path.join(os.path.dirname(INTERACTIVE_VIDEO_DIR), "interactive_manifest.json")
TELEMETRY_PATH = os.path.join(os.path.dirname(INTERACTIVE_VIDEO_DIR), "entity_sink_telemetry.json")

print(f"[{INTERACTIVE_MODEL_NAME}] Source: {INTERACTIVE_DATA_PATH} | Range: [{START_IDX}..{min(len(interactive_dataset), END_IDX)-1}] | Out: {INTERACTIVE_VIDEO_DIR}")

_manifest_records = []
_telemetry_records = []
_t0_all = _time.time()

for _batch_data in interactive_dataloader:
    _s_idx = int(_batch_data["idx"].item()) if hasattr(_batch_data["idx"], "item") else int(_batch_data["idx"])
    if _s_idx < START_IDX:
        continue
    if _s_idx >= END_IDX:
        break

    _prompts_2d = _batch_data["prompts_list"]
    _s_prompts = [_p[0] if isinstance(_p, (list, tuple)) else str(_p) for _p in _prompts_2d]
    _raw_seed = int(_batch_data["seed"].item()) if hasattr(_batch_data["seed"], "item") else int(_batch_data["seed"])
    _s_seed = _raw_seed if _raw_seed > 0 else INTERACTIVE_DEFAULT_SEED

    _short_tag = re.sub(r'[<>:"/\\\\|?*\\s]+', '_', _s_prompts[0]).strip('_.')[:55]
    _v_fname = f"interactive_{_s_idx:03d}_{_short_tag}_seed{_s_seed}.mp4"
    _v_path = os.path.join(INTERACTIVE_VIDEO_DIR, _v_fname)

    _manifest_records.append({
        "index": _s_idx,
        "seed": _s_seed,
        "filename": _v_fname,
        "video_path": _v_path,
        "prompts": _s_prompts,
    })

    if os.path.exists(_v_path) and os.path.getsize(_v_path) > 1024:
        print(f"[Skip Story #{_s_idx:03d}] Already exists: {_v_fname}")
        continue

    _t0_v = _time.time()
    _gc.collect()
    torch.cuda.empty_cache()
    set_seed(_s_seed)
    print(f"\\n--- [Story #{_s_idx:03d}] Seed={_s_seed} | Entity Sink ---")
    for _seg_i, _seg_p in enumerate(_s_prompts):
        print(f"  Seg {_seg_i}: {_seg_p[:85]}...")

    _noise = torch.randn([1, INTERACTIVE_LATENT_FRAMES, 16, 60, 104], device=device, dtype=MODEL_DTYPE)
    _v_tensor, _telem = runner.generate_interactive(
        noise=_noise,
        text_prompts_list=[[_p] for _p in _s_prompts],
        switch_frame_indices=INTERACTIVE_SWITCH_INDICES,
        low_memory=low_memory,
    )

    _v_thwc = (rearrange(_v_tensor, "b t c h w -> b t h w c").cpu() * 255.0)[0].to(torch.uint8)
    save_video_mp4(_v_path, _v_thwc, fps=16)
    if hasattr(pipeline, "vae") and hasattr(pipeline.vae, "model") and hasattr(pipeline.vae.model, "clear_cache"):
        pipeline.vae.model.clear_cache()

    _dt_v = _time.time() - _t0_v
    _telem["index"] = _s_idx
    _telem["filename"] = _v_fname
    _telem["elapsed_sec"] = round(_dt_v, 2)
    _telemetry_records.append(_telem)
    print(f"[Saved #{_s_idx:03d}] {_v_fname} ({_dt_v:.1f}s) | active_kv={_telem['max_active_kv_tokens']}")

with open(MANIFEST_PATH, "w", encoding="utf-8") as _mf:
    json.dump(_manifest_records, _mf, indent=2, ensure_ascii=False)
if _telemetry_records:
    with open(TELEMETRY_PATH, "w", encoding="utf-8") as _tf:
        json.dump(_telemetry_records, _tf, indent=2, ensure_ascii=False)

print(f"\\n[Done] Completed {len(_manifest_records)} videos in {(_time.time() - _t0_all)/60:.1f} min -> {INTERACTIVE_VIDEO_DIR}")
'''


def _shared_benchmark_cell(platform: str) -> str:
    if platform == "molab":
        tail_ui = '''
try:
    _sdir2 = find_molab_sandbox_dir()
    if _sdir2 and os.path.exists(_sdir2):
        for _f_to_copy in [_csv_per_video_out, _csv_summary_out, _csv_compare_out, _json_out, _zip_all_out, MANIFEST_PATH, TELEMETRY_PATH]:
            if _f_to_copy and os.path.exists(_f_to_copy):
                shutil.copy2(_f_to_copy, os.path.join(_sdir2, os.path.basename(_f_to_copy)))
        _sidebar_vids = os.path.join(_sdir2, f"interactive_5_videos_{INTERACTIVE_MODEL_NAME}")
        os.makedirs(_sidebar_vids, exist_ok=True)
        for _vpath in _mp4_files:
            shutil.copy2(_vpath, os.path.join(_sidebar_vids, os.path.basename(_vpath)))
        print(f"[Molab FILES Sidebar] Copied CSVs, JSON, Videos & ZIP -> {_sdir2}")
except Exception as _e_sb:
    print(f"[Molab Sidebar Note] {_e_sb}")

if "marimo" in sys.modules:
    import marimo as _mo
    _cmp_md_rows = "\\n".join([
        f"| `{_cr['dimension']}` | {_cr['baseline']:.2f}% | **{_cr['method']:.2f}%** | `{_cr['delta']:+.2f}%` |"
        for _cr in _comparison_rows
    ])
    _dl_buttons = [
        _mo.download(data=open(_csv_per_video_out, "rb").read(), filename=os.path.basename(_csv_per_video_out), label="1. Download Per-Video CSV"),
        _mo.download(data=open(_zip_all_out, "rb").read(), filename=os.path.basename(_zip_all_out), label=f"2. Download All Videos + Scores (.ZIP, {os.path.getsize(_zip_all_out)/1e6:.1f} MB)"),
        _mo.download(data=open(_csv_compare_out, "rb").read(), filename=os.path.basename(_csv_compare_out), label="3. Download Baseline Comparison CSV"),
        _mo.download(data=open(_json_out, "rb").read(), filename=os.path.basename(_json_out), label="4. Download Full JSON Report"),
    ]
    _indiv_vid_dls = [
        _mo.download(data=open(_vp, "rb").read(), filename=os.path.basename(_vp), label=f"Video {_vi}: {os.path.basename(_vp)[:34]} ({os.path.getsize(_vp)/1e6:.1f} MB)")
        for _vi, _vp in enumerate(_mp4_files)
    ]
    _vbench_widget = _mo.vstack([
        _mo.md(
            f"### Benchmark Report — `{INTERACTIVE_MODEL_NAME}` vs. `Anchor-Forcing` Baseline\\n"
            f"| Dimension | Anchor-Forcing Baseline (5) | {INTERACTIVE_MODEL_NAME} | Delta |\\n| :--- | :---: | :---: | :---: |\\n{_cmp_md_rows}"
        ),
        _mo.hstack(_dl_buttons, wrap=True),
        _mo.accordion({f"Download Individual MP4 Videos ({len(_mp4_files)})": _mo.vstack(_indiv_vid_dls)}),
    ])
else:
    _vbench_widget = _eval_res["summary_payload"]

_vbench_widget
'''
    elif platform == "colab":
        tail_ui = '''
print("\\n[Google Drive Output Paths]")
for _lbl, _fp in [
    ("Videos Folder", INTERACTIVE_VIDEO_DIR),
    ("Per-Video CSV", _csv_per_video_out),
    ("Comparison CSV", _csv_compare_out),
    ("Full JSON", _json_out),
    ("All-in-One ZIP", _zip_all_out),
]:
    if _fp and os.path.exists(_fp):
        print(f"  * {_lbl:<16}: {_fp}")

from IPython.display import Markdown as _IPyMD, display as _ipy_display
_cmp_md_rows = "\\n".join([
    f"| `{_cr['dimension']}` | {_cr['baseline']:.2f}% | **{_cr['method']:.2f}%** | `{_cr['delta']:+.2f}%` |"
    for _cr in _comparison_rows
])
_ipy_display(_IPyMD(
    f"### Benchmark Report — `{INTERACTIVE_MODEL_NAME}` vs. `Anchor-Forcing` Baseline\\n"
    f"| Dimension | Anchor-Forcing Baseline (5) | {INTERACTIVE_MODEL_NAME} | Delta |\\n| :--- | :---: | :---: | :---: |\\n{_cmp_md_rows}"
))

AUTO_DOWNLOAD_IN_BROWSER = False
if AUTO_DOWNLOAD_IN_BROWSER and "google.colab" in sys.modules:
    from google.colab import files as _colab_files
    for _dl_f in [_csv_per_video_out, _csv_compare_out, _zip_all_out]:
        if os.path.exists(_dl_f):
            _colab_files.download(_dl_f)
'''
    else:  # kaggle
        tail_ui = '''
from IPython.display import FileLink as _FileLink, Markdown as _IPyMD, display as _ipy_display

print("\\n[Kaggle Persistent Output Paths (/kaggle/working)]")
for _lbl, _fp in [
    ("Per-Video CSV", _csv_per_video_out),
    ("Baseline Comparison CSV", _csv_compare_out),
    ("Summary CSV", _csv_summary_out),
    ("Full JSON Report", _json_out),
    ("All-in-One ZIP", _zip_all_out),
]:
    if _fp and os.path.exists(_fp):
        print(f"  * {_lbl:<24}: {_fp} ({os.path.getsize(_fp)/1e6:.2f} MB)")

_cmp_md_rows = "\\n".join([
    f"| `{_cr['dimension']}` | {_cr['baseline']:.2f}% | **{_cr['method']:.2f}%** | `{_cr['delta']:+.2f}%` |"
    for _cr in _comparison_rows
])
_ipy_display(_IPyMD(
    f"### Benchmark Report — `{INTERACTIVE_MODEL_NAME}` vs. `Anchor-Forcing` Baseline\\n"
    f"| Dimension | Anchor-Forcing Baseline (5) | {INTERACTIVE_MODEL_NAME} | Delta |\\n| :--- | :---: | :---: | :---: |\\n{_cmp_md_rows}"
))

_kw_root = "/kaggle/working"
if os.path.exists(_kw_root):
    _prev_cwd5 = os.getcwd()
    try:
        os.chdir(_kw_root)
        for _dl_f in [_csv_per_video_out, _csv_compare_out, _json_out, TELEMETRY_PATH, _zip_all_out] + _mp4_files:
            if _dl_f and os.path.exists(_dl_f):
                _rel = os.path.relpath(_dl_f, _kw_root) if os.path.abspath(_dl_f).startswith(_kw_root) else _dl_f
                _ipy_display(_FileLink(_rel))
    finally:
        os.chdir(_prev_cwd5)
'''

    return f'''# ============================================================================
# Cell 5: Full Baseline-Matched 9-Metric Benchmark + Downloads
from entity_sink.evaluate_interactive import evaluate_interactive_directory

try:
    pipeline.generator.to("cpu")
    pipeline.vae.to("cpu")
    torch.cuda.empty_cache()
except Exception:
    pass

_eval_res = evaluate_interactive_directory(
    video_dir=INTERACTIVE_VIDEO_DIR,
    model_name=INTERACTIVE_MODEL_NAME,
    manifest_path=MANIFEST_PATH,
    telemetry_path=TELEMETRY_PATH if os.path.exists(TELEMETRY_PATH) else None,
    data_path=INTERACTIVE_DATA_PATH,
    latent_frames=INTERACTIVE_LATENT_FRAMES,
    switch_frame_indices=INTERACTIVE_SWITCH_INDICES,
    device=device,
    auto_install_vbench=True,
)

_mp4_files = _eval_res["mp4_files"]
_comparison_rows = _eval_res["comparison_rows"]
_json_out = _eval_res["json_out"]
_csv_summary_out = _eval_res["csv_summary_out"]
_csv_per_video_out = _eval_res["csv_per_video_out"]
_csv_compare_out = _eval_res["csv_compare_out"]
_zip_all_out = _eval_res["zip_all_out"]

try:
    pipeline.generator.to(device)
    if TOTAL_VRAM_GB >= 20.0:
        pipeline.vae.to(device)
except Exception:
    pass
''' + tail_ui


def build_kaggle_notebook() -> Path:
    md_lines = [
        "# Anchor-Forcing + Elastic Compositional Entity Sink (Kaggle)\n",
        "- **Always Latest Code (`origin/main`):** Cell 0 always runs `git fetch` + `git reset --hard origin/main` on `https://github.com/Hoang-Sang/sink.git` (preserving downloaded checkpoints).\n",
        "- **Entity Sink Only (Baseline Inference Skipped):** Runs `EntitySinkRunner` only and compares results directly against stored 5-sample `Anchor-Forcing` baseline metrics in Cell 5.\n",
        "- **Storage-Safe Kaggle Layout:** Heavy weights go into `/tmp/kaggle_workspace` (or `/kaggle/input/*`), while 5 MP4 videos, CSVs, JSON, and ZIP outputs are saved directly in `/kaggle/working/outputs_entity_sink_5samples`.",
    ]

    cell_0 = f'''# ============================================================================
# Cell 0: Kaggle Setup (Single GitHub Repo Clone + /tmp Weights + Persistent Outputs)
import os
import sys
import shutil
import subprocess
import json
import re
import types

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["XDG_CACHE_HOME"] = "/tmp/xdg_cache"

IN_KAGGLE = os.path.exists("/kaggle/working")
RUN_ENV_INSTALL = IN_KAGGLE
RUN_MODEL_DOWNLOAD = True

# Pushed GitHub repository containing intact baseline + entity_sink/
REPO_GITHUB_URL = "https://github.com/Hoang-Sang/sink.git"
REPO_BRANCH = "main"

SCRATCH_ROOT = "/tmp/kaggle_workspace" if IN_KAGGLE else (
    r"D:\\paper\\generate_video" if os.path.exists(r"D:\\paper\\generate_video\\code") else "/tmp/kaggle_workspace"
)
CODE_ROOT = os.path.join(SCRATCH_ROOT, "code")
OUTPUT_ROOT = "/kaggle/working/outputs_entity_sink_5samples" if IN_KAGGLE else os.path.join(CODE_ROOT, "outputs_entity_sink_5samples")
os.makedirs(CODE_ROOT, exist_ok=True)
os.makedirs(OUTPUT_ROOT, exist_ok=True)

if RUN_ENV_INSTALL:
    print("[Kaggle Setup] Installing lightweight runtime packages...")
    _pkgs = [
        "omegaconf", "einops", "diffusers", "transformers", "accelerate",
        "peft", "ftfy", "regex", "lmdb", "av",
        "imageio", "imageio-ffmpeg", "huggingface_hub", "easydict", "matplotlib",
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + _pkgs)
    try:
        import importlib.metadata as _ilm_ao
        _ao_ver = _ilm_ao.version("torchao")
        _ao_parts = [int(_x) for _x in re.findall(r"\\d+", _ao_ver)[:2]]
        if len(_ao_parts) >= 2 and (_ao_parts[0], _ao_parts[1]) < (0, 16):
            print(f"[Kaggle Setup] Removing incompatible preinstalled torchao=={{_ao_ver}}...")
            subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
            for _k_ao in [k for k in list(sys.modules.keys()) if k == "torchao" or k.startswith("torchao.")]:
                sys.modules.pop(_k_ao, None)
    except Exception:
        pass
{_REPO_HELPER_CODE}
_kaggle_repo_cands = []
if os.path.exists("/kaggle/input"):
    for _dp, _, _fns in os.walk("/kaggle/input"):
        if "interactive_inference.yaml" in _fns and _dp.endswith("configs"):
            _kaggle_repo_cands.append(os.path.dirname(_dp))

REPO_ROOT = _sync_or_locate_repo(
    REPO_GITHUB_URL,
    os.path.join(CODE_ROOT, "anchor_forcing_entity_sink"),
    branch=REPO_BRANCH,
    extra_candidates=[
        os.getcwd(),
        os.path.dirname(os.getcwd()),
        *_kaggle_repo_cands,
    ],
)

def _search_kaggle_input(filename):
    if not os.path.exists("/kaggle/input"):
        return None
    for _dp, _, _fns in os.walk("/kaggle/input"):
        if filename in _fns:
            return os.path.join(_dp, filename)
    return None

_vae_in = _search_kaggle_input("Wan2.1_VAE.pth")
WAN_MODEL_DIR = os.path.dirname(_vae_in) if _vae_in else os.path.join(CODE_ROOT, "wan_models", "Wan2.1-T2V-1.3B")
FOUND_AF_BASE = _search_kaggle_input("base.pt") or _search_kaggle_input("longlive_base.pt")
FOUND_AF_LORA = _search_kaggle_input("final.pt") or _search_kaggle_input("lora.pt")
BENCHMARK_JSONL_PATH = _search_kaggle_input("interactive_benchmark.jsonl")

if RUN_MODEL_DOWNLOAD:
    from huggingface_hub import snapshot_download as _snapshot_download, hf_hub_download as _hf_hub_download
    if not os.path.exists(os.path.join(WAN_MODEL_DIR, "Wan2.1_VAE.pth")):
        print(f"[Download 1/3] Wan-AI/Wan2.1-T2V-1.3B -> {{WAN_MODEL_DIR}}")
        _snapshot_download(repo_id="Wan-AI/Wan2.1-T2V-1.3B", local_dir=WAN_MODEL_DIR)
    else:
        print(f"[Reuse 1/3] Wan2.1-T2V-1.3B found: {{WAN_MODEL_DIR}}")

    _af_ckpt_dir = os.path.join(REPO_ROOT, "ckpt")
    if not (FOUND_AF_BASE and FOUND_AF_LORA):
        os.makedirs(_af_ckpt_dir, exist_ok=True)
        if not os.path.exists(os.path.join(_af_ckpt_dir, "final.pt")):
            print(f"[Download 2/3] young98/AnchorForcing -> {{_af_ckpt_dir}}")
            _snapshot_download(repo_id="young98/AnchorForcing", local_dir=_af_ckpt_dir)
        FOUND_AF_BASE = FOUND_AF_BASE or (os.path.join(_af_ckpt_dir, "base.pt") if os.path.exists(os.path.join(_af_ckpt_dir, "base.pt")) else None)
        FOUND_AF_LORA = FOUND_AF_LORA or (os.path.join(_af_ckpt_dir, "final.pt") if os.path.exists(os.path.join(_af_ckpt_dir, "final.pt")) else None)
    else:
        print(f"[Reuse 2/3] AnchorForcing checkpoints found: base={{FOUND_AF_BASE}}, lora={{FOUND_AF_LORA}}")

    if BENCHMARK_JSONL_PATH is None:
        _bdir = os.path.join(CODE_ROOT, "benchmark_prompts")
        os.makedirs(_bdir, exist_ok=True)
        BENCHMARK_JSONL_PATH = _hf_hub_download(
            repo_id="young98/AnchorForcing", filename="prompts/bench/interactive_benchmark.jsonl", local_dir=_bdir
        )
    else:
        print(f"[Reuse 3/3] Benchmark JSONL found: {{BENCHMARK_JSONL_PATH}}")

print(f"[Ready] Kaggle workspace ready! Repo={{REPO_ROOT}} | Outputs={{OUTPUT_ROOT}}")
'''

    kaggle_header = '''import os, sys, shutil, subprocess, json, re, types
if "CODE_ROOT" not in globals():
    _SCRATCH = "/tmp/kaggle_workspace" if os.path.exists("/kaggle/working") else (r"D:\\paper\\generate_video" if os.path.exists(r"D:\\paper\\generate_video\\code") else "/tmp/kaggle_workspace")
    CODE_ROOT = os.path.join(_SCRATCH, "code")
if "REPO_ROOT" not in globals():
    REPO_ROOT = os.path.join(CODE_ROOT, "anchor_forcing_entity_sink")
'''
    cell_1 = _shared_shims_cell(
        kaggle_header,
        '"/kaggle/working/outputs_entity_sink_5samples" if os.path.exists("/kaggle/working") else os.path.join(CODE_ROOT, "outputs_entity_sink_5samples")',
    )
    cell_2 = _shared_pipeline_load_cell("kaggle")
    cell_3 = _shared_inference_cell()

    cell_4 = '''# ============================================================================
# Cell 4: Preview Generated 60s Videos Inline in Kaggle & FileLink Downloads
from IPython.display import FileLink as _FileLink, Video as _IPyVideo, display as _ipy_display

_avail_mp4s = sorted([os.path.join(INTERACTIVE_VIDEO_DIR, _f) for _f in os.listdir(INTERACTIVE_VIDEO_DIR) if _f.endswith(".mp4")]) if os.path.exists(INTERACTIVE_VIDEO_DIR) else []
if not _avail_mp4s:
    raise FileNotFoundError(f"No generated videos found in {INTERACTIVE_VIDEO_DIR}. Please run Cell 3 first!")

PREVIEW_INDEX = 0
_preview_path = _avail_mp4s[PREVIEW_INDEX % len(_avail_mp4s)]

if os.path.exists(TELEMETRY_PATH):
    with open(TELEMETRY_PATH, "r", encoding="utf-8") as _tf:
        for _r in json.load(_tf):
            print(f"#{_r['index']:03d} | {_r['filename'][:45]} | peak_active_kv={_r['max_active_kv_tokens']} | events={len(_r['events'])}")

print(f"\\n[Kaggle Preview ({PREVIEW_INDEX+1}/{len(_avail_mp4s)})] {_preview_path}")
_ipy_display(_IPyVideo(_preview_path, embed=True, width=720))

_kw_root = "/kaggle/working"
if os.path.exists(_kw_root):
    _prev_cwd4 = os.getcwd()
    try:
        os.chdir(_kw_root)
        print("\\n[Downloadable MP4s in /kaggle/working]:")
        for _vp in _avail_mp4s:
            _rel = os.path.relpath(_vp, _kw_root) if os.path.abspath(_vp).startswith(_kw_root) else _vp
            _ipy_display(_FileLink(_rel))
    finally:
        os.chdir(_prev_cwd4)
'''
    cell_5 = _shared_benchmark_cell("kaggle")
    return _write_nb(OUT_KAGGLE, md_lines, [cell_0, cell_1, cell_2, cell_3, cell_4, cell_5], colab_gpu="T4")


def build_colab_notebook() -> Path:
    md_lines = [
        "# Anchor-Forcing + Elastic Compositional Entity Sink (Google Colab)\n",
        "- **Always Latest Code (`origin/main`):** Cell 0 always runs `git fetch` + `git reset --hard origin/main` on `https://github.com/Hoang-Sang/sink.git` (preserving Drive checkpoints).\n",
        "- **Entity Sink Only (Baseline Inference Skipped):** Runs `EntitySinkRunner` only and compares results directly against stored 5-sample `Anchor-Forcing` baseline metrics in Cell 5.\n",
        "- **Reuses Existing Drive Checkpoints:** Automatically reuses `code/wan_models/Wan2.1-T2V-1.3B`, `code/Anchor-Forcing/ckpt/{base,final}.pt`, and `code/benchmark_prompts/.../interactive_benchmark.jsonl` with zero redundant downloads.",
    ]

    cell_0 = f'''# ============================================================================
# Cell 0: Mount Google Drive, Clone Single Repo & Reuse Existing Checkpoints
import os
import sys
import shutil
import subprocess
import json
import re
import types

IN_COLAB = "google.colab" in sys.modules
RUN_ENV_INSTALL = IN_COLAB
RUN_MODEL_DOWNLOAD = True

# Pushed GitHub repository containing intact baseline + entity_sink/
REPO_GITHUB_URL = "https://github.com/Hoang-Sang/sink.git"
REPO_BRANCH = "main"

PROJECT_ROOT = (
    "/content/drive/MyDrive/NCKH/generate_video"
    if IN_COLAB
    else (r"D:\\paper\\generate_video" if os.path.exists(r"D:\\paper\\generate_video\\code") else "/tmp/colab_workspace/generate_video")
)
if IN_COLAB:
    from google.colab import drive as _colab_drive
    if not os.path.exists("/content/drive/MyDrive"):
        _colab_drive.mount("/content/drive")
    print(f"[Colab Setup] Google Drive mounted -> {{PROJECT_ROOT}}")
else:
    os.makedirs(PROJECT_ROOT, exist_ok=True)

CODE_ROOT = os.path.join(PROJECT_ROOT, "code")
OUTPUT_ROOT = os.path.join(CODE_ROOT, "outputs_entity_sink_5samples")
os.makedirs(CODE_ROOT, exist_ok=True)
os.makedirs(OUTPUT_ROOT, exist_ok=True)

if RUN_ENV_INSTALL:
    print("[Setup] Installing missing runtime packages...")
    _pkgs = [
        "omegaconf", "einops", "diffusers", "transformers", "accelerate",
        "peft", "ftfy", "regex", "datasets", "lmdb", "av",
        "imageio", "imageio-ffmpeg", "huggingface_hub", "easydict", "matplotlib",
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + _pkgs)
{_REPO_HELPER_CODE}
REPO_ROOT = _sync_or_locate_repo(
    REPO_GITHUB_URL,
    os.path.join(CODE_ROOT, "anchor_forcing_entity_sink"),
    branch=REPO_BRANCH,
    extra_candidates=[os.getcwd(), os.path.dirname(os.getcwd())],
)

_wan_candidates = [
    os.path.join(CODE_ROOT, "wan_models", "Wan2.1-T2V-1.3B"),
    os.path.join(CODE_ROOT, "Anchor-Forcing", "wan_models", "Wan2.1-T2V-1.3B"),
    os.path.join(REPO_ROOT, "wan_models", "Wan2.1-T2V-1.3B"),
]
WAN_MODEL_DIR = next((_d for _d in _wan_candidates if os.path.exists(os.path.join(_d, "Wan2.1_VAE.pth"))), _wan_candidates[0])

_base_candidates = [
    os.path.join(CODE_ROOT, "Anchor-Forcing", "ckpt", "base.pt"),
    os.path.join(CODE_ROOT, "Anchor-Forcing", "ckpt", "longlive_base.pt"),
    os.path.join(REPO_ROOT, "ckpt", "base.pt"),
    os.path.join(CODE_ROOT, "LongLive", "LongLive1.0", "longlive_models", "models", "longlive_base.pt"),
]
_lora_candidates = [
    os.path.join(CODE_ROOT, "Anchor-Forcing", "ckpt", "final.pt"),
    os.path.join(CODE_ROOT, "Anchor-Forcing", "ckpt", "lora.pt"),
    os.path.join(REPO_ROOT, "ckpt", "final.pt"),
]
FOUND_AF_BASE = next((_p for _p in _base_candidates if os.path.exists(_p)), None)
FOUND_AF_LORA = next((_p for _p in _lora_candidates if os.path.exists(_p)), None)

_bench_candidates = [
    os.path.join(CODE_ROOT, "benchmark_prompts", "prompts", "bench", "interactive_benchmark.jsonl"),
    os.path.join(CODE_ROOT, "Anchor-Forcing", "ckpt", "prompts", "bench", "interactive_benchmark.jsonl"),
    os.path.join(REPO_ROOT, "ckpt", "prompts", "bench", "interactive_benchmark.jsonl"),
]
BENCHMARK_JSONL_PATH = next((_p for _p in _bench_candidates if os.path.exists(_p)), None)

if RUN_MODEL_DOWNLOAD:
    from huggingface_hub import snapshot_download as _snapshot_download, hf_hub_download as _hf_hub_download
    if not os.path.exists(os.path.join(WAN_MODEL_DIR, "Wan2.1_VAE.pth")):
        print(f"[Download 1/3] Wan2.1-T2V-1.3B -> {{WAN_MODEL_DIR}}")
        _snapshot_download(repo_id="Wan-AI/Wan2.1-T2V-1.3B", local_dir=WAN_MODEL_DIR)
    else:
        print(f"[Reuse 1/3] Wan2.1-T2V-1.3B found on Drive: {{WAN_MODEL_DIR}}")

    if not (FOUND_AF_BASE and FOUND_AF_LORA):
        _af_ckpt_dir = os.path.join(REPO_ROOT, "ckpt")
        os.makedirs(_af_ckpt_dir, exist_ok=True)
        print(f"[Download 2/3] young98/AnchorForcing -> {{_af_ckpt_dir}}")
        _snapshot_download(repo_id="young98/AnchorForcing", local_dir=_af_ckpt_dir)
        FOUND_AF_BASE = next((_p for _p in _base_candidates if os.path.exists(_p)), None)
        FOUND_AF_LORA = next((_p for _p in _lora_candidates if os.path.exists(_p)), None)
    else:
        print(f"[Reuse 2/3] Checkpoints found on Drive: base={{FOUND_AF_BASE}}, lora={{FOUND_AF_LORA}}")

    if BENCHMARK_JSONL_PATH is None:
        _bdir = os.path.join(CODE_ROOT, "benchmark_prompts")
        os.makedirs(_bdir, exist_ok=True)
        BENCHMARK_JSONL_PATH = _hf_hub_download(
            repo_id="young98/AnchorForcing", filename="prompts/bench/interactive_benchmark.jsonl", local_dir=_bdir
        )
    else:
        print(f"[Reuse 3/3] Benchmark JSONL found on Drive: {{BENCHMARK_JSONL_PATH}}")

print(f"[Ready] Colab workspace ready! Repo={{REPO_ROOT}}")
'''

    colab_header = '''import os, sys, shutil, subprocess, json, re, types
if "CODE_ROOT" not in globals():
    _IN_COLAB = "google.colab" in sys.modules
    if _IN_COLAB and not os.path.exists("/content/drive/MyDrive"):
        from google.colab import drive as _d
        _d.mount("/content/drive")
    _PROJ = "/content/drive/MyDrive/NCKH/generate_video" if _IN_COLAB else (r"D:\\paper\\generate_video" if os.path.exists(r"D:\\paper\\generate_video\\code") else "/tmp/colab_workspace/generate_video")
    CODE_ROOT = os.path.join(_PROJ, "code")
if "REPO_ROOT" not in globals():
    REPO_ROOT = os.path.join(CODE_ROOT, "anchor_forcing_entity_sink")
'''
    cell_1 = _shared_shims_cell(colab_header, 'os.path.join(CODE_ROOT, "outputs_entity_sink_5samples")')
    cell_2 = _shared_pipeline_load_cell("colab")
    cell_3 = _shared_inference_cell()

    cell_4 = '''# ============================================================================
# Cell 4: Preview Generated 60s Videos Inline in Colab & Optional Browser Download
from IPython.display import Video as _IPyVideo, display as _ipy_display

_avail_mp4s = sorted([os.path.join(INTERACTIVE_VIDEO_DIR, _f) for _f in os.listdir(INTERACTIVE_VIDEO_DIR) if _f.endswith(".mp4")]) if os.path.exists(INTERACTIVE_VIDEO_DIR) else []
if not _avail_mp4s:
    raise FileNotFoundError(f"No generated videos found in {INTERACTIVE_VIDEO_DIR}. Please run Cell 3 first!")

PREVIEW_INDEX = 0
_preview_path = _avail_mp4s[PREVIEW_INDEX % len(_avail_mp4s)]

if os.path.exists(TELEMETRY_PATH):
    with open(TELEMETRY_PATH, "r", encoding="utf-8") as _tf:
        for _r in json.load(_tf):
            print(f"#{_r['index']:03d} | {_r['filename'][:45]} | peak_active_kv={_r['max_active_kv_tokens']} | events={len(_r['events'])}")

print(f"\\n[Colab Preview ({PREVIEW_INDEX+1}/{len(_avail_mp4s)})] {_preview_path}")
_ipy_display(_IPyVideo(_preview_path, embed=True, width=720))

DOWNLOAD_PREVIEW_TO_LOCAL = False
if DOWNLOAD_PREVIEW_TO_LOCAL and "google.colab" in sys.modules:
    from google.colab import files as _colab_files
    _colab_files.download(_preview_path)
'''
    cell_5 = _shared_benchmark_cell("colab")
    return _write_nb(OUT_COLAB, md_lines, [cell_0, cell_1, cell_2, cell_3, cell_4, cell_5], colab_gpu="A100")


def build_molab_notebook() -> Path:
    md_lines = [
        "# Anchor-Forcing + Elastic Compositional Entity Sink (Molab)\n",
        "- **Always Latest Code (`origin/main`):** Cell 0 always runs `git fetch` + `git reset --hard origin/main` on `https://github.com/Hoang-Sang/sink.git` (preserving downloaded checkpoints).\n",
        "- **Entity Sink Only (Baseline Inference Skipped):** Runs `EntitySinkRunner` only and compares results directly against stored 5-sample `Anchor-Forcing` baseline metrics in Cell 5.\n",
        "- **Molab FILES Sidebar + Downloads:** Automatically copies videos, CSVs, JSON reports, and ZIP archive to the Molab FILES sidebar and exposes interactive Marimo download buttons.",
    ]

    cell_0 = f'''# ============================================================================
# Cell 0: Molab Setup (Single GitHub Repo Clone + Weights Download)
import os
import sys
import shutil
import subprocess
import json
import re
import types

IN_COLAB = "google.colab" in sys.modules
IN_MOLAB = ("marimo" in sys.modules) and (not IN_COLAB) and (os.name != "nt")
RUN_ENV_INSTALL = IN_COLAB or IN_MOLAB
RUN_MODEL_DOWNLOAD = True

# Pushed GitHub repository containing intact baseline + entity_sink/
REPO_GITHUB_URL = "https://github.com/Hoang-Sang/sink.git"
REPO_BRANCH = "main"

PROJECT_ROOT = (
    "/content/drive/MyDrive/NCKH/generate_video"
    if IN_COLAB
    else (r"D:\\paper\\generate_video" if os.path.exists(r"D:\\paper\\generate_video\\code") else "/tmp/molab_workspace/generate_video")
)
os.makedirs(PROJECT_ROOT, exist_ok=True)
CODE_ROOT = os.path.join(PROJECT_ROOT, "code")
OUTPUT_ROOT = os.path.join(CODE_ROOT, "outputs_entity_sink_5samples")
os.makedirs(CODE_ROOT, exist_ok=True)
os.makedirs(OUTPUT_ROOT, exist_ok=True)

if RUN_ENV_INSTALL:
    print("[Molab Setup] Installing runtime packages...")
    _pkgs = [
        "torch", "torchvision", "omegaconf", "einops", "diffusers",
        "transformers", "accelerate", "peft", "ftfy", "regex",
        "datasets", "lmdb", "av", "imageio", "imageio-ffmpeg",
        "huggingface_hub", "easydict", "matplotlib",
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + _pkgs)
{_REPO_HELPER_CODE}
REPO_ROOT = _sync_or_locate_repo(
    REPO_GITHUB_URL,
    os.path.join(CODE_ROOT, "anchor_forcing_entity_sink"),
    branch=REPO_BRANCH,
    extra_candidates=[os.getcwd(), os.path.dirname(os.getcwd())],
)

WAN_MODEL_DIR = os.path.join(CODE_ROOT, "wan_models", "Wan2.1-T2V-1.3B")
_af_ckpt_dir = os.path.join(REPO_ROOT, "ckpt")
_bdir = os.path.join(CODE_ROOT, "benchmark_prompts")

if RUN_MODEL_DOWNLOAD:
    from huggingface_hub import snapshot_download as _snapshot_download, hf_hub_download as _hf_hub_download
    if not os.path.exists(os.path.join(WAN_MODEL_DIR, "Wan2.1_VAE.pth")):
        print(f"[Download 1/3] Wan-AI/Wan2.1-T2V-1.3B -> {{WAN_MODEL_DIR}}")
        _snapshot_download(repo_id="Wan-AI/Wan2.1-T2V-1.3B", local_dir=WAN_MODEL_DIR)
    else:
        print(f"[Skip 1/3] Wan2.1-T2V-1.3B already exists at {{WAN_MODEL_DIR}}")

    os.makedirs(_af_ckpt_dir, exist_ok=True)
    if not os.path.exists(os.path.join(_af_ckpt_dir, "final.pt")):
        print(f"[Download 2/3] young98/AnchorForcing -> {{_af_ckpt_dir}}")
        _snapshot_download(repo_id="young98/AnchorForcing", local_dir=_af_ckpt_dir)

    os.makedirs(_bdir, exist_ok=True)
    if not os.path.exists(os.path.join(_bdir, "prompts", "bench", "interactive_benchmark.jsonl")):
        _hf_hub_download(
            repo_id="young98/AnchorForcing", filename="prompts/bench/interactive_benchmark.jsonl", local_dir=_bdir
        )

FOUND_AF_BASE = os.path.join(_af_ckpt_dir, "base.pt") if os.path.exists(os.path.join(_af_ckpt_dir, "base.pt")) else None
FOUND_AF_LORA = os.path.join(_af_ckpt_dir, "final.pt") if os.path.exists(os.path.join(_af_ckpt_dir, "final.pt")) else None
BENCHMARK_JSONL_PATH = os.path.join(_bdir, "prompts", "bench", "interactive_benchmark.jsonl")

print(f"[Ready] Molab workspace ready! Repo={{REPO_ROOT}}")
'''

    cell_1 = _shared_shims_cell("", 'os.path.join(CODE_ROOT, "outputs_entity_sink_5samples")', is_marimo=True)
    cell_2 = _shared_pipeline_load_cell("molab")
    cell_3 = _shared_inference_cell()

    cell_4 = '''# ============================================================================
# Cell 4: Preview Generated 60s Video, Telemetry & Individual MP4 Downloads
_avail_mp4s = sorted([os.path.join(INTERACTIVE_VIDEO_DIR, _f) for _f in os.listdir(INTERACTIVE_VIDEO_DIR) if _f.endswith(".mp4")]) if os.path.exists(INTERACTIVE_VIDEO_DIR) else []
if not _avail_mp4s:
    raise FileNotFoundError(f"No generated videos found in {INTERACTIVE_VIDEO_DIR}. Please run Cell 3 first!")

PREVIEW_INDEX = 0
_preview_path = _avail_mp4s[PREVIEW_INDEX % len(_avail_mp4s)]

_telem_summary = ""
if os.path.exists(TELEMETRY_PATH):
    with open(TELEMETRY_PATH, "r", encoding="utf-8") as _tf:
        _tdata = json.load(_tf)
    _telem_summary = "\\n".join([
        f"- **#{_r['index']:03d}** `{_r['filename'][:45]}`: peak active KV = `{_r['max_active_kv_tokens']}`, events = `{len(_r['events'])}`"
        for _r in _tdata
    ])

if "marimo" in sys.modules:
    import marimo as _mo
    with open(_preview_path, "rb") as _vf:
        _vbytes = _vf.read()
    _all_vid_downloads = [
        _mo.download(
            data=open(_vp, "rb").read(),
            filename=os.path.basename(_vp),
            label=f"Video {_vi}: {os.path.basename(_vp)[:34]} ({os.path.getsize(_vp)/1e6:.1f} MB)",
        )
        for _vi, _vp in enumerate(_avail_mp4s)
    ]
    _preview_widget = _mo.vstack([
        _mo.md(f"### Previewing Sample ({PREVIEW_INDEX+1}/{len(_avail_mp4s)}): `{os.path.basename(_preview_path)}` (`{len(_vbytes)/1e6:.2f} MB`)\\n{_telem_summary}"),
        _mo.video(src=_vbytes),
        _mo.download(data=_vbytes, filename=os.path.basename(_preview_path), label=f"Download Previewed Video ({os.path.basename(_preview_path)})"),
        _mo.accordion({f"Download Any Individual Video ({len(_avail_mp4s)} MP4s)": _mo.vstack(_all_vid_downloads)}),
    ])
else:
    from IPython.display import Video as _IPyVideo, display as _ipy_display
    print(_telem_summary)
    _preview_widget = _IPyVideo(_preview_path, embed=True, width=720)
    _ipy_display(_preview_widget)

_preview_widget
'''
    cell_5 = _shared_benchmark_cell("molab")
    return _write_nb(OUT_MOLAB, md_lines, [cell_0, cell_1, cell_2, cell_3, cell_4, cell_5], colab_gpu="A100")


def build_all() -> list[Path]:
    return [
        build_kaggle_notebook(),
        build_colab_notebook(),
        build_molab_notebook(),
    ]


if __name__ == "__main__":
    for p in build_all():
        print(f"Built {p}")
