"""Generate and score the matched Self-Forcing background-stability pilot on MoLab."""

START_IDX = 3                  # Inclusive start story index (0..99)
END_IDX = 4                  # Exclusive end story index (100 => full 100-story benchmark)
SEED = 6979                    # Exact matched seed across all interactive baselines
NUM_LATENT_FRAMES = 240        # 60s @ 16 fps (957 decoded frames)
SWITCH_FRAME_INDICES = [40, 80, 120, 160, 200]
OVERWRITE_EXISTING = False     # False => atomic per-video resume if session reconnects

BACKBONE_TAG = "SelfForcing-DMD-BackgroundPilot"


# Normalized XYXY edit regions on the fixed alley shot for story 003.
# The first prompt's box marks the artist and never guides initial noise.
PILOT_EDIT_BOXES = [
    [[0.34, 0.30, 0.65, 1.00]],
    [[0.39, 0.33, 0.65, 1.00], [0.70, 0.32, 1.00, 1.00]],  # Child enters
    [[0.37, 0.32, 0.98, 1.00]],                             # Paint can handoff
    [[0.37, 0.32, 0.98, 1.00], [0.46, 0.25, 0.72, 0.61]],   # Paint the sun
    [[0.35, 0.32, 0.98, 1.00]],                             # Step back
    [[0.35, 0.29, 0.98, 1.00]],                             # High-five
]



def generate(sink_root, project_root, source_revision):
    """Load the checkpoint, render both arms, and export their traces."""
    import os
    import sys
    import subprocess
    import json
    import types

    IN_COLAB = "google.colab" in sys.modules
    IN_MOLAB = ("marimo" in sys.modules) and (not IN_COLAB) and (os.name != "nt")
    RUN_ENV_INSTALL = IN_COLAB or IN_MOLAB or os.name != "nt"
    RUN_MODEL_DOWNLOAD = True
    INSTALL_FLASH_ATTN = False

    PROJECT_ROOT = os.fspath(project_root)
    SINK_ROOT = os.fspath(sink_root)
    SOURCE_REVISION = source_revision
    CODE_ROOT = os.path.join(PROJECT_ROOT, "code")
    os.makedirs(CODE_ROOT, exist_ok=True)
    print(f"[Setup] Entity Sink Git commit {SOURCE_REVISION} in {SINK_ROOT}")

    if RUN_ENV_INSTALL:
        print("[Setup] Installing required Python packages...")
        _pkgs = [
            "torch", "torchvision", "omegaconf", "einops", "diffusers",
            "transformers", "accelerate", "peft", "ftfy", "regex",
            "datasets", "lmdb", "av", "imageio", "imageio-ffmpeg",
            "huggingface_hub", "easydict", "matplotlib", "opencv-python",
        ]
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + _pkgs)
        if INSTALL_FLASH_ATTN:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "flash-attn", "--no-build-isolation"])
        print("[Setup] Packages installed successfully!")

    # Exercise the exact region module before fetching model weights.
    import runpy as _region_runpy
    import torch as _region_torch

    _region_module = _region_runpy.run_path(os.path.join(SINK_ROOT, "self_forcing_entity_sink", "region_guidance.py"))
    _region_mask = _region_module["background_preservation_mask"]([[0.25, 0.25, 0.75, 0.75]], 12, 16, _region_torch.device("cpu"))
    assert _region_mask.shape == (1, 1, 1, 12, 16)
    assert float(_region_mask[0, 0, 0, 6, 8]) == 0.0
    assert float(_region_mask[0, 0, 0, 0, 0]) == 1.0
    _ref = _region_torch.ones(1, 3, 2, 12, 16)
    _stats = _region_module["background_anchor_statistics"](_ref, _region_mask)
    _fixed = _region_module["stabilize_background_appearance"](_ref + 2, _region_mask, _stats)
    assert float(_fixed[0, 0, 0, 6, 8]) == 3.0
    assert float(_fixed[0, 0, 0, 0, 0]) == 1.0
    print("[Background preflight] Editable region and protected reference verified.")

    SF_ROOT = os.path.join(CODE_ROOT, "Self-Forcing")
    SF_CHECKPOINT_REPO = "gdhe17/Self-Forcing"
    SF_CHECKPOINT_FILE = "checkpoints/self_forcing_dmd.pt"
    SF_CHECKPOINT_PATH = os.path.join(SF_ROOT, SF_CHECKPOINT_FILE)

    if not os.path.isfile(os.path.join(SF_ROOT, "pipeline", "causal_inference.py")):
        print(f"[Setup] Cloning Self-Forcing into {SF_ROOT}...")
        subprocess.check_call([
            "git", "clone", "--depth", "1", "https://github.com/guandeh17/Self-Forcing.git", SF_ROOT,
        ])

    if RUN_MODEL_DOWNLOAD:
        from huggingface_hub import hf_hub_download as _hf_hub_download
        from huggingface_hub import snapshot_download as _snapshot_download
        _wan_dir = os.path.join(CODE_ROOT, "wan_models", "Wan2.1-T2V-1.3B")
        if not os.path.exists(os.path.join(_wan_dir, "Wan2.1_VAE.pth")):
            print("[Download 1/2] Downloading Wan-AI/Wan2.1-T2V-1.3B...")
            _snapshot_download(repo_id="Wan-AI/Wan2.1-T2V-1.3B", local_dir=_wan_dir)
        else:
            print(f"[Skip 1/2] Wan2.1-T2V-1.3B already exists at {_wan_dir}")

        if not os.path.isfile(SF_CHECKPOINT_PATH):
            print(f"[Download 2/2] Downloading {SF_CHECKPOINT_REPO}/{SF_CHECKPOINT_FILE}...")
            _hf_hub_download(repo_id=SF_CHECKPOINT_REPO, filename=SF_CHECKPOINT_FILE, local_dir=SF_ROOT)
        else:
            print(f"[Skip 2/2] Self-Forcing checkpoint already exists at {SF_CHECKPOINT_PATH}")

        _bench_dir = os.path.join(CODE_ROOT, "benchmark_prompts")
        os.makedirs(_bench_dir, exist_ok=True)
        for _bf in ["prompts/bench/interactive_benchmark.jsonl", "prompts/bench/vbench_all_dimension_extended.txt"]:
            if not os.path.exists(os.path.join(_bench_dir, _bf)):
                _hf_hub_download(repo_id="young98/AnchorForcing", filename=_bf, local_dir=_bench_dir)
        print("[Ready] Self-Forcing code and weights are ready!")

    import importlib.util as _ilu
    import torch
    import numpy as np
    from omegaconf import OmegaConf

    if not hasattr(torch.Tensor, "asnumpy"):
        torch.Tensor.asnumpy = lambda self: self.detach().cpu().numpy()

    if "decord" not in sys.modules and _ilu.find_spec("decord") is None:
        import av as _av_dec
        class _PyAVVideoReader:
            def __init__(self, uri, ctx=None, width=-1, height=-1, num_threads=0, fault_tol=-1):
                _c = _av_dec.open(uri)
                _frames = [_f.to_ndarray(format="rgb24") for _f in _c.decode(video=0)]
                _c.close()
                _t = torch.from_numpy(np.stack(_frames, axis=0))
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
                return None
        _dec_mod = types.ModuleType("decord")
        _dec_mod.VideoReader = _PyAVVideoReader
        _dec_mod.cpu = lambda i=0: None
        _dec_mod.gpu = lambda i=0: None
        _dec_mod.bridge = types.SimpleNamespace(set_bridge=lambda *a, **k: None)
        sys.modules["decord"] = _dec_mod

    _shared_wan = os.path.join(CODE_ROOT, "wan_models", "Wan2.1-T2V-1.3B")
    _local_wan_dir = os.path.join(SF_ROOT, "wan_models")
    os.makedirs(_local_wan_dir, exist_ok=True)
    _local_wan = os.path.join(_local_wan_dir, "Wan2.1-T2V-1.3B")
    if os.path.exists(_shared_wan) and not os.path.lexists(_local_wan):
        os.symlink(_shared_wan, _local_wan)

    for _mod_name in list(sys.modules.keys()):
        if _mod_name.split(".")[0] in ("pipeline", "utils", "wan", "model", "demo_utils"):
            sys.modules.pop(_mod_name, None)

    if SF_ROOT in sys.path:
        sys.path.remove(SF_ROOT)
    sys.path.insert(0, SF_ROOT)
    os.chdir(SF_ROOT)

    WORKSPACE_READY = os.path.exists(os.path.join(SF_ROOT, "configs", "self_forcing_dmd.yaml"))
    assert WORKSPACE_READY, f"Missing Self-Forcing config in {SF_ROOT}"
    assert torch.cuda.is_available(), "CUDA GPU is required!"
    print(f"[Workspace Ready] SF_ROOT={SF_ROOT} | CUDA={torch.cuda.get_device_name(0)}")

    # --- PyTorch SDPA activation when flash_attn is unavailable ---
    import wan.modules.attention as _wan_attn
    import wan.modules.model as _wan_model
    _fa2_ok = getattr(_wan_attn, "FLASH_ATTN_2_AVAILABLE", False) and hasattr(getattr(_wan_attn, "flash_attn", None), "flash_attn_varlen_func")
    _fa3_ok = getattr(_wan_attn, "FLASH_ATTN_3_AVAILABLE", False) and hasattr(getattr(_wan_attn, "flash_attn_interface", None), "flash_attn_varlen_func")
    if not (_fa2_ok or _fa3_ok):
        print("[SDPA] flash_attn_varlen_func not available -> using PyTorch native SDPA")
        _wan_attn.FLASH_ATTN_2_AVAILABLE = False
        _wan_attn.FLASH_ATTN_3_AVAILABLE = False
        def _sdpa_direct(q, k, v, **kw):
            return _wan_attn.attention(
                q, k, v,
                causal=kw.get("causal", False),
                dropout_p=kw.get("dropout_p", 0.0),
                dtype=kw.get("dtype", torch.bfloat16),
            )
        _wan_attn.flash_attention = _sdpa_direct
        _wan_model.flash_attention = _sdpa_direct

    import importlib as _importlib
    from einops import rearrange

    if not WORKSPACE_READY or not torch.cuda.is_available():
        raise RuntimeError("Please ensure Cell 1 succeeded and NVIDIA GPU is enabled (torch.cuda.is_available() == True)!")

    if SF_ROOT not in sys.path:
        sys.path.insert(0, SF_ROOT)
    os.chdir(SF_ROOT)
    _importlib.invalidate_caches()

    from pipeline.causal_inference import CausalInferencePipeline
    _pipeline_source = os.path.realpath(sys.modules[CausalInferencePipeline.__module__].__file__)
    _sf_inference_source = os.path.realpath(os.path.join(SF_ROOT, "pipeline", "causal_inference.py"))
    if _pipeline_source != _sf_inference_source:
        raise RuntimeError(f"Expected Self-Forcing from {_sf_inference_source}, imported {_pipeline_source}")

    from utils.misc import set_seed
    from demo_utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller

    def verify_mp4_valid(path: str, min_bytes: int = 10_000) -> bool:
        """Strict MP4 verification via PyAV (ZERO try/except)."""
        if not path or not os.path.exists(path) or os.path.getsize(path) < min_bytes:
            return False
        import av as _av_v
        _c = _av_v.open(path)
        _ok = len(_c.streams.video) > 0 and next(_c.decode(video=0), None) is not None
        _c.close()
        return _ok

    def save_video_mp4(path: str, frames_thwc, fps: int = 16):
        """Strict atomic MP4 saver via PyAV libx264 (ZERO try/except)."""
        import av as _av
        import numpy as _np
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        _arr = frames_thwc.detach().cpu().to(torch.uint8).numpy() if isinstance(frames_thwc, torch.Tensor) else _np.asarray(frames_thwc, dtype=_np.uint8)
        _arr = _np.ascontiguousarray(_arr, dtype=_np.uint8)
        _tmp_path = path + ".tmp.mp4"
        if os.path.exists(_tmp_path):
            os.remove(_tmp_path)
        _container = _av.open(_tmp_path, mode="w", options={"movflags": "+faststart"})
        _stream = _container.add_stream("libx264", rate=fps)
        _stream.width = int(_arr.shape[2])
        _stream.height = int(_arr.shape[1])
        _stream.pix_fmt = "yuv420p"
        for _frame in _arr:
            _vframe = _av.VideoFrame.from_ndarray(_frame, format="rgb24")
            for _pkt in _stream.encode(_vframe):
                _container.mux(_pkt)
        for _pkt in _stream.encode():
            _container.mux(_pkt)
        _container.close()
        assert verify_mp4_valid(_tmp_path), f"Encoded MP4 failed PyAV verification: {_tmp_path}"
        os.replace(_tmp_path, path)


    _cfg_dmd = OmegaConf.load(os.path.join(SF_ROOT, "configs", "self_forcing_dmd.yaml"))
    _cfg_def = OmegaConf.load(os.path.join(SF_ROOT, "configs", "default_config.yaml"))
    config = OmegaConf.merge(_cfg_def, _cfg_dmd)
    # The released short-video config does not roll. Use the interactive port's finite window.
    config.model_kwargs.local_attn_size = 12
    config.model_kwargs.sink_size = 0

    device = torch.device("cuda")
    set_seed(config.seed)
    torch.set_grad_enabled(False)
    low_memory = get_cuda_free_memory_gb(gpu) < 40

    if not os.path.isfile(SF_CHECKPOINT_PATH):
        raise FileNotFoundError(f"Missing Self-Forcing DMD checkpoint: {SF_CHECKPOINT_PATH}")

    pipeline = CausalInferencePipeline(config, device=device)
    print(f"Loading Self-Forcing DMD EMA weights from {SF_CHECKPOINT_PATH}...")
    _state_dict = torch.load(SF_CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    pipeline.generator.load_state_dict(_state_dict["generator_ema"], strict=True)
    del _state_dict

    pipeline = pipeline.to(dtype=torch.bfloat16)
    if low_memory:
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=gpu)
    else:
        pipeline.text_encoder.to(device=gpu)
    pipeline.generator.to(device=gpu)
    pipeline.vae.to(device=gpu)
    print("[Ready] Self-Forcing DMD CausalInferencePipeline loaded!")

    # Keep the original Self-Forcing checkout ahead of the research checkout for Wan imports.
    if SINK_ROOT in sys.path:
        sys.path.remove(SINK_ROOT)
    sys.path.insert(sys.path.index(SF_ROOT) + 1, SINK_ROOT)
    for _name in list(sys.modules):
        if _name.split(".")[0] in {"entity_sink", "self_forcing_entity_sink"}:
            sys.modules.pop(_name, None)
    from entity_sink.config import EntitySinkConfig
    from self_forcing_entity_sink import SelfForcingEntitySinkRunner

    _runner_file = os.path.realpath(sys.modules[SelfForcingEntitySinkRunner.__module__].__file__)
    _expected_runner = os.path.realpath(os.path.join(SINK_ROOT, "self_forcing_entity_sink", "sf_patch.py"))
    if _runner_file != _expected_runner:
        raise RuntimeError(f"Expected the pinned GitHub runner, imported {_runner_file}")

    _sf_self_attn = pipeline.generator.model.blocks[0].self_attn
    _sf_local_sz = int(_sf_self_attn.local_attn_size)
    _sf_sink_sz = int(_sf_self_attn.sink_size)
    BASE_ENTITY_SINK_CFG = EntitySinkConfig.spatial_default(
        c_max=_sf_local_sz * pipeline.frame_seq_length,
        sink_frames=_sf_sink_sz,
        local_attn_size=_sf_local_sz,
        b_ent=1560,
        b_dorm=2400,
        m_min=150,
        m_max=600,
        force_camera_cut_on_switch=False,
        use_svd_leverage_selection=False,
        use_svd_rank1_sink_release=False,
    )

    # Generate the matched control and background-stabilized videos
    import gc as _gc_r
    import json as _json_r
    import os as _os_r
    import re as _re_r
    import time as _time_r
    import sys as _sys_r
    import torch as _torch_r
    from dataclasses import asdict
    from hashlib import sha256
    from pathlib import Path
    from einops import rearrange as _rearrange_r

    # Ensure generator/VAE are on GPU if re-running after Cell 4 evaluation
    if hasattr(pipeline, "generator"):
        pipeline.generator.to(device=device)
    if hasattr(pipeline, "vae"):
        pipeline.vae.to(device=device)
    if hasattr(pipeline, "text_encoder") and not low_memory:
        pipeline.text_encoder.to(device=device)

    _bench_jsonl = _os_r.path.join(CODE_ROOT, "benchmark_prompts", "prompts", "bench", "interactive_benchmark.jsonl")
    assert _os_r.path.exists(_bench_jsonl), f"Missing interactive_benchmark.jsonl at {_bench_jsonl}"
    with open(_bench_jsonl, "r", encoding="utf-8") as _bf_r:
        _all_stories_r = [_json_r.loads(_ln) for _ln in _bf_r if _ln.strip()]

    assert START_IDX == 3 and END_IDX == 4, "The supplied edit boxes are for story 003."
    assert END_IDX <= len(_all_stories_r), "Story 003 is missing from the benchmark prompts."

    def _slug_prompt(_txt: str, _max_len: int = 52) -> str:
        _s = _re_r.sub(r"[^A-Za-z0-9,_'-]+", "_", _txt.strip()).strip("_")
        return _s[:_max_len]

    PROMPT_FILE_SHA256 = sha256(Path(_bench_jsonl).read_bytes()).hexdigest()

    def generate_variant(ENABLE_BACKGROUND_ANCHOR):
        VARIANT = "background_anchor_on" if ENABLE_BACKGROUND_ANCHOR else "background_anchor_off"
        ENTITY_SINK_CFG = BASE_ENTITY_SINK_CFG
        RUN_SETTINGS = asdict(ENTITY_SINK_CFG)
        RUN_SETTINGS.update(
            backbone="Self-Forcing",
            checkpoint=f"{SF_CHECKPOINT_REPO}/{SF_CHECKPOINT_FILE}",
            checkpoint_key="generator_ema",
            region_guidance=True,
            background_appearance_anchor=ENABLE_BACKGROUND_ANCHOR,
            region_guidance_code_commit="0d6535fdd264b49987229697134474f9595e664f",
            pilot_edit_boxes=PILOT_EDIT_BOXES,
            latent_frames=NUM_LATENT_FRAMES,
            requested_switches=SWITCH_FRAME_INDICES,
            prompt_switch_policy="continuous_unless_explicit_cut",
            prompt_file_sha256=PROMPT_FILE_SHA256,
        )
        _settings_hash = sha256(_json_r.dumps(RUN_SETTINGS, sort_keys=True).encode()).hexdigest()
        MODEL_TAG = f"{BACKBONE_TAG}_{VARIANT}_seed{SEED}_{SOURCE_REVISION[:8]}_{_settings_hash[:8]}"
        print(f"[{MODEL_TAG}] C_max={ENTITY_SINK_CFG.c_max}, B_ent={ENTITY_SINK_CFG.b_ent}")

        OUT_BENCH_DIR = _os_r.path.join(CODE_ROOT, "outputs_interactive_100", MODEL_TAG)
        VIDEO_OUT_DIR = _os_r.path.join(OUT_BENCH_DIR, "videos")
        TEL_OUT_DIR = _os_r.path.join(OUT_BENCH_DIR, "telemetry")
        _os_r.makedirs(VIDEO_OUT_DIR, exist_ok=True)
        _os_r.makedirs(TEL_OUT_DIR, exist_ok=True)

        BENCH_MANIFEST = []
        _t_all_start = _time_r.time()
        _n_total = END_IDX - START_IDX
        _n_done_fresh = 0
        _n_resumed = 0

        with SelfForcingEntitySinkRunner(pipeline, cfg=ENTITY_SINK_CFG) as runner:
            for _pos, _sidx in enumerate(range(START_IDX, END_IDX), start=1):
                _ex = _all_stories_r[_sidx]
                _prompts_list = list(_ex.get("prompts") or _ex.get("prompts_list") or _ex.get("prompt"))
                assert len(_plist := _prompts_list) == len(SWITCH_FRAME_INDICES) + 1, f"Story {_sidx} segment count mismatch"
                _prompts_nested = [[_p] for _p in _prompts_list]
                assert len(PILOT_EDIT_BOXES) == len(_prompts_list)
                _shot_plans = [
                    {"mode": "continuous", "edit_boxes": _boxes}
                    for _boxes in PILOT_EDIT_BOXES
                ]
                _expected_modes = ["continuous"] * len(SWITCH_FRAME_INDICES)
                _fname = f"interactive_{_sidx:03d}_{_slug_prompt(_prompts_list[0])}_seed{SEED}.mp4"
                _mp4_out = _os_r.path.join(VIDEO_OUT_DIR, _fname)
                _tel_out = _os_r.path.join(TEL_OUT_DIR, f"interactive_{_sidx:03d}_telemetry.json")

                if (not OVERWRITE_EXISTING) and verify_mp4_valid(_mp4_out) and _os_r.path.exists(_tel_out):
                    with open(_tel_out, "r", encoding="utf-8") as _tf_old:
                        _tel = _json_r.load(_tf_old)
                    _elapsed = float(_tel.get("elapsed_sec", 0.0))
                    _n_resumed += 1
                    if _pos <= 5 or _pos % 10 == 0 or _pos == _n_total:
                        print(f"[Resume {_pos:03d}/{_n_total:03d}] {_fname} ({_elapsed:.1f}s)")
                    BENCH_MANIFEST.append({
                        "story_idx": _sidx, "filename": _fname, "mp4": _mp4_out,
                        "telemetry": _tel_out, "prompts": _prompts_list, "elapsed_sec": _elapsed,
                        "switch_latent_frames": _tel["switch_latent_frames"],
                        "switch_modes": _tel["switch_modes"],
                    })
                    continue

                _gc_r.collect()
                _torch_r.cuda.empty_cache()
                set_seed(SEED)
                _t0_r = _time_r.time()
                _noise = _torch_r.randn([1, NUM_LATENT_FRAMES, 16, 60, 104], device=device, dtype=_torch_r.bfloat16)

                _v_tensor = runner.inference_interactive(
                    noise=_noise,
                    text_prompts_list=_prompts_nested,
                    switch_frame_indices=SWITCH_FRAME_INDICES,
                    return_latents=False,
                    shot_plans=_shot_plans,
                    stabilize_background=ENABLE_BACKGROUND_ANCHOR,
                )
                _tel = dict(runner.bank.telemetry)
                _tel["arm"] = VARIANT
                _tel["model_tag"] = MODEL_TAG
                _tel["source_revision"] = SOURCE_REVISION
                _tel["settings"] = RUN_SETTINGS
                _tel["story_idx"] = _sidx
                _tel["switch_modes"] = [_seg["switch_mode"] for _seg in _tel["segments"]]
                assert _tel["switch_modes"] == _expected_modes, f"Unexpected switch modes for story {_sidx}"
                assert _tel["max_active_kv_tokens"] <= ENTITY_SINK_CFG.c_max, "Exceeded the attention cap"
                assert len(_tel["region_guidance"]) == len(SWITCH_FRAME_INDICES)
                _expected_anchored = (NUM_LATENT_FRAMES // pipeline.num_frame_per_block - 1) if ENABLE_BACKGROUND_ANCHOR else 0
                assert len(_tel["background_anchor"]) == _expected_anchored
                assert _tel.get("leverage_reranks", 0) == 0
                print(f"[Background pilot {_sidx:03d}] {VARIANT}: {_expected_anchored} anchored blocks")

                _v_thwc = (_rearrange_r(_v_tensor, "b t c h w -> b t h w c").cpu() * 255.0)[0].to(_torch_r.uint8)
                if hasattr(pipeline, "vae") and hasattr(pipeline.vae, "model") and hasattr(pipeline.vae.model, "clear_cache"):
                    pipeline.vae.model.clear_cache()

                save_video_mp4(_mp4_out, _v_thwc, fps=16)
                assert verify_mp4_valid(_mp4_out), f"MP4 validation failed: {_mp4_out}"

                _elapsed = round(_time_r.time() - _t0_r, 1)
                _tel["elapsed_sec"] = _elapsed
                with open(_tel_out, "w", encoding="utf-8") as _tf:
                    _json_r.dump(_tel, _tf, indent=2, ensure_ascii=False)

                _n_done_fresh += 1
                _avg_s = (_time_r.time() - _t_all_start) / max(1, _n_done_fresh)
                _eta_min = (_n_total - _pos) * _avg_s / 60.0
                print(
                    f"[{_pos:03d}/{_n_total:03d}] Saved {_fname} in {_elapsed:.1f}s | "
                    f"max_kv={_tel.get('max_active_kv_tokens')}/{ENTITY_SINK_CFG.c_max} | "
                    f"inj={_tel.get('entity_inject_calls')} | max_ent={_tel.get('max_entity_tokens_injected')} | "
                    f"cuts={_tel['switch_modes'].count('camera_cut')} | ETA {_eta_min:.1f} min"
                )

                BENCH_MANIFEST.append({
                    "story_idx": _sidx, "filename": _fname, "mp4": _mp4_out,
                    "telemetry": _tel_out, "prompts": _prompts_list, "elapsed_sec": _elapsed,
                    "switch_latent_frames": _tel["switch_latent_frames"],
                    "switch_modes": _tel["switch_modes"],
                })

        _manifest_path = _os_r.path.join(OUT_BENCH_DIR, f"interactive_100_manifest_{MODEL_TAG}.json")
        with open(_manifest_path, "w", encoding="utf-8") as _mf_out:
            _json_r.dump(BENCH_MANIFEST, _mf_out, indent=2, ensure_ascii=False)

        print(f"\n[DONE] Verified {len(BENCH_MANIFEST)}/{_n_total} videos (fresh={_n_done_fresh}, resumed={_n_resumed}) in {(_time_r.time()-_t_all_start)/60.0:.1f} min")
        print(f"  Manifest: {_manifest_path}")
        return MODEL_TAG, OUT_BENCH_DIR, BENCH_MANIFEST

    MATCHED_RUNS = {
        "background_anchor_off": generate_variant(False),
        "background_anchor_on": generate_variant(True),
    }

    def _story_schedule(run):
        return [(r["story_idx"], r["prompts"], r["switch_latent_frames"], r["switch_modes"]) for r in run[2]]

    assert _story_schedule(MATCHED_RUNS["background_anchor_off"]) == _story_schedule(MATCHED_RUNS["background_anchor_on"]), (
        "The two variants used different prompts, switch frames, or switch modes."
    )

    # Save switch evidence before VBench loads.
    _region_pair_id = sha256("|".join(_run[0] for _run in MATCHED_RUNS.values()).encode()).hexdigest()[:12]
    BACKGROUND_REPORT_PATH = Path(MATCHED_RUNS["background_anchor_on"][1]).parent / f"{BACKBONE_TAG}_appearance_{_region_pair_id}.json"
    _region_report = {"source_revision": SOURCE_REVISION, "stories": []}
    for _region_arm, _region_run in MATCHED_RUNS.items():
        for _region_story in _region_run[2]:
            _region_tel = _json_r.loads(Path(_region_story["telemetry"]).read_text(encoding="utf-8"))
            _region_report["stories"].append({
                "arm": _region_arm, "story_idx": _region_story["story_idx"],
                "settings": _region_tel["settings"],
                "switch_latent_frames": _region_tel["switch_latent_frames"],
                "switch_modes": _region_tel["switch_modes"],
                "region_guidance": _region_tel["region_guidance"],
                "background_anchor": _region_tel["background_anchor"],
                "max_active_kv_tokens": _region_tel["max_active_kv_tokens"],
                "entity_inject_calls": _region_tel["entity_inject_calls"],
                "elapsed_sec": _region_tel["elapsed_sec"],
            })
    BACKGROUND_REPORT_PATH.write_text(_json_r.dumps(_region_report, indent=2), encoding="utf-8")
    print(f"Background anchor report: {BACKGROUND_REPORT_PATH}")
    _region_report_widget = None
    if "marimo" in _sys_r.modules:
        import marimo as _mo_region
        _region_report_widget = _mo_region.download(
            data=BACKGROUND_REPORT_PATH.read_bytes(), filename=BACKGROUND_REPORT_PATH.name, label="Download background anchor JSON"
        )
    return {
        "pipeline": pipeline,
        "device": device,
        "code_root": CODE_ROOT,
        "matched_runs": MATCHED_RUNS,
        "report_path": BACKGROUND_REPORT_PATH,
        "verify_mp4_valid": verify_mp4_valid,
        "widget": _region_report_widget,
    }



def evaluate(experiment):
    """Score the saved paired rollout and build the download display."""
    from hashlib import sha256
    from pathlib import Path

    pipeline = experiment["pipeline"]
    device = experiment["device"]
    CODE_ROOT = experiment["code_root"]
    MATCHED_RUNS = experiment["matched_runs"]
    BACKGROUND_REPORT_PATH = experiment["report_path"]
    verify_mp4_valid = experiment["verify_mp4_valid"]

    # Evaluate both arms and export the paired scores
    import csv as _csv_e
    import gc as _gc_e
    import importlib.util as _ilu_e
    import json as _json_e
    import os as _os_e
    import shutil as _shutil_e
    import subprocess as _sub_e
    import sys as _sys_e
    import types as _types_e
    import zipfile as _zf_e
    import av as _av_e
    import numpy as _np_e
    import torch as _torch_e
    import torch.nn.functional as _F_e
    from PIL import Image as _PILImage_e

    _os_e.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    # Free generator VRAM before Official VBench & CLIP models load
    if hasattr(pipeline, "generator"):
        pipeline.generator.to("cpu")
    if hasattr(pipeline, "vae"):
        pipeline.vae.to("cpu")
    if hasattr(pipeline, "text_encoder"):
        pipeline.text_encoder.to("cpu")
    _gc_e.collect()
    _torch_e.cuda.empty_cache()

    # Install official vbench + openai-clip if missing
    if _ilu_e.find_spec("vbench") is None or _ilu_e.find_spec("pyiqa") is None:
        _sub_e.check_call([
            _sys_e.executable, "-m", "pip", "install", "-q",
            "timm", "scipy", "scikit-image", "pyiqa", "fvcore",
            "opencv-python-headless", "gdown",
        ])
        _sub_e.check_call([_sys_e.executable, "-m", "pip", "install", "-q", "--no-deps", "vbench"])

    if _ilu_e.find_spec("clip") is None:
        _sub_e.check_call([_sys_e.executable, "-m", "pip", "install", "-q", "openai-clip"])

    # Lossless PyAV decord shim for Python 3.13
    if "decord" not in _sys_e.modules and _ilu_e.find_spec("decord") is None:
        class _PyAVArrE(_np_e.ndarray):
            def asnumpy(self):
                return _np_e.asarray(self)
        class _PyAVVRE:
            def __init__(self, uri, ctx=None, width=-1, height=-1, num_threads=0):
                _c = _av_e.open(str(uri))
                _st = _c.streams.video[0]
                self._fps = float(_st.average_rate) if _st.average_rate else 16.0
                _fr = [_f.to_ndarray(format="rgb24") for _f in _c.decode(video=0)]
                _c.close()
                self._frames = _np_e.stack(_fr, axis=0)
            def __len__(self): return int(self._frames.shape[0])
            def get_avg_fps(self): return self._fps
            def __getitem__(self, idx): return self._frames[idx].view(_PyAVArrE)
            def get_batch(self, indices): return self._frames[_np_e.asarray(indices, dtype=_np_e.int64)].view(_PyAVArrE)
        _dmod_e = _types_e.ModuleType("decord")
        _dmod_e.VideoReader = _PyAVVRE
        _dmod_e.cpu = lambda idx=0: idx
        _dmod_e.gpu = lambda idx=0: idx
        _dmod_e.bridge = _types_e.SimpleNamespace(set_bridge=lambda *a, **k: None)
        _sys_e.modules["decord"] = _dmod_e

    from vbench import VBench as _VBenchE
    import clip as _clip_e

    def evaluate_variant(MODEL_TAG, OUT_BENCH_DIR, BENCH_MANIFEST):
        assert len(BENCH_MANIFEST) == END_IDX - START_IDX
        # Verify all MP4s & stage symlinks for Official VBench
        _stage_e = _os_e.path.join(OUT_BENCH_DIR, "_vbench_stage")
        _res_e = _os_e.path.join(OUT_BENCH_DIR, "_vbench_results")
        if _os_e.path.exists(_stage_e):
            _shutil_e.rmtree(_stage_e)
        _os_e.makedirs(_stage_e, exist_ok=True)
        _os_e.makedirs(_res_e, exist_ok=True)

        _expected_bns_e = set()
        _latest_mp4_mtime = 0.0
        for _rec in BENCH_MANIFEST:
            assert verify_mp4_valid(_rec["mp4"]), f"Corrupt or missing MP4: {_rec['mp4']}"
            _bn = _rec["filename"]
            _expected_bns_e.add(_bn)
            _latest_mp4_mtime = max(_latest_mp4_mtime, _os_e.path.getmtime(_rec["mp4"]))
            _os_e.symlink(_rec["mp4"], _os_e.path.join(_stage_e, _bn))

        _VB_DIMS_7 = [
            "subject_consistency", "background_consistency", "temporal_flickering",
            "motion_smoothness", "dynamic_degree", "aesthetic_quality", "imaging_quality",
        ]
        _VB_BOUNDS = {
            "subject_consistency": (0.1462, 1.0), "background_consistency": (0.2615, 1.0),
            "temporal_flickering": (0.6293, 1.0), "motion_smoothness": (0.7060, 0.9975),
            "dynamic_degree": (0.0, 1.0), "aesthetic_quality": (0.0, 1.0), "imaging_quality": (0.0, 1.0),
        }
        _VB_WEIGHTS = {
            "subject_consistency": 1.0, "background_consistency": 1.0, "temporal_flickering": 1.0,
            "motion_smoothness": 1.0, "dynamic_degree": 0.5, "aesthetic_quality": 1.0, "imaging_quality": 1.0,
        }

        def _norm_vb(_dim, _val):
            _v = float(_val)
            return _v / 100.0 if (_dim == "imaging_quality" and _v > 1.0) else _v

        def _calc_q7(_dmap):
            _num = sum(((_dmap[_d] - _VB_BOUNDS[_d][0]) / (_VB_BOUNDS[_d][1] - _VB_BOUNDS[_d][0])) * _VB_WEIGHTS[_d] for _d in _VB_DIMS_7)
            return (_num / sum(_VB_WEIGHTS[_d] for _d in _VB_DIMS_7)) * 100.0

        _vb_runner_e = _VBenchE(device, None, _res_e)
        _scores_by_bn = {_bn: {} for _bn in _expected_bns_e}

        for _dim_e in _VB_DIMS_7:
            _tag_e = f"inter100_{MODEL_TAG}_{_dim_e}"
            _jf_list = [_os_e.path.join(_res_e, _f) for _f in sorted(_os_e.listdir(_res_e)) if _f.startswith(_tag_e) and _f.endswith("_eval_results.json")]
            _cache_ok = False
            if _jf_list and _os_e.path.getmtime(_jf_list[-1]) >= _latest_mp4_mtime:
                with open(_jf_list[-1], "r", encoding="utf-8") as _jfc:
                    _chk_d = _json_e.load(_jfc)
                if _dim_e in _chk_d and isinstance(_chk_d[_dim_e], list) and len(_chk_d[_dim_e]) >= 2:
                    if {_os_e.path.basename(_r["video_path"]) for _r in _chk_d[_dim_e][1]} == _expected_bns_e:
                        _cache_ok = True
            if _cache_ok:
                print(f"[STRICT Official VBench] Reusing verified cache for {_dim_e} ({len(_expected_bns_e)} videos)")
            else:
                for _old_f in list(_os_e.listdir(_res_e)):
                    if _old_f.startswith(_tag_e) and _old_f.endswith(".json"):
                        _os_e.remove(_os_e.path.join(_res_e, _old_f))
                print(f"\n[STRICT Official VBench] Evaluating {_dim_e} across {len(_expected_bns_e)} videos...")
                _stashed_u = {_k: _sys_e.modules.pop(_k) for _k in list(_sys_e.modules.keys()) if _k == "utils" or _k.startswith("utils.")}
                _vb_runner_e.evaluate(
                    videos_path=_stage_e, name=_tag_e, prompt_list=[],
                    dimension_list=[_dim_e], local=False, mode="custom_input",
                )
                for _dp_d in [_p for _p in list(_sys_e.path) if "facebookresearch_dino" in _p]:
                    _sys_e.path.remove(_dp_d)
                _sys_e.modules.update(_stashed_u)
                _jf_list = [_os_e.path.join(_res_e, _f) for _f in sorted(_os_e.listdir(_res_e)) if _f.startswith(_tag_e) and _f.endswith("_eval_results.json")]
            assert _jf_list, f"Missing VBench JSON for {_dim_e}"
            with open(_jf_list[-1], "r", encoding="utf-8") as _jf:
                _res_entries = _json_e.load(_jf)[_dim_e][1]
            for _rec in _res_entries:
                _bn = _os_e.path.basename(_rec["video_path"])
                if _bn in _scores_by_bn:
                    _scores_by_bn[_bn][_dim_e] = _norm_vb(_dim_e, _rec["video_results"])
            _dim_avg = sum(_scores_by_bn[_bn][_dim_e] for _bn in _expected_bns_e) / len(_expected_bns_e) * 100.0
            print(f"  -> {_dim_e:<26}: {_dim_avg:6.2f} %")

        # Compute per-segment CLIP adherence and transition smoothness
        print(f"\n[STRICT Interactive Metrics] Computing Per-Segment CLIP & Transition Smoothness across {len(BENCH_MANIFEST)} videos...")
        _clip_model_e, _clip_prep_e = _clip_e.load("ViT-B/32", device=device)
        _clip_model_e.eval()

        PER_VIDEO_ROWS = []
        for _vi, _rec in enumerate(BENCH_MANIFEST, start=1):
            _bn = _rec["filename"]
            _plist = _rec["prompts"]
            _toks = _clip_e.tokenize(_plist, truncate=True).to(device)
            with _torch_e.no_grad():
                _tfeats = _F_e.normalize(_clip_model_e.encode_text(_toks).float(), dim=-1)

            _cont = _av_e.open(_rec["mp4"])
            _frames_np = [_f.to_ndarray(format="rgb24") for _f in _cont.decode(video=0)]
            _cont.close()
            _n_t = len(_frames_np)
            _sw_dec = [int(round(_sf / float(NUM_LATENT_FRAMES) * _n_t)) for _sf in _rec["switch_latent_frames"]]
            _seg_bounds = [0] + _sw_dec + [_n_t]

            _seg_clips = []
            with _torch_e.no_grad():
                for _si in range(len(_plist)):
                    _f0, _f1 = _seg_bounds[_si], max(_seg_bounds[_si] + 1, _seg_bounds[_si + 1])
                    _sample_idx = _np_e.linspace(_f0, min(_n_t - 1, _f1 - 1), num=min(8, max(1, _f1 - _f0)), dtype=int)
                    _imgs = _torch_e.stack([_clip_prep_e(_PILImage_e.fromarray(_frames_np[_k])) for _k in _sample_idx]).to(device)
                    _ifeats = _F_e.normalize(_clip_model_e.encode_image(_imgs).float(), dim=-1)
                    _seg_clips.append(float((_ifeats @ _tfeats[_si]).mean().item()) * 100.0)

                # Exact baseline pixel-space 1 - L1 boundary transition smoothness (apples-to-apples with baseline CSVs)
                _trans_sims = []
                for _sw_f in _sw_dec:
                    if 2 <= _sw_f < _n_t - 2:
                        _pre_f = 0.5 * (_frames_np[_sw_f - 2].astype(_np_e.float32) + _frames_np[_sw_f - 1].astype(_np_e.float32)) / 255.0
                        _post_f = 0.5 * (_frames_np[_sw_f].astype(_np_e.float32) + _frames_np[_sw_f + 1].astype(_np_e.float32)) / 255.0
                        _l1_err = float(_np_e.abs(_post_f - _pre_f).mean())
                        _trans_sims.append(max(0.0, min(1.0, 1.0 - _l1_err)) * 100.0)

            _dm = _scores_by_bn[_bn]
            _q7 = _calc_q7(_dm)
            _vb7_mean = sum(_dm[_d] * 100.0 for _d in _VB_DIMS_7) / 7.0
            _clip_mean = float(sum(_seg_clips) / len(_seg_clips))
            _trans_mean = float(sum(_trans_sims) / len(_trans_sims)) if _trans_sims else 100.0
            _all9_mean = (sum(_dm[_d] * 100.0 for _d in _VB_DIMS_7) + _clip_mean + _trans_mean) / 9.0

            PER_VIDEO_ROWS.append({
                "Video_Index": _rec["story_idx"],
                "Video_Filename": _bn,
                "Prompts_6_Segments": " | ".join(_plist),
                "subject_consistency": _dm["subject_consistency"] * 100.0,
                "background_consistency": _dm["background_consistency"] * 100.0,
                "temporal_flickering": _dm["temporal_flickering"] * 100.0,
                "motion_smoothness": _dm["motion_smoothness"] * 100.0,
                "dynamic_degree": _dm["dynamic_degree"] * 100.0,
                "aesthetic_quality": _dm["aesthetic_quality"] * 100.0,
                "imaging_quality": _dm["imaging_quality"] * 100.0,
                "prompt_adherence_clip": _clip_mean,
                "transition_smoothness": _trans_mean,
                "Official_Q7 (%)": _q7,
                "VBench_Core_Avg (%)": _vb7_mean,
                "Interactive_Total_Avg (%)": _all9_mean,
                "clip_per_seg": _seg_clips,
                "elapsed_sec": _rec["elapsed_sec"],
            })
            if _vi % 20 == 0 or _vi == len(BENCH_MANIFEST):
                print(f"  [CLIP+Trans] {_vi:03d}/{len(BENCH_MANIFEST):03d} done")

        # Compute aggregate averages
        _n_all = len(PER_VIDEO_ROWS)
        _avg_dims_01 = {_d: sum(_r[_d] for _r in PER_VIDEO_ROWS) / _n_all / 100.0 for _d in _VB_DIMS_7}
        AVG_SUMMARY = {
            **{_d: _avg_dims_01[_d] * 100.0 for _d in _VB_DIMS_7},
            "prompt_adherence_clip": sum(_r["prompt_adherence_clip"] for _r in PER_VIDEO_ROWS) / _n_all,
            "transition_smoothness": sum(_r["transition_smoothness"] for _r in PER_VIDEO_ROWS) / _n_all,
            "Official_Q7 (%)": _calc_q7(_avg_dims_01),
            "VBench_Core_Avg (%)": sum(_avg_dims_01[_d] * 100.0 for _d in _VB_DIMS_7) / 7.0,
            "Interactive_Total_Avg (%)": (sum(_avg_dims_01[_d] * 100.0 for _d in _VB_DIMS_7) + (sum(_r["prompt_adherence_clip"] for _r in PER_VIDEO_ROWS) / _n_all) + (sum(_r["transition_smoothness"] for _r in PER_VIDEO_ROWS) / _n_all)) / 9.0,
            "clip_per_seg": [sum(_r["clip_per_seg"][_si] for _r in PER_VIDEO_ROWS) / _n_all for _si in range(6)],
            "elapsed_sec": sum(_r["elapsed_sec"] for _r in PER_VIDEO_ROWS) / _n_all,
        }

        # Export 1 Per-Video CSV + 1 Telemetry ZIP + 5 Verified Video ZIP64 shards to Molab FILES sidebar
        _dl_dir = _os_e.path.join(CODE_ROOT, "outputs_interactive_100", "downloads", MODEL_TAG)
        _os_e.makedirs(_dl_dir, exist_ok=True)

        _per_video_csv = _os_e.path.join(_dl_dir, f"interactive_100_per_video_{MODEL_TAG}.csv")
        _csv_cols = [
            "Video_Index", "Video_Filename", "Prompts_6_Segments",
            "subject_consistency", "background_consistency", "temporal_flickering",
            "motion_smoothness", "dynamic_degree", "aesthetic_quality", "imaging_quality",
            "prompt_adherence_clip", "transition_smoothness",
            "Official_Q7 (%)", "VBench_Core_Avg (%)", "Interactive_Total_Avg (%)",
            "clip_seg0", "clip_seg1", "clip_seg2", "clip_seg3", "clip_seg4", "clip_seg5",
            "elapsed_sec",
        ]
        with open(_per_video_csv, "w", newline="", encoding="utf-8-sig") as _cf:
            _w = _csv_e.writer(_cf)
            _w.writerow(_csv_cols)
            for _r in PER_VIDEO_ROWS:
                _w.writerow(
                    [_r["Video_Index"], _r["Video_Filename"], _r["Prompts_6_Segments"]]
                    + [f"{_r[_k]:.2f}" for _k in _csv_cols[3:15]]
                    + [f"{_sc:.2f}" for _sc in _r["clip_per_seg"]]
                    + [f"{_r['elapsed_sec']:.1f}"]
                )
            _w.writerow(
                ["AVERAGE", f"{MODEL_TAG} ({_n_all} videos, 60s)", f"Stories [{START_IDX}..{END_IDX}), seed={SEED}"]
                + [f"{AVG_SUMMARY[_k]:.2f}" for _k in _csv_cols[3:15]]
                + [f"{_sc:.2f}" for _sc in AVG_SUMMARY["clip_per_seg"]]
                + [f"{AVG_SUMMARY['elapsed_sec']:.1f}"]
            )

        # Pack 5 verified ZIP64 video shards (20 videos/ZIP, <250 MB each)
        _NUM_ZIPS = 5
        _created_zips = []
        _packed_total = 0
        for _zi in range(_NUM_ZIPS):
            _a = (_zi * _n_all) // _NUM_ZIPS
            _b = ((_zi + 1) * _n_all) // _NUM_ZIPS
            if _b <= _a:
                continue
            _chunk = BENCH_MANIFEST[_a:_b]
            _zp = _os_e.path.join(_dl_dir, f"interactive_100_videos_part{_zi+1:02d}_of_{_NUM_ZIPS:02d}_{MODEL_TAG}.zip")
            _ztmp = _zp + ".tmp"
            with _zf_e.ZipFile(_ztmp, "w", compression=_zf_e.ZIP_STORED, allowZip64=True) as _zf:
                for _rec in _chunk:
                    _zf.write(_rec["mp4"], arcname=_rec["filename"])
            with _zf_e.ZipFile(_ztmp, "r") as _chk:
                assert _chk.testzip() is None, f"CRC32 failed on {_zp}"
                _packed_total += sum(1 for _m in _chk.namelist() if _m.endswith(".mp4"))
            _os_e.replace(_ztmp, _zp)
            _created_zips.append(_zp)
        assert _packed_total == _n_all, f"Packed {_packed_total} != {_n_all}"

        _tel_zip = _os_e.path.join(_dl_dir, f"interactive_100_telemetry_{MODEL_TAG}.zip")
        with _zf_e.ZipFile(_tel_zip, "w", compression=_zf_e.ZIP_DEFLATED, allowZip64=True) as _zf:
            for _rec in BENCH_MANIFEST:
                _zf.write(_rec["telemetry"], arcname=_os_e.path.basename(_rec["telemetry"]))
        with _zf_e.ZipFile(_tel_zip, "r") as _chk:
            assert _chk.testzip() is None, f"CRC32 failed on {_tel_zip}"

        _report_rows = [
            ("Subject Consistency (%)", AVG_SUMMARY["subject_consistency"]),
            ("Background Consistency (%)", AVG_SUMMARY["background_consistency"]),
            ("Temporal Flickering (%)", AVG_SUMMARY["temporal_flickering"]),
            ("Motion Smoothness (%)", AVG_SUMMARY["motion_smoothness"]),
            ("Dynamic Degree (%)", AVG_SUMMARY["dynamic_degree"]),
            ("Aesthetic Quality (%)", AVG_SUMMARY["aesthetic_quality"]),
            ("Imaging Quality (%)", AVG_SUMMARY["imaging_quality"]),
            ("**Official Quality 7-Dim (%)**", AVG_SUMMARY["Official_Q7 (%)"]),
            ("**VBench Core 7-Mean (%)**", AVG_SUMMARY["VBench_Core_Avg (%)"]),
            ("**CLIP Prompt Adherence Mean (%)**", AVG_SUMMARY["prompt_adherence_clip"]),
            ("Transition Smoothness (%)", AVG_SUMMARY["transition_smoothness"]),
            ("**Interactive All-9 Mean (%)**", AVG_SUMMARY["Interactive_Total_Avg (%)"]),
        ]
        _md_report = (
            f"### Interactive Entity Sink Comparison — `{MODEL_TAG}` ({_n_all} videos, 60s, seed={SEED})\n\n"
            "| Metric | Score (%) |\n| :--- | :---: |\n"
            + "\n".join(f"| {_lbl} | **{_val:.2f}%** |" for _lbl, _val in _report_rows)
            + "\n\n**Per-Segment CLIP Mean:** "
            + " | ".join(f"Seg {_i}: `{AVG_SUMMARY['clip_per_seg'][_i]:.2f}%`" for _i in range(6))
            + f"\n\nAll **{2 + len(_created_zips)} files** (1 CSV + 1 telemetry ZIP + {len(_created_zips)} video ZIP(s), {_packed_total}/{_n_all} CRC32-verified MP4s) are saved in **`{_dl_dir}`**."
        )
        print("\n" + _md_report)

        _ui_widget = None
        if "marimo" in _sys_e.modules:
            import marimo as _mo_u
            _dl_btns = [
                _mo_u.download(data=open(_per_video_csv, "rb").read(), filename=_os_e.path.basename(_per_video_csv), label=f"Download {MODEL_TAG} CSV"),
                _mo_u.download(data=open(_tel_zip, "rb").read(), filename=_os_e.path.basename(_tel_zip), label="Download Telemetry ZIP"),
            ]
            for _zi, _zp in enumerate(_created_zips, start=1):
                _sz_mb = _os_e.path.getsize(_zp) / 1e6
                if _sz_mb <= 250.0:
                    _dl_btns.append(_mo_u.download(data=open(_zp, "rb").read(), filename=_os_e.path.basename(_zp), label=f"Videos ZIP {_zi}/{len(_created_zips)} ({_sz_mb:.1f} MB)"))
            _ui_widget = _mo_u.vstack([
                _mo_u.md(_md_report),
                _mo_u.hstack(_dl_btns, wrap=True),
            ])
        return AVG_SUMMARY, _dl_dir, _ui_widget

    PAIRED_RESULTS = {arm: evaluate_variant(*run) for arm, run in MATCHED_RUNS.items()}
    _off, _off_dir, _off_widget = PAIRED_RESULTS["background_anchor_off"]
    _on, _on_dir, _on_widget = PAIRED_RESULTS["background_anchor_on"]
    _pair_id = sha256("|".join(run[0] for run in MATCHED_RUNS.values()).encode()).hexdigest()[:12]
    _paired_csv = Path(_on_dir).parent / f"{BACKBONE_TAG}_paired_{_pair_id}.csv"
    _fields = (
        "Official_Q7 (%)", "subject_consistency", "background_consistency",
        "dynamic_degree", "prompt_adherence_clip", "transition_smoothness",
    )
    with _paired_csv.open("w", newline="", encoding="utf-8") as _pair_file:
        _writer = _csv_e.writer(_pair_file)
        _writer.writerow(["metric", "background_anchor_off", "background_anchor_on", "on_minus_off"])
        for _key in _fields:
            _writer.writerow([_key, f"{_off[_key]:.2f}", f"{_on[_key]:.2f}", f"{_on[_key] - _off[_key]:+.2f}"])
    print(f"Paired comparison: {_paired_csv}")

    _paired_widget = None
    if "marimo" in _sys_e.modules:
        import marimo as _mo_pair
        _paired_widget = _mo_pair.vstack([
            _mo_pair.download(data=_paired_csv.read_bytes(), filename=_paired_csv.name, label="Download paired CSV"),
            _mo_pair.download(data=BACKGROUND_REPORT_PATH.read_bytes(), filename=BACKGROUND_REPORT_PATH.name, label="Download background anchor JSON"),
            _off_widget,
            _on_widget,
        ])
    return _paired_widget
