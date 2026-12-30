"""Unit and integration tests for the offline evaluation suite (`evaluate/`)."""

from __future__ import annotations

import ast
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import List

import av
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "evaluate"
WORKSPACE_EXP_SRC = REPO_ROOT.parents[1] / "experiment" / "src"
WORKSPACE_CK_DIR = REPO_ROOT.parents[1] / "experiment" / "ck"

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import common as eval_common  # noqa: E402
from metrics import METRIC_REGISTRY  # noqa: E402
from metrics import (  # noqa: E402
    imaging_quality_and_iq_drift,
    subject_consistency,
    temporal_flickering_ssim_hsv,
)


def _write_synthetic_mp4(path: Path, frames_rgb: List[np.ndarray], fps: int = 16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    cctx = getattr(stream, "cctx", stream)
    cctx.width = w
    cctx.height = h
    cctx.pix_fmt = "yuv420p"
    cctx.options = {"crf": "18", "preset": "ultrafast"}
    for arr in frames_rgb:
        vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def test_all_evaluate_python_files_parse_cleanly_and_no_notebooks():
    py_files = sorted(EVAL_DIR.rglob("*.py"))
    assert len(py_files) >= 18, f"Expected >=18 python files in evaluate/, found {len(py_files)}"
    assert not list(EVAL_DIR.rglob("*.ipynb")), "Notebooks must never be stored inside evaluate/"
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        ast.parse(src, filename=str(pf))


def test_evaluate_synced_with_experiment_src():
    if not WORKSPACE_EXP_SRC.is_dir():
        pytest.skip("Workspace experiment/src not present in standalone clone")
    src_files = sorted(p.relative_to(WORKSPACE_EXP_SRC) for p in WORKSPACE_EXP_SRC.rglob("*.py"))
    assert src_files, "No .py files found in experiment/src"
    for rel in src_files:
        ev_file = EVAL_DIR / rel
        assert ev_file.is_file(), f"Missing synced file in evaluate/: {rel}"
        assert ev_file.read_text(encoding="utf-8") == (WORKSPACE_EXP_SRC / rel).read_text(encoding="utf-8"), (
            f"Drift detected between experiment/src/{rel} and evaluate/{rel}"
        )


def test_offline_checkpoints_exist_in_workspace():
    if not WORKSPACE_CK_DIR.is_dir():
        pytest.skip("Offline experiment/ck directory not present in this environment")
    required_paths = [
        "01_subject_consistency_dino/dino_vitbase16_pretrain.pth",
        "01_subject_consistency_dino/dinov2-base",
        "02_background_consistency_clip_b32/ViT-B-32.pt",
        "03_aesthetic_quality_laion/ViT-L-14.pt",
        "03_aesthetic_quality_laion/sa_0_4_vit_l_14_linear.pth",
        "04_imaging_quality_musiq/musiq_spaq_ckpt-358bb6af.pth",
        "05_motion_smoothness_amt/amt-s.pth",
        "06_dynamic_degree_raft/raft-things.pth",
        "07_temporal_flickering_ssim_hsv",
        "08_prompt_switch_clip_vit_l14",
        "09_video_text_viclip/ViClip-InternVid-10M-FLT.pth",
        "10_edit_locality_grounding_dino",
        "11_edit_locality_sam2/sam2.1_hiera_tiny.pt",
        "11_edit_locality_sam2/sam2.1_hiera_t.yaml",
        "12_unintended_change_owlv2_dreamsim/owlv2-base-patch16-ensemble",
        "12_unintended_change_owlv2_dreamsim/dreamsim_ensemble",
        "13_boundary_continuity_lpips/alex.pth",
        "13_boundary_continuity_lpips/alexnet-owt-7be5be79.pth",
        "14_vlm_judge_qwen3_vl_8b",
    ]
    for rel in required_paths:
        resolved = eval_common.require_ck_path(WORKSPACE_CK_DIR, rel)
        assert resolved.exists(), f"Missing checkpoint path: {resolved}"
    for metric_name, folder in METRIC_REGISTRY.items():
        assert (WORKSPACE_CK_DIR / folder).is_dir(), f"Missing registry folder for {metric_name}: {folder}"


def test_switch_latent_parsing_and_multi_horizon_resolution():
    assert eval_common.parse_switch_latent_arg("9") == [9]
    assert eval_common.parse_switch_latent_arg("40,80,120,160,200") == [40, 80, 120, 160, 200]
    assert eval_common.parse_switch_latent_arg("none") == []
    assert eval_common.parse_switch_latent_arg(None) == eval_common.DEFAULT_SWITCH_LATENT

    # D2 5s (81f, 2 prompts, switch latent 9 -> pixel 33)
    sw_d2, b_d2 = eval_common.resolve_switch_pixels(81, 2, [9])
    assert sw_d2 == [33]
    assert b_d2 == [0, 33, 81]

    # D2 5s given default 60s switches must NOT return empty switches -> falls back to uniform split
    sw_d2_fb, b_d2_fb = eval_common.resolve_switch_pixels(81, 2, [40, 80, 120, 160, 200])
    assert sw_d2_fb == [40]
    assert b_d2_fb == [0, 40, 81]

    # D1 60s (957f, 6 prompts, block_size=3 -> eff [42,81,120,162,201] -> pixel [165,321,477,645,801])
    sw_d1, b_d1 = eval_common.resolve_switch_pixels(957, 6, [40, 80, 120, 160, 200])
    assert sw_d1 == [165, 321, 477, 645, 801]
    assert b_d1 == [0, 165, 321, 477, 645, 801, 957]

    # D4 180s (2877f, 6 prompts -> pixel [477,957,1437,1917,2397])
    sw_d4, b_d4 = eval_common.resolve_switch_pixels(2877, 6, [120, 240, 360, 480, 600])
    assert sw_d4 == [477, 957, 1437, 1917, 2397]
    assert b_d4 == [0, 477, 957, 1437, 1917, 2397, 2877]

    # Single prompt
    sw_sp, b_sp = eval_common.resolve_switch_pixels(81, 1, [40, 80, 120, 160, 200])
    assert sw_sp == [] and b_sp == [0, 81]


def test_vbench_aggregates_handles_strings_and_matches_swift_d1():
    # Include non-numeric 'video' key (regression test) and verify exact SWIFT D1 aggregates
    swift_row = {
        "video": "interactive_000.mp4",
        "subject_consistency": 90.5117,
        "background_consistency": 91.7108,
        "temporal_flickering": 98.1632,
        "motion_smoothness": 99.0151,
        "dynamic_degree": 31.0,
        "aesthetic_quality": 62.0815,
        "imaging_quality": 72.5033,
        "Transition_Smoothness (%)": 96.0542,
        "CLIP_Align_ViTL14 (%)": 27.6004,
        "CLIP_ViTB32_Compat (%)": 31.7319,
    }
    agg = eval_common.compute_vbench_aggregates(swift_row)
    assert abs(agg["LongLive_Q5 (%)"] - 81.9452) < 0.01
    assert abs(agg["Official_Q7 (%)"] - 80.0417) < 0.01
    assert abs(agg["NonDyn_6Mean (%)"] - 85.6642) < 0.01
    assert abs(agg["Interactive_Total_Avg_B32 (%)"] - 74.7524) < 0.01
    assert abs(agg["Interactive_Total_Avg (%)"] - 74.2934) < 0.01

    # Low dynamic_degree (1.0%) on 0..100 scale must NOT be treated as 100%
    low_dyn = dict(swift_row, dynamic_degree=1.0)
    agg_low = eval_common.compute_vbench_aggregates(low_dyn)
    assert agg_low["Official_Q7 (%)"] < agg["Official_Q7 (%)"] - 2.0


def test_prompt_loading_and_video_matching_across_d1_d2_d3_d4():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # D1 jsonl
        p_d1 = tmp / "d1.jsonl"
        p_d1.write_text(
            json.dumps({"prompts": ["a dog runs", "a dog sits"]}) + "\n"
            + json.dumps({"prompts": ["a cat jumps", "a cat sleeps"]}) + "\n",
            encoding="utf-8",
        )
        s_d1 = eval_common.load_story_prompts(p_d1)
        assert len(s_d1) == 2
        assert eval_common.match_prompts_for_video(Path("interactive_001_foo.mp4"), s_d1) == ["a cat jumps", "a cat sleeps"]

        # D2 pipe-separated txt
        p_d2 = tmp / "d2.txt"
        p_d2.write_text("A green leaf | A yellow leaf\nA fresh apple | A rotten apple\n", encoding="utf-8")
        s_d2 = eval_common.load_story_prompts(p_d2)
        assert eval_common.match_prompts_for_video(Path("dyna_000_leaf.mp4"), s_d2) == ["A green leaf", "A yellow leaf"]

        # D3 StoryEval dict json
        p_d3 = tmp / "d3.json"
        p_d3.write_text(
            json.dumps({
                "clip_0.mp4": {"prompt": "full story", "event_list": ["ev1", "ev2", "ev3"]},
            }),
            encoding="utf-8",
        )
        s_d3 = eval_common.load_story_prompts(p_d3)
        assert s_d3 == [["ev1", "ev2", "ev3"]]

        # D4 StreamAV-Bench json with Audio-only carry_prev
        p_d4 = tmp / "d4.json"
        p_d4.write_text(
            json.dumps([
                {
                    "id": "I-0001",
                    "initial_prompt": {"visual_prompt": "A chef chops onions"},
                    "updates": [
                        {"update_type": "Audio-only", "visual_prompt": ""},
                        {"update_type": "Audio-visual", "visual_prompt": "The chef pours broth"},
                    ],
                }
            ]),
            encoding="utf-8",
        )
        s_d4 = eval_common.load_story_prompts(p_d4, audio_only_policy="carry_prev")
        assert eval_common.match_prompts_for_video(Path("I-0001_chef.mp4"), s_d4) == [
            "A chef chops onions",
            "A chef chops onions",
            "The chef pours broth",
        ]


def test_temporal_flickering_boundary_metrics_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        vdir = tmp / "videos"
        odir = tmp / "out"
        # 81 frames, smooth slow brightness drift, with a deliberate scene switch jump at pixel frame 33 (latent 9)
        frames: List[np.ndarray] = []
        for t in range(81):
            if t < 33:
                val = 40 + (t % 4)
                img = np.full((64, 64, 3), val, dtype=np.uint8)
                img[:, :, 0] = min(255, val + 30)
            else:
                val = 190 + (t % 4)
                img = np.full((64, 64, 3), val, dtype=np.uint8)
                img[:, :, 2] = min(255, val + 30)
            frames.append(img)
        _write_synthetic_mp4(vdir / "dyna_000_test.mp4", frames, fps=16)

        try:
            res = temporal_flickering_ssim_hsv.evaluate_folder(
                vdir, out_dir=odir, switch_latent=[9], block_size=3, motion_stride=12
            )
            row = res["rows"][0]
            assert row["num_frames"] == 81
            assert 90.0 < row["temporal_flickering"] < 100.0
            assert row["Boundary_L1_Ratio"] > 5.0
            assert row["Transition_Smoothness (%)"] < 70.0
            assert row["Boundary_SSIM (%)"] < 80.0
            assert row["Hue_Shift_L1"] > 0.5
            assert (odir / "temporal_flickering_ssim_hsv_per_video.csv").is_file()
            assert (odir / "temporal_flickering_ssim_hsv_summary.json").is_file()
            assert (odir / "eval_control.log").is_file()
        finally:
            lg = logging.getLogger("temporal_flickering_ssim_hsv")
            for h in list(lg.handlers):
                lg.removeHandler(h)
                h.close()


def test_official_vbench_dino_and_musiq_transforms():
    # Official VBench dino_transform(224): aspect-preserving Resize(224) on 480x832 -> [N, 3, 224, 388]
    dummy = [np.zeros((480, 832, 3), dtype=np.uint8)]
    out = subject_consistency.dino_transform_official(dummy, n_px=224)
    assert out.shape[0] == 1 and out.shape[1] == 3 and min(out.shape[2], out.shape[3]) == 224 and out.shape[3] > out.shape[2]

    # Official VBench cosine clamp: negative similarities are clamped to 0.0
    feats = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]])
    # Pair 1: 0.5*(max(0,-1) + max(0,-1)) = 0.0; Pair 2: 0.5*(max(0,-1) + max(0,1)) = 0.5 -> mean 0.25 -> 25.0%
    score = subject_consistency.official_vbench_cosine_consistency(feats)
    assert abs(score - 25.0) < 1e-4

    # Official VBench MUSIQ preprocess_mode="longer": longer side -> 512, scaled to [0, 1]
    img = np.full((480, 832, 3), 128, dtype=np.uint8)
    m_out = imaging_quality_and_iq_drift._vbench_musiq_preprocess(img, preprocess_mode="longer")
    assert max(m_out.shape[2], m_out.shape[3]) == 512
    assert m_out.shape[3] == 512 and m_out.shape[2] == int(480 * (512.0 / 832.0))
    assert 0.45 < float(m_out.mean().item()) < 0.55
