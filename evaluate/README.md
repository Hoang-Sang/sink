# Offline Metric Evaluation Suite (`evaluate/` / `experiment/src/`)

Modular, strictly offline Python evaluation framework aligned with official [`Vchitect/VBench`](https://github.com/Vchitect/VBench) (`vbench/` + `vbench2_beta_long/`) and interactive streaming video generation benchmarks (`LongLive`, `MemFlow`, `Anchor-Forcing`, `MemRoPE`, `HotSwap`, `Residual Guidance`, `Pathwise-TTC`, `SWIFT`).

Every script:
- Accepts a **video folder path** (`--video-dir <path>`) containing `.mp4` clips.
- Loads all metric checkpoints **strictly offline** from `--ck-dir` (or `EVAL_CK_DIR`, auto-discovering `../ck`, `../checkpoints/metrics`, or `experiment/ck`).
- Supports **arbitrary interactive horizons & prompt formats** via `--switch-latent` and `--prompts-jsonl`:
  - **D1 Interactive 60s (6 prompts, 957f):** `--switch-latent 40,80,120,160,200` (`.jsonl`)
  - **D2 T2V-CompBench 5s (2 prompts, 81f):** `--switch-latent 9` (`.txt` / `.json`)
  - **D3 StoryEval 10s (multi-event, 161f):** `--switch-latent none` or auto uniform split (`.json`)
  - **D4 StreamAV-Bench 180s (6 prompts, 2877f):** `--switch-latent 120,240,360,480,600` (`.json` with `visual_prompt` + `carry_prev` on audio-only updates)
  - **D5/D6 Single-Prompt VBench 5s / MovieGenBench 30s–60s:** `--switch-latent none` (`.txt`)
- Prints a live **terminal progress bar with `%`, count, elapsed time, ETA, throughput (`vid/s`), and GPU VRAM**, while logging all control events to `<out_dir>/eval_control.log`.

---

## Official Code & Paper Alignment

| Metric Family | Official Source Verified | Exact Behavior Implemented |
| :--- | :--- | :--- |
| **VBench / VBench-Long (7 Dims + Overall Consistency)** | `Vchitect/VBench` (`vbench/` & `vbench2_beta_long/`) | `vbench_eval.py --engine official_vbench` / `official_vbench_long` invokes official `VBench` / `VBenchLong` directly with offline staged checkpoints (`w_inclip=0.5, w_clip2clip=0.5`, DINOv2 + DreamSim cross-clip, PyAV lossless `decord` shim, optional `--with-overall-consistency`). |
| **Subject & Background Consistency** | `Vchitect/VBench/vbench/{subject,background}_consistency.py` | `stride=1`, aspect-preserving `dino_transform(224)` (`antialias=False`, `dynamic_img_size=True`), `max(0.0, cos_sim)` per-pair clamp, plus `--vbench-long` 2s-clip fusion. |
| **Aesthetic & Imaging Quality (IQ-Drift)** | `Vchitect/VBench/vbench/{aesthetic,imaging}_quality.py` & HotSwap §8.4 | `stride=1`, LAION MLP `score / 10.0`, exact VBench `preprocess_mode="longer"` (`512` longer side), direct `pyiqa.archs.musiq_arch.MUSIQ`, and every-frame first 15% vs last 15% `IQ_Drop_FirstLast15` (`start - end`) + `IQ_Delta_EndMinusStart` (`end - start`) + `IQ_Drift_Abs`. |
| **Temporal Flickering, Boundary Continuity & Drift** | `Vchitect/VBench`, MemRoPE, Pathwise-TTC | Zero-weight pixel metrics: `temporal_flickering`, exact Wan2.1 causal-block switch `Boundary_SSIM (%)`, `Boundary_L1_Ratio` (vs 3-frame local pre-switch baseline), `Transition_Smoothness (%)` (2-frame pre vs 2-frame post L1 smoothness), 180-bin `Hue_Shift_L1`, and `Strided_Motion_L1`. |
| **CLIP-Align & CLIP-Dir** | HotSwap App. §8.1 (Eq. 8–9) & Residual Guidance Table 8 | `CLIP ViT-L/14`: **16 uniformly spaced frames including both endpoints** per segment; fps-aware windows `[t - 1s, t)` and `[t + 2s, t + 4s)` (with safe short-clip fallback for 5s clips). |
| **Edit Locality ($\Delta\text{CLIP-I}, \Delta\text{DINO}$)** | HotSwap App. §8.2 | 4 uniform frames in `[t - 1.0s, t - 0.5s)` and `[t + 0.5s, t + 1.0s)`, Grounding DINO highest-scoring box on middle frame of each window (old vs new content), **SAM 2.1 (Hiera-Tiny)** pixel masks, window-averaged L2-renormalized `CLIP ViT-L/14` & `DINO ViT-B/16` (VBench 224 transform). Strict fail-fast without `sam2`/`timm` unless `--allow-bbox-fallback` / `--allow-dinov2-fallback`. |
| **VLM Switch Achievement** | Residual Guidance Supp. §C.2–C.3 | `Qwen3-VL-8B-Instruct` comparing last pre-switch frame against sliding **2-chunk (8-frame, stride 1 chunk = 12 frames)** post-switch windows with exact next-token logit **`P(yes) = softmax([logit_yes, logit_no])[0] > 0.5`** + optional `--upper-bound-dir` normalization. |
| **Unintended BG Change (DreamSim)** | Residual Guidance Supp. §D.2 (Table 6) | `OWLv2` + **SAM 2.1 (Hiera-Tiny)** pixel masks comparing last pre-switch frame vs **switch chunk** (`Unintended_DreamSim_bg_Switch`) and mean across **4 post-switch chunks** (`Unintended_DreamSim_bg_Mean`). |

---

## Directory Layout

### Benchmark Suite Runners (`evaluate/`)
| Script | Purpose |
| :--- | :--- |
| `vbench_eval.py` | **Official VBench & VBench-Long 7-Dim Suite** (`--engine official_vbench \| official_vbench_long \| modular`, optional `--with-overall-consistency`): computes 7 VBench dims + `Official_Q7`, `LongLive_Q5`, `AF_Q6`, `NonDyn_6Mean`. |
| `interactive_60s_bench.py` | **Full Multi-Prompt Interactive Suite** (D1 60s / D2 5s / D3 10s / D4 180s): VBench-7 + `Boundary_SSIM` / `Boundary_L1_Ratio` / `Transition_Smoothness` / `Hue_Shift_L1` + `CLIP-L/14` (`Align`, `Tail`, `Drift`, `CLIP-Dir`, `ΔCLIP`) + `CLIP-B/32 Compat` + `MUSIQ IQ-Drop` + `Interactive_Total_Avg (%)` + optional `LPIPS`, `ViCLIP`, `Qwen3-VL-8B`. |
| `hotswap_locality_and_reentry.py` | **HotSwap Edit Locality + Entity Re-Entry Suite**: `CLIP-Dir`, `ΔCLIP-I`, `ΔDINO`, `Entity_ReEntry_DINOv2`, `IQ-Drop`, `Unintended_DreamSim_bg_Switch/Mean`. |
| `evaluate_all.py` | **Master Multi-Model CLI**: runs any suite (`fast_offline`, `vbench`, `interactive`, `locality`, `vlm`, `full`) on 1 or N folders and auto-exports CSV, JSON, Markdown, and a color-coded `.xlsx` report. |

### Individual Per-Metric Scripts (`evaluate/metrics/`)
| Script | Offline Checkpoint Folder in `--ck-dir` | Metrics Output |
| :--- | :--- | :--- |
| `subject_consistency.py` | `01_subject_consistency_dino/` | `subject_consistency` (DINO ViT-B/16), `subject_consistency_long` (VBench-Long DINOv2) |
| `background_consistency.py` | `02_background_consistency_clip_b32/` | `background_consistency`, `CLIP_ViTB32_Compat (%)` |
| `aesthetic_quality.py` | `03_aesthetic_quality_laion/` | `aesthetic_quality` |
| `imaging_quality_and_iq_drift.py` | `04_imaging_quality_musiq/` | `imaging_quality`, `IQ_Drop_FirstLast15`, `IQ_Delta_EndMinusStart`, `IQ_Drift_Abs` |
| `motion_smoothness.py` | `05_motion_smoothness_amt/` | `motion_smoothness` |
| `dynamic_degree.py` | `06_dynamic_degree_raft/` | `dynamic_degree` |
| `temporal_flickering_ssim_hsv.py` | `07_temporal_flickering_ssim_hsv/` *(0 weights)* | `temporal_flickering`, `Boundary_SSIM (%)`, `Boundary_L1_Ratio`, `Transition_Smoothness (%)`, `Hue_Shift_L1`, `Strided_Motion_L1` |
| `clip_align_and_switch_dir.py` | `08_prompt_switch_clip_vit_l14/` | `CLIP_Align_ViTL14`, `Tail_CLIP_Seg3to5`, `Text_Drift_Seg0_Seg5`, `CLIP_Dir_Switch`, `Delta_CLIP_Switch` |
| `viclip_score.py` | `09_video_text_viclip/` | `ViCLIP_Mean (%)`, `ViCLIP_Tail_Seg3to5 (%)`, `viclip_seg0..5` |
| `edit_locality_and_entity_reentry.py` | `10_edit_locality_grounding_dino/` + `11_edit_locality_sam2/` + `01` + `08` | `Delta_CLIP_I`, `Delta_DINO`, `Entity_ReEntry_DINOv2 (%)`, `Entity_Detect_Rate (%)` |
| `unintended_change_dreamsim.py` | `12_unintended_change_owlv2_dreamsim/` + `11_edit_locality_sam2/` | `Unintended_DreamSim_bg_Switch`, `Unintended_DreamSim_bg_Mean`, `DreamSim_CrossClip_Sim (%)` |
| `boundary_lpips.py` | `13_boundary_continuity_lpips/` | `Switch_Boundary_LPIPS`, `Chunk_tLPIPS`, `Strided_Motion_LPIPS` |
| `vlm_switch_achievement.py` | `14_vlm_judge_qwen3_vl_8b/` | `VLM_Switch_Achievement (%)`, `VLM_Mean_Max_P_Yes`, `VLM_Switch_Achievement_Normalized (%)` |

---

## Quickstart Commands

```bash
# Optional: point to your offline metric checkpoints directory once
export EVAL_CK_DIR=/path/to/experiment/ck

# 1. Official VBench 7-Dim or VBench-Long Suite (add --with-overall-consistency for single-prompt benchmarks)
python evaluate/vbench_eval.py \
  --video-dir /path/to/videos \
  --engine official_vbench_long

# 2. Full Interactive 60s Suite (D1: 6 prompts, switch latents 40,80,120,160,200)
python evaluate/interactive_60s_bench.py \
  --video-dir /path/to/videos \
  --prompts-jsonl prompts/interactive_benchmark.jsonl \
  --switch-latent 40,80,120,160,200 \
  --vbench-engine official_vbench_long \
  --with-lpips --with-viclip --with-vlm

# 3. D2 T2V-CompBench 5s (2 prompts, switch latent 9) or D4 StreamAV-Bench 180s (120,240,360,480,600)
python evaluate/interactive_60s_bench.py \
  --video-dir /path/to/d2_videos \
  --prompts-jsonl /path/to/dynamic_attr_prompts.txt \
  --switch-latent 9 \
  --vbench-engine official_vbench

# 4. HotSwap §8.2 Edit Locality + Entity Re-Entry (Grounding DINO + SAM 2.1 + DINO-B/16 + CLIP-L/14)
python evaluate/hotswap_locality_and_reentry.py \
  --video-dir /path/to/videos \
  --with-musiq --with-dreamsim

# 5. Multi-Model Side-by-Side Comparison -> CSV + JSON + Markdown + Formatted Excel
python evaluate/evaluate_all.py \
  --models Baseline=/path/to/baseline/videos Ours=/path/to/ours/videos \
  --suite interactive \
  --vbench-engine official_vbench_long \
  --out-dir /path/to/eval_compare
```
