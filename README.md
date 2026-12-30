# Entity Sink & Looped Spatial Readiness for Interactive Streaming Video Generation

Training-free KV-cache memory & spatial readiness framework for **interactive multi-prompt streaming video generation** on top of **Self-Forcing** and **LongLive** (Wan2.1-T2V-1.3B).

Modeled after the clean, single-backbone architecture of [MemRoPE](https://github.com/YoungRaeKimm/MemRoPE): **Self-Forcing** and **LongLive** share the exact same 825-tensor `CausalWanModel` inside `wan/`, differing only in their checkpoint/LoRA YAML configs (`configs/selfforcing/` vs `configs/longlive/`). No duplicated baseline repositories or runtime monkey-patching are required.

---

## Repository Layout

```text
.
├── configs/
│   ├── longlive/
│   │   ├── interactive_60s.yaml     # LongLive (base + LoRA rank-256) interactive 60s
│   │   └── single_60s.yaml          # LongLive single-prompt 60s
│   └── selfforcing/
│       ├── interactive_60s.yaml     # Self-Forcing DMD (EMA) interactive 60s
│       └── single_60s.yaml          # Self-Forcing single-prompt 60s
├── entity_sink/                     # Core training-free algorithm (backbone-agnostic)
│   ├── config.py                    # EntitySinkConfig + presets (spatial, looped_readiness, smooth_perspective, bridge_cut, cut_bridge, trust_region_cut)
│   ├── entity_bank.py               # Pre-RoPE Entity Bank, routing & active-only state
│   ├── looped_readiness.py          # Looped ConvNeXt-GRN Spatial Readiness Field
│   ├── region_guidance.py           # Background preservation mask & shot anchor
│   ├── rope_ragged.py               # Vectorized ragged 3D-RoPE, isotropic similarity scale & SDPA mask
│   └── text_entities.py             # Noun-chunk extraction, umT5 alignment & coreference
├── evaluate/                        # Offline metric evaluation suite (VBench/VBenchLong + Interactive/HotSwap/VLM)
│   ├── common.py                    # Offline checkpoint routing, PyAV shim, progress bar & multi-horizon switch utils
│   ├── vbench_eval.py               # Official VBench & VBench-Long 7-Dim (+ Overall Consistency) runner
│   ├── interactive_60s_bench.py     # Multi-prompt interactive suite (5s / 10s / 60s / 180s)
│   ├── hotswap_locality_and_reentry.py # HotSwap §8.2 Edit Locality + Entity Re-Entry + DreamSim(bg)
│   ├── evaluate_all.py              # Master multi-model CLI (exports CSV, JSON, Markdown & Excel)
│   ├── metrics/                     # 13 standalone per-metric offline evaluators
│   ├── README.md                    # Official paper alignment & CLI guide
│   └── requirements.txt             # Optional metric evaluator dependencies
├── pipeline/                        # Unified inference pipelines for both backbones
│   ├── causal_inference.py          # Single-prompt streaming pipeline
│   └── interactive_inference.py     # Multi-segment interactive pipeline + Entity Sink
├── prompts/
│   └── interactive_benchmark.jsonl  # Multi-prompt interactive story prompts
├── scripts/
│   ├── download_checkpoints.sh      # Downloads Wan2.1 + LongLive + Self-Forcing
│   ├── run_longlive.sh              # One-liner launcher for LongLive
│   └── run_selfforcing.sh           # One-liner launcher for Self-Forcing
├── tests/
│   ├── test_entity_sink.py          # Unit tests for EntityBank, Ragged RoPE & Looped GRN
│   ├── test_evaluate_metrics.py     # Unit tests for evaluate/ metric suite & offline checkpoint routing
│   └── test_unified_pipeline.py     # Unified CausalWanModel + Self-Forcing / LongLive tests
├── utils/                           # Clean inference-only utilities
│   ├── checkpoint.py                # Unified Self-Forcing EMA & LongLive LoRA loader
│   ├── dataset.py                   # Text (.txt) & Interactive (.jsonl) datasets
│   ├── lora_utils.py                # PEFT LoRA targeting CausalWanAttentionBlock
│   ├── memory.py                    # CPU-safe memory & dynamic swap helpers
│   ├── misc.py                      # Seeding utilities
│   ├── scheduler.py                 # FlowMatchScheduler
│   └── wan_wrapper.py               # Unified WanTextEncoder, WanVAEWrapper, WanDiffusionWrapper
├── wan/                             # Single unified Wan2.1-T2V-1.3B backbone
│   ├── configs/
│   ├── distributed/
│   ├── modules/
│   │   ├── attention.py             # FlashAttn + dtype-safe SDPA fallback (BF16/FP16/CPU)
│   │   ├── causal_model.py          # Unified CausalWanModel with native Entity Sink KV path
│   │   └── ...
│   └── utils/
├── inference.py                     # Unified CLI entrypoint (Self-Forcing & LongLive)
└── requirements.txt
```

---

## Supported Base Models

Both backbones run through the exact same `wan/modules/causal_model.py`, `pipeline/`, and `inference.py`:

| Base Model | Config Folder | Checkpoint | LoRA (`rank=256`) | `use_ema` | `sink_size` | Default RoPE Mode |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Self-Forcing** | `configs/selfforcing/` | `checkpoints/self_forcing_dmd.pt` | — | `true` | `0` | `relativistic` |
| **LongLive** | `configs/longlive/` | `checkpoints/longlive_base.pt` + `lora.pt` | Yes | `false` | `3` | `native_absolute` |

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
# Optional (recommended on Ampere/Hopper GPUs):
pip install flash-attn --no-build-isolation
```

### 2. Download Checkpoints

```bash
bash scripts/download_checkpoints.sh
```

### 3. Run Inference

**Self-Forcing + Looped Readiness (60s Interactive):**
```bash
python inference.py \
    --config_path configs/selfforcing/interactive_60s.yaml \
    --arm looped_readiness \
    --start_idx 0 --end_idx 5
```

**LongLive + Looped Readiness (60s Interactive):**
```bash
python inference.py \
    --config_path configs/longlive/interactive_60s.yaml \
    --arm looped_readiness \
    --start_idx 0 --end_idx 5
```

**Matched Baseline / Ablation Arms** (same unified code & seed):
- `--arm stock`: Unmodified Self-Forcing or LongLive baseline
- `--arm empty_bank`: Pre-RoPE cache pipeline with entity injection suppressed (causal control)
- `--arm entity_sink`: Spatial-aware Pre-RoPE Entity Bank + Late-Step Identity Gate
- `--arm looped_readiness`: Entity Sink + Training-free Looped ConvNeXt-GRN Spatial Readiness Field (active-only)
- `--arm smooth_perspective`: v3 (`sin²θ` switch ramp + bridge-preserved recache + isotropic scale RoPE + static backdrop filter + clean-anchored `t=750`)
- `--arm bridge_cut`: v4 (Bridge-1 switch flush + peak-normalized entity contour + isotropic scale RoPE + static backdrop filter + clean-anchored `t=750`)
- `--arm cut_bridge`: v5 control (clean `sf-cut-100` `601d9cc` core + Bridge-1 switch flush, unmasked FlashAttn, 6 slots + dormant re-entry)
- `--arm trust_region_cut`: v5 full (`cut_bridge` + zero-parameter Cross-Attention Switch Trust-Region Proximal Projection at `t=1000, 750`)

Add `--low_memory` on <24 GB GPUs (e.g., T4 / L4) to keep umT5-XXL on CPU via meta+mmap loading and enable chunked VAE decoding.

---

## Offline Metric Evaluation (`evaluate/`)

Run official VBench / VBench-Long, interactive prompt-switch continuity (`Boundary_SSIM`, `Boundary_L1_Ratio`, `Transition_Smoothness`), CLIP ViT-L/14 (`CLIP-Align`, `CLIP-Dir`), HotSwap Edit Locality (`Grounding DINO + SAM 2.1`), Entity Re-Entry (`DINOv2`), `ViCLIP`, `LPIPS`, and `Qwen3-VL-8B` Switch Achievement strictly offline:

```bash
export EVAL_CK_DIR=/path/to/metric_checkpoints
python evaluate/interactive_60s_bench.py \
    --video-dir /path/to/generated/videos \
    --prompts-jsonl prompts/interactive_benchmark.jsonl \
    --switch-latent 40,80,120,160,200 \
    --vbench-engine official_vbench_long
```

See [evaluate/README.md](evaluate/README.md) for all 13 standalone metric scripts and multi-model Excel export (`evaluate/evaluate_all.py`).

---

## Run Unit Tests (CPU)

```bash
pytest -v
```
