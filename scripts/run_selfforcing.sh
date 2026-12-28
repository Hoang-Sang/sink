#!/bin/bash
# Run unified inference on Self-Forcing backbone
# Usage: bash scripts/run_selfforcing.sh [config] [arm] [start_idx] [end_idx]

CONFIG=${1:-configs/selfforcing/interactive_60s.yaml}
ARM=${2:-looped_readiness}
START=${3:-0}
END=${4:-5}

python inference.py \
    --config_path "$CONFIG" \
    --arm "$ARM" \
    --start_idx "$START" \
    --end_idx "$END"
