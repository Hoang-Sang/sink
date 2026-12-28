#!/bin/bash
# Download unified checkpoints for Self-Forcing & LongLive inference (MemRoPE convention).
# Downloads into checkpoints/:
#   1. checkpoints/Wan2.1-T2V-1.3B/
#   2. checkpoints/longlive_base.pt + checkpoints/lora.pt
#   3. checkpoints/ema_model.pt (SOTAMak1r/Infinite-Forcing) & checkpoints/self_forcing_dmd.pt

set -e

CKPT_DIR="${1:-checkpoints}"
mkdir -p "$CKPT_DIR"

echo "=== 1. Downloading Wan2.1-T2V-1.3B base model ==="
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Wan-AI/Wan2.1-T2V-1.3B', local_dir='$CKPT_DIR/Wan2.1-T2V-1.3B')
"

echo "=== 2. Downloading LongLive base + LoRA checkpoints ==="
python -c "
from huggingface_hub import hf_hub_download
for filename in ['models/longlive_base.pt', 'models/lora.pt']:
    hf_hub_download(
        repo_id='Efficient-Large-Model/LongLive-1.3B',
        filename=filename,
        local_dir='$CKPT_DIR',
    )
"
mv -f "$CKPT_DIR/models/longlive_base.pt" "$CKPT_DIR/"
mv -f "$CKPT_DIR/models/lora.pt" "$CKPT_DIR/"
rmdir "$CKPT_DIR/models" 2>/dev/null || true

echo "=== 3. Downloading Self-Forcing / Infinite-Forcing checkpoints ==="
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='SOTAMak1r/Infinite-Forcing',
    filename='ema_model.pt',
    local_dir='$CKPT_DIR',
)
hf_hub_download(
    repo_id='gdhe17/Self-Forcing',
    filename='checkpoints/self_forcing_dmd.pt',
    local_dir='$CKPT_DIR',
)
"
mv -f "$CKPT_DIR/checkpoints/self_forcing_dmd.pt" "$CKPT_DIR/"
rmdir "$CKPT_DIR/checkpoints" 2>/dev/null || true

echo "=== All checkpoints ready in $CKPT_DIR/ ==="
