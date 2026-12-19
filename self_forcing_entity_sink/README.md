# Self-Forcing + Elastic Compositional Entity Sink

Plug-and-play, training-free integration of **Elastic Compositional Entity Sink** onto **Self-Forcing** (`d:\paper\generate_video\code\Self-Forcing\`) with **zero modifications** to the Self-Forcing repo.

## Why This Matters
Enables a **100% fair, same-backbone comparison** on identical `Self-Forcing` (`Wan2.1-T2V-1.3B`) weights:
- `Self-Forcing` (baseline FIFO)
- `Self-Forcing + Infinity-RoPE` (training-free)
- `Self-Forcing + MemRoPE` (training-free)
- **`Self-Forcing + Entity Sink (Ours)`** (training-free, strict iso-budget `<= C_max`)

## Quick Usage
```python
from self_forcing_entity_sink import SelfForcingEntitySinkRunner
from entity_sink.config import EntitySinkConfig

runner = SelfForcingEntitySinkRunner(pipeline, cfg=EntitySinkConfig(b_ent=1560, b_dorm=2400))
with runner:
    video = runner.inference_interactive(
        noise=noise,
        text_prompts_list=[[p] for p in prompts_6],
        switch_frame_indices=[40, 80, 120, 160, 200],
    )
```

Or via CLI:
```bash
python run_interactive.py --checkpoint_path ../Self-Forcing/checkpoints/self_forcing_dmd.pt --use_ema --num_videos 100
```
