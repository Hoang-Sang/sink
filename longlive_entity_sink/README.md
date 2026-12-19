# LongLive + Elastic Compositional Entity Sink

Plug-and-play, training-free integration of **Elastic Compositional Entity Sink** onto **LongLive** (`d:\paper\generate_video\code\LongLive\LongLive1.0\`) with **zero modifications** to the LongLive repo.

## Why This Matters
Enables a **100% fair, same-backbone comparison** on identical `LongLive` (`Wan2.1-T2V-1.3B`) weights:
- `LongLive` (baseline)
- `LongLive + MemRoPE` (training-free)
- **`LongLive + Entity Sink (Ours)`** (training-free, strict iso-budget `<= 18,720` tokens)

## Quick Usage
```python
from longlive_entity_sink import LongLiveEntitySinkRunner
from entity_sink.config import EntitySinkConfig

runner = LongLiveEntitySinkRunner(pipeline, cfg=EntitySinkConfig(b_ent=1560, b_dorm=2400))
with runner:
    video = runner.inference(
        noise=noise,
        text_prompts_list=[[p] for p in prompts_6],
        switch_frame_indices=[40, 80, 120, 160, 200],
    )
```

Or via CLI:
```bash
python run_interactive.py --num_videos 100 --output_dir ./output_longlive_entity_sink
```
