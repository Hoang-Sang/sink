"""Paper 2: Elastic Compositional Entity Sink plug-and-play module for Anchor-Forcing."""

from .config import EntitySinkConfig
from .entity_bank import EntityBank, EntityRecord
from .af_patch import EntitySinkRunner, patch_anchor_forcing_pipeline
from .loader import (
    LowMemWanTextEncoder,
    install_sdpa_dtype_safe_fallback,
    load_anchor_forcing_pipeline,
    run_baseline_interactive,
    save_video_mp4_safe,
    select_model_dtype,
)

__all__ = [
    "EntitySinkConfig",
    "EntityBank",
    "EntityRecord",
    "EntitySinkRunner",
    "patch_anchor_forcing_pipeline",
    "LowMemWanTextEncoder",
    "install_sdpa_dtype_safe_fallback",
    "load_anchor_forcing_pipeline",
    "run_baseline_interactive",
    "save_video_mp4_safe",
    "select_model_dtype",
]
