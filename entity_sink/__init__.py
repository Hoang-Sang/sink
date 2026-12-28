"""Training-Free Entity Sink & Looped ConvNeXt-GRN Spatial Readiness core package."""

from .config import EntitySinkConfig
from .entity_bank import EntityBank, EntityRecord, EntityView
from .looped_readiness import (
    advect_map_2d,
    compute_prompt_diff_weights,
    compute_soft_centroid_2d,
    grn_2d_competition,
    looped_grn_propagate,
)
from .region_guidance import (
    background_anchor_statistics,
    background_preservation_mask,
    stabilize_background_appearance,
)
from .rope_ragged import (
    apply_ragged_3d_rope,
    build_region_gated_attn_mask,
    compute_spatial_box,
    make_contiguous_frame_rope_indices,
    make_trimmed_local_rope_indices,
    remap_spatial_indices,
)

__all__ = [
    "EntitySinkConfig",
    "EntityBank",
    "EntityRecord",
    "EntityView",
    "looped_grn_propagate",
    "grn_2d_competition",
    "compute_soft_centroid_2d",
    "advect_map_2d",
    "compute_prompt_diff_weights",
    "background_preservation_mask",
    "background_anchor_statistics",
    "stabilize_background_appearance",
    "apply_ragged_3d_rope",
    "build_region_gated_attn_mask",
    "compute_spatial_box",
    "make_contiguous_frame_rope_indices",
    "make_trimmed_local_rope_indices",
    "remap_spatial_indices",
]
