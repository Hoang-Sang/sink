"""Configuration dataclass for Paper 2 Elastic Compositional Entity Sink."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class EntitySinkConfig:
    """Hyperparameters and policy switches for Elastic Compositional Entity Sink."""

    # Wan2.1-T2V-1.3B / Anchor-Forcing geometry
    c_max: int = 18720            # 12 latent frames * 1560 tokens/frame
    frame_seqlen: int = 1560      # 30 * 52 spatial patches
    grid_h: int = 30
    grid_w: int = 52
    sink_frames: int = 3          # 4680 tokens
    local_attn_size: int = 12
    rope_max_frames: int = 21     # Wan2.1 native temporal RoPE span [0..20]

    # Dual iso-attention-budget ceilings (v2 spec Section 4.1)
    b_ent: int = 1560             # Max active entity bank tokens (masked out of K_local)
    b_dorm: int = 2400            # Max dormant entity tokens (= k_max_dormant * m_max = 4 * 600)
    k_max_dormant: int = 4        # Max simultaneous dormant entities

    # Bounded quota allocation & adaptive foreground mask (Sections 4.4 & 4.5)
    m_min: int = 150
    m_max: int = 600
    m_default: int = 300
    kappa_mask: float = 1.0       # Adaptive mask threshold: S > mu_S + kappa_mask * sigma_S
    enable_intra_segment_activation: bool = True  # Promote candidate once f* leaves K_local
    track_p0_entities: bool = True                # Also track P_0 spans (s_max = 0) beyond frames 0..2

    # Birth & persistence thresholds (Section 3.2 & 3.5)
    tau_birth: float = 0.35
    tau_ref: float = 0.50
    w_lo: float = 0.15
    w_hi: float = 0.65
    w_coref: float = 0.85         # Calibrated coreference confidence (< 1.0 to avoid dominance over lexical matches)
    mu_contrast: float = 0.5      # Contrastive suppression weight on non-entity prompt tokens

    # Two-pass cross-attention probing & clean K/V capture (Section 3.3)
    probe_layers: Tuple[int, ...] = tuple(range(10, 20))
    probe_step_idx: int = 2       # Captures at t=500 in [1000, 750, 500, 250]

    # RoPE & Anchor-Forcing integration flags
    rope_mode: str = "auto"             # "auto" (backbone-native) | "native_absolute" (LongLive) | "relativistic" (Infinity-RoPE)
    rope_slot_mode: str = "per_entity"  # "per_entity" (Mode B: slots 3..11) or "shared" (Mode A: slot 3)
    replace_prompt_cache: bool = True   # True => replace Anchor-Forcing's 4680-token prompt_cache with K_entity^act
    disable_recache_after_switch: bool = False
    use_p1_sink_masking: bool = False   # False => keep K_sink untouched (safe default)
    enable_coref: bool = True
    enable_shot_presence_filter: bool = True
    device_offload_dormant: bool = False  # Optional CPU offload for dormant tensors

    # Controlled ablation & Layer-1 Spatial-Aware Entity Sink switches
    empty_bank_control: bool = False      # True => suppress entity K/V injection (empty-bank causal control)
    dedup_by_full_name: bool = False      # True => distinguish same-head instances (e.g. "woman in red" vs "woman in blue")
    max_views_per_entity: int = 1         # >1 => store multi-view keyframes per entity within B_ent
    view_diversity_cos_thresh: float = 0.85  # Add a new view when cosine sim to stored views is below this threshold
    enable_spatial_rope_remap: bool = False  # True => remap saved (h,w) from B_src -> B_tgt before 3D-RoPE
    enable_region_gated_mask: bool = False   # True => SDPA region mask isolating co-occurring entity keys
    region_mask_dilate: int = 2              # Latent patch dilation around each target box for smooth blending
    mask_background_from_entities: bool = True  # Block background queries from attending to character keys
    entity_inject_from_step: int = 0         # Timestep-scheduled injection (e.g., 2 => skip t=1000,750; paint at t=500,250)
    entity_inject_clean_pass: bool = True    # Keep entity KV active during t=0 clean context pass
    enable_adaptive_switch: bool = False     # True => 2-mode switch (CONTINUOUS vs CAMERA_CUT local KV flush)
    force_camera_cut_on_switch: bool = False # True => always flush K_local at every prompt switch (when adaptive switch is on)
    camera_cut_sim_thresh: float = 0.70      # Trigger CAMERA_CUT when cos(prev_prompt_emb, cur_prompt_emb) < thresh
    camera_cut_on_disjoint_cast: bool = True # Trigger CAMERA_CUT when active entity sets have zero overlap
    flush_sink_on_camera_cut: bool = False   # Optional: also flush K_sink on hard camera/scene cuts
    switch_bridge_frames: int = 0            # >0 (e.g. 1): keep last N local frames as smooth camera bridge on camera_cut
    mute_sink_before_step: int = 0           # >0 (e.g. 1): mute static K_sink at early motion step (t=1000) to boost smooth dynamics
    # SVD-guided Foreground Selection, Rank-1 Sink Release & Dynamic 2D Re-Anchoring
    use_svd_leverage_selection: bool = False # True => combine cross-attn with Pre-RoPE SVD leverage scores to select diverse patches
    svd_leverage_rank: int = 8               # Truncated SVD rank r for leverage score computation
    svd_leverage_weight: float = 0.5         # Blend weight w in (1-w)*cross_attn + w*leverage_score
    use_svd_rank1_sink_release: bool = False # True => keep Rank-1 global anchor in K_sink and attenuate rank>=2 background after seg 0
    svd_bg_sink_alpha: float = 0.25          # Attenuation factor alpha in [0, 1] for rank>=2 K_sink components
    auto_2d_reanchor: bool = False           # True => dynamically update entity target_box from t=500 cross-attention when no shot_plan box is set

    # Extra tracking
    boilerplate_nouns: Tuple[str, ...] = field(default=(
        "air", "moment", "background", "foreground", "frame", "scene", "atmosphere",
        "lighting", "light", "shadow", "shadows", "camera", "shot", "view", "angle",
        "sound", "silence", "distance", "way", "time", "side", "end", "source",
        "expression", "gesture", "picture", "tension", "afternoon", "day", "night",
    ))

    def validate(self) -> None:
        if self.rope_mode not in ("auto", "native_absolute", "relativistic"):
            raise ValueError(f"Invalid rope_mode: {self.rope_mode}")
        if self.rope_slot_mode not in ("per_entity", "shared"):
            raise ValueError(f"Invalid rope_slot_mode: {self.rope_slot_mode}")
        if self.m_min <= 0 or self.m_max < self.m_min:
            raise ValueError(f"Invalid quota bounds: m_min={self.m_min}, m_max={self.m_max}")
        if self.grid_h * self.grid_w != self.frame_seqlen:
            raise ValueError("grid_h * grid_w must equal frame_seqlen")
        if self.b_ent > self.c_max - self.sink_frames * self.frame_seqlen:
            raise ValueError("b_ent exceeds rolling cache capacity")
        if self.max_views_per_entity < 1:
            raise ValueError(f"max_views_per_entity must be >= 1, got {self.max_views_per_entity}")
        if self.entity_inject_from_step < 0:
            raise ValueError(f"entity_inject_from_step must be >= 0, got {self.entity_inject_from_step}")
        if self.region_mask_dilate < 0:
            raise ValueError(f"region_mask_dilate must be >= 0, got {self.region_mask_dilate}")
        if not (-1.0 <= self.camera_cut_sim_thresh <= 1.0):
            raise ValueError(f"camera_cut_sim_thresh must be in [-1, 1], got {self.camera_cut_sim_thresh}")
        if self.switch_bridge_frames < 0:
            raise ValueError(f"switch_bridge_frames must be >= 0, got {self.switch_bridge_frames}")
        if self.mute_sink_before_step < 0:
            raise ValueError(f"mute_sink_before_step must be >= 0, got {self.mute_sink_before_step}")
        if self.svd_leverage_rank < 1:
            raise ValueError(f"svd_leverage_rank must be >= 1, got {self.svd_leverage_rank}")
        if not (0.0 <= self.svd_leverage_weight <= 1.0):
            raise ValueError(f"svd_leverage_weight must be in [0, 1], got {self.svd_leverage_weight}")
        if not (0.0 <= self.svd_bg_sink_alpha <= 1.0):
            raise ValueError(f"svd_bg_sink_alpha must be in [0, 1], got {self.svd_bg_sink_alpha}")

    @classmethod
    def spatial_default(cls, **overrides) -> "EntitySinkConfig":
        """Preset enabling all Layer-1 training-free spatial-aware KV mechanisms."""
        defaults = dict(
            dedup_by_full_name=True,
            max_views_per_entity=2,
            enable_spatial_rope_remap=True,
            enable_region_gated_mask=True,
            region_mask_dilate=2,
            mask_background_from_entities=True,
            entity_inject_from_step=2,
            entity_inject_clean_pass=False,
            enable_adaptive_switch=True,
        )
        defaults.update(overrides)
        return cls(**defaults)
