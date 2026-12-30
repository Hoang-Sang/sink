"""Configuration dataclass for Paper 2 Elastic Compositional Entity Sink."""

from dataclasses import dataclass, field
from typing import Tuple

LEGACY_COMPACT_BOILERPLATE_NOUNS: Tuple[str, ...] = (
    "air", "moment", "background", "foreground", "frame", "scene", "atmosphere",
    "lighting", "light", "shadow", "shadows", "camera", "shot", "view", "angle",
    "sound", "silence", "distance", "way", "time", "side", "end", "source",
    "expression", "gesture", "picture", "tension", "afternoon", "day", "night",
)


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
    # Optional spectral reranking at the existing patch quota.
    use_svd_leverage_selection: bool = False
    auto_2d_reanchor: bool = False           # True => dynamically update entity target_box from t=500 cross-attention when no shot_plan box is set
    # Looped ConvNeXt-GRN Spatial Readiness Field (no SVD, active-only without dormant sleep)
    use_looped_readiness: bool = False       # True => 7x7 feature-affinity looped propagation + GRN + surgical switch eviction
    active_only_no_dormant: bool = False     # True => active-only entity bank (do not park absent entities in dormant sleep)
    looped_switch_blocks: int = 1            # Post-switch blocks applying noise-scheduled r(t)=(5,3,0,0) local eviction
    readiness_preserve_recent_frames: int = 1  # Keep immediate bridge frame (tk-1) 100% intact in K_local for smooth motion
    readiness_mask_sink_t1000: bool = True     # Attenuate conflicted foreground patches in K_sink at t=1000 only to stop Frame-0 snap-back
    use_continuous_switch_attenuation: bool = False  # True => continuous self-calibrated 1D logit damping (replaces binary token eviction)
    use_soft_contour_lse_gating: bool = False        # True => Split FlashAttn-2 + Online LSE-Merge with soft cross-attention contour weights
    enable_zero_lag_t750_reanchor: bool = False      # True => live per-frame t=750 localization + velocity physical corridor (zero 1-block lag)
    clean_anchored_t750_reanchor: bool = False       # True => clean t=0 owns persistent contour/vel/box; t=750 only predicts stateless per-frame offset
    reanchor_probe_layers: Tuple[int, ...] = ()      # Optional compact subset of mid-semantic layers tapped at t=750 (empty => probe_layers)
    scale_switch_attenuation_by_rho: bool = False    # True => scale switch logit bias by orthogonal prompt energy sin^2(theta) * (t/T)^2 * (1-exp(-dt/2))
    preserve_bridge_on_recache: bool = False         # True => preserve exact pre-switch bridge frame (tk-1) K_raw/V across _recache_after_switch
    use_isotropic_scale_rope: bool = False           # True => uniform-scale isotropic similarity RoPE remap (far=small, near=big, zero aspect distortion)
    peak_normalize_contour: bool = False             # True => normalize each entity's per-frame contour map by its peak so core patches get 0-penalty attention
    filter_static_backdrop_entities: bool = False    # True => pure visual Sink-Novelty static-backdrop gate (skips Frame-0 static scenery redundant with K_sink)
    static_sink_novelty_thresh: float = 0.15         # Vocabulary-free visual threshold: V cosine change vs Frame-0 below this => static backdrop
    enable_switch_trust_region: bool = False         # True => zero-parameter cross-attn proximal pull-back clamping switch explosion energy on existing content
    switch_trust_region_steps: Tuple[int, ...] = (0, 1)  # Denoising step indices applying Switch Trust-Region pull-back (t=1000, t=750)
    max_active_entities: int = 3               # Matches the 3 dedicated entity RoPE slots [S, S+1, S+2] (zero slot collisions)
    min_candidate_role_priority: float = 0.55  # Filter low-salience locative/background phrases out of Entity Bank

    # Optional user-supplied backdrop noun filter (empty by default so v3 relies purely on visual Sink-Novelty, zero hardcoded scenery words!)
    backdrop_surface_nouns: Tuple[str, ...] = field(default=())

    # Extra tracking: abstract / static scene container nouns already anchored by K_sink
    boilerplate_nouns: Tuple[str, ...] = field(default=(
        "air", "moment", "background", "foreground", "frame", "scene", "atmosphere",
        "lighting", "light", "shadow", "shadows", "camera", "shot", "view", "angle",
        "sound", "sounds", "silence", "noise", "distance", "way", "time", "side",
        "end", "source", "expression", "gesture", "picture", "tension", "afternoon",
        "day", "night", "morning", "evening", "detail", "work", "edge", "corner",
        "surface", "sky", "horizon", "wall", "floor", "ceiling", "ground", "room",
        "alley", "alleyway", "hallway", "street", "path", "trail", "field", "forest",
        "park", "kitchen", "chamber", "gymnasium", "mansion", "studio", "classroom",
        "boardroom", "apartment", "square", "cityscape", "landscape", "environment",
        "setting", "location", "world", "sunlight", "torchlight", "darkness",
        "water", "sea", "river", "wind", "rain", "snow", "smoke", "spark", "sparks",
        "dust", "beam", "guidance", "pride", "relief", "approval", "validation",
        "anxiety", "fear", "shock", "awe", "curiosity", "concentration",
        "encouragement", "success", "mission", "encounter", "routine", "technique",
        "advice", "word", "words", "pause", "flicker", "wave", "base", "row",
        "spot", "place", "area", "space", "center", "top", "bottom", "front", "back",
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
        if self.looped_switch_blocks < 0:
            raise ValueError(f"looped_switch_blocks must be >= 0, got {self.looped_switch_blocks}")
        if self.readiness_preserve_recent_frames < 0:
            raise ValueError(
                f"readiness_preserve_recent_frames must be >= 0, got {self.readiness_preserve_recent_frames}"
            )
        if self.max_active_entities < 1:
            raise ValueError(f"max_active_entities must be >= 1, got {self.max_active_entities}")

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

    @classmethod
    def looped_readiness_default(cls, **overrides) -> "EntitySinkConfig":
        """Preset v1 (verified on D2 @ c7f20b9): adaptive continuous KV switch attenuation, dual-view Entity KV, and Split-LSE."""
        defaults = dict(
            use_looped_readiness=True,
            use_continuous_switch_attenuation=True,
            use_soft_contour_lse_gating=True,
            enable_zero_lag_t750_reanchor=False,
            active_only_no_dormant=True,
            b_dorm=0,
            k_max_dormant=0,
            use_svd_leverage_selection=False,
            looped_switch_blocks=1,
            readiness_preserve_recent_frames=1,
            readiness_mask_sink_t1000=True,
            auto_2d_reanchor=True,
            max_active_entities=3,
            min_candidate_role_priority=0.55,
        )
        defaults.update(overrides)
        return cls.spatial_default(**defaults)

    @classmethod
    def zero_lag_corridor_default(cls, **overrides) -> "EntitySinkConfig":
        """Preset v2 (opt-in): v1 Looped Readiness + Zero-Lag per-frame t=750 localization & Physical Motion Corridor."""
        defaults = dict(enable_zero_lag_t750_reanchor=True)
        defaults.update(overrides)
        return cls.looped_readiness_default(**defaults)

    @classmethod
    def smooth_perspective_default(cls, **overrides) -> "EntitySinkConfig":
        """Preset v3 (flicker-free + perspective-scaled + clean-anchored):
        1. Orthogonal-energy sin^2(theta) smooth switch ramp + untouched K_sink + bridge-preserved recache.
        2. Aspect-preserving isotropic similarity RoPE remap (far objects shrink, near objects grow naturally).
        3. Static backdrop surface filtering so foreground characters/props keep all 3 Entity Bank slots.
        4. Clean t=0 persistent anchoring + fast 4-layer stateless t=750 per-frame corridor (<3% overhead).
        """
        defaults = dict(
            readiness_mask_sink_t1000=False,
            scale_switch_attenuation_by_rho=True,
            preserve_bridge_on_recache=True,
            use_isotropic_scale_rope=True,
            filter_static_backdrop_entities=True,
            enable_zero_lag_t750_reanchor=True,
            clean_anchored_t750_reanchor=True,
            reanchor_probe_layers=(12, 14, 16, 18),
        )
        defaults.update(overrides)
        return cls.looped_readiness_default(**defaults)

    @classmethod
    def bridge_cut_default(cls, **overrides) -> "EntitySinkConfig":
        """Preset v4 (Bridge-1 Switch Flush + Peak-Normalized Entity Contour + v3 Perspective/Backdrop):
        1. Flushes stale older local frames at prompt switches while strictly preserving 1 newest bridge frame
           (`force_camera_cut_on_switch=True`, `switch_bridge_frames=1`), eliminating `f_switch` ghost/blur
           jumps while giving `K_sink + K_entity` strong attention share to prevent 60s drift/hallucination.
        2. Peak-normalizes each entity's per-frame contour map (`peak_normalize_contour=True`) so the
           character core receives full unattenuated attention (`log(1.0) = 0.0`) while suppressing BG leak.
        3. Inherits v3's isotropic similarity 3D-RoPE, pure-visual Sink-Novelty backdrop gate, and
           clean-anchored fast 4-layer `t=750` tracking.
        """
        defaults = dict(
            force_camera_cut_on_switch=True,
            switch_bridge_frames=1,
            peak_normalize_contour=True,
        )
        defaults.update(overrides)
        return cls.smooth_perspective_default(**defaults)

    @classmethod
    def cut_bridge_default(cls, **overrides) -> "EntitySinkConfig":
        """Preset v5-control: exact rock-solid `sf-cut-100` (601d9cc) Pre-RoPE Entity Sink core
        (unmasked FlashAttn, 6 active slots + dormant re-entry, compact boilerplate preserving scene/costume anchors,
        zero RoPE teleporting / t=750 mask jitter) + ONLY `switch_bridge_frames=1` to eliminate `f_switch` ghost blur.
        """
        defaults = dict(
            force_camera_cut_on_switch=True,
            switch_bridge_frames=1,
            max_active_entities=6,
            min_candidate_role_priority=0.0,
            boilerplate_nouns=LEGACY_COMPACT_BOILERPLATE_NOUNS,
            b_dorm=1560,
            k_max_dormant=4,
            active_only_no_dormant=False,
            use_looped_readiness=False,
            use_continuous_switch_attenuation=False,
            use_soft_contour_lse_gating=False,
            auto_2d_reanchor=False,
            enable_zero_lag_t750_reanchor=False,
            use_isotropic_scale_rope=False,
            filter_static_backdrop_entities=False,
            peak_normalize_contour=False,
            enable_switch_trust_region=False,
        )
        defaults.update(overrides)
        return cls.spatial_default(**defaults)

    @classmethod
    def trust_region_cut_default(cls, **overrides) -> "EntitySinkConfig":
        """Preset v5 (Switch Trust-Region Cut): clean `cut_bridge_default` (`sf-cut-100` core + Bridge-1)
        + zero-parameter Cross-Attention Switch Trust-Region Proximal Projection at `t=1000, 750` clamping
        new-prompt explosion energy on existing characters & background while leaving new objects unrestricted.
        """
        defaults = dict(
            enable_switch_trust_region=True,
            switch_trust_region_steps=(0, 1),
        )
        defaults.update(overrides)
        return cls.cut_bridge_default(**defaults)

    @classmethod
    def from_dict(cls, cfg_dict: dict | None = None, preset: str | None = None, **overrides) -> "EntitySinkConfig":
        """Construct an EntitySinkConfig from a YAML mapping and optional preset name."""
        merged = dict(cfg_dict or {})
        merged.pop("preset", None)
        if "probe_layers" in merged and isinstance(merged["probe_layers"], list):
            merged["probe_layers"] = tuple(int(x) for x in merged["probe_layers"])
        if "reanchor_probe_layers" in merged and isinstance(merged["reanchor_probe_layers"], list):
            merged["reanchor_probe_layers"] = tuple(int(x) for x in merged["reanchor_probe_layers"])
        if "switch_trust_region_steps" in merged and isinstance(merged["switch_trust_region_steps"], list):
            merged["switch_trust_region_steps"] = tuple(int(x) for x in merged["switch_trust_region_steps"])
        if "boilerplate_nouns" in merged and isinstance(merged["boilerplate_nouns"], list):
            merged["boilerplate_nouns"] = tuple(str(x) for x in merged["boilerplate_nouns"])
        if "backdrop_surface_nouns" in merged and isinstance(merged["backdrop_surface_nouns"], list):
            merged["backdrop_surface_nouns"] = tuple(str(x) for x in merged["backdrop_surface_nouns"])
        merged.update(overrides)
        preset_name = preset or (cfg_dict or {}).get("preset")
        if preset_name == "trust_region_cut":
            obj = cls.trust_region_cut_default(**merged)
        elif preset_name == "cut_bridge":
            obj = cls.cut_bridge_default(**merged)
        elif preset_name == "bridge_cut":
            obj = cls.bridge_cut_default(**merged)
        elif preset_name == "smooth_perspective":
            obj = cls.smooth_perspective_default(**merged)
        elif preset_name == "zero_lag_corridor":
            obj = cls.zero_lag_corridor_default(**merged)
        elif preset_name == "looped_readiness":
            obj = cls.looped_readiness_default(**merged)
        elif preset_name == "spatial":
            obj = cls.spatial_default(**merged)
        else:
            obj = cls(**merged)
        obj.validate()
        return obj
