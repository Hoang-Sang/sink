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

    # Dual iso-budget ceilings (Paper 2 v2.1 Section 3.1)
    b_ent: int = 1560             # Max active entity bank tokens (carved out of K_mid)
    b_dorm: int = 4680            # Max dormant entity tokens (off-attention buffer)
    k_max_dormant: int = 4        # Max simultaneous dormant entities

    # Bounded quota allocation (Section 3.5)
    m_min: int = 150
    m_max: int = 600
    m_default: int = 300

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
    rope_slot_mode: str = "per_entity"  # "per_entity" (Mode B: slots 3..11) or "shared" (Mode A: slot 3)
    replace_prompt_cache: bool = True   # True => replace Anchor-Forcing's 4680-token prompt_cache with K_entity^act
    disable_recache_after_switch: bool = False
    use_p1_sink_masking: bool = False   # False => keep K_sink untouched (safe default)
    enable_coref: bool = True
    enable_shot_presence_filter: bool = True
    device_offload_dormant: bool = False  # Optional CPU offload for dormant tensors

    # Extra tracking
    boilerplate_nouns: Tuple[str, ...] = field(default=(
        "air", "moment", "background", "foreground", "frame", "scene", "atmosphere",
        "lighting", "light", "shadow", "shadows", "camera", "shot", "view", "angle",
        "sound", "silence", "distance", "way", "time", "side", "end", "source",
        "expression", "gesture", "picture", "tension", "afternoon", "day", "night",
    ))

    def validate(self) -> None:
        if self.rope_slot_mode not in ("per_entity", "shared"):
            raise ValueError(f"Invalid rope_slot_mode: {self.rope_slot_mode}")
        if self.m_min <= 0 or self.m_max < self.m_min:
            raise ValueError(f"Invalid quota bounds: m_min={self.m_min}, m_max={self.m_max}")
        if self.grid_h * self.grid_w != self.frame_seqlen:
            raise ValueError("grid_h * grid_w must equal frame_seqlen")
        if self.b_ent > self.c_max - self.sink_frames * self.frame_seqlen:
            raise ValueError("b_ent exceeds rolling cache capacity")
