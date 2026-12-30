"""Elastic Entity Bank: two-pass streaming argmax capture, 3-way routing, and LRU dormant storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .config import EntitySinkConfig
from .looped_readiness import (
    advect_map_2d,
    build_physical_corridor_2d,
    compute_prompt_diff_weights,
    compute_soft_centroid_2d,
    looped_grn_propagate,
    looped_grn_propagate_batch,
    normalize_map_01,
)
from .region_guidance import compute_cross_attn_preservation_mask
from .rope_ragged import (
    build_soft_contour_ent_log_bias,
    compute_spatial_box,
    remap_spatial_indices,
    similarity_remap_spatial_indices,
    translate_spatial_indices,
)
from .text_entities import (
    NounSpan,
    align_spans_to_umt5_tokens,
    clean_prompt,
    compute_entity_lexical_persistence,
    compute_token_birth_weights,
    detect_coreference_and_presence,
    is_same_entity_span,
    resolve_entity_specific_coreference,
    extract_noun_chunks,
    allocate_bounded_quotas,
)


@dataclass
class NewbornCandidate:
    name: str
    head: str
    token_indices: List[int]
    birth_weights: torch.Tensor
    token_embeds: torch.Tensor
    number: str = "Sing"
    gender_hint: str = "unk"
    role_priority: float = 1.0
    best_score: float = -1e9
    best_f_star_in_block: int = 0
    best_global_frame: int = -1
    best_spatial_idx: Optional[torch.Tensor] = None
    best_k: Dict[int, torch.Tensor] = field(default_factory=dict)
    best_v: Dict[int, torch.Tensor] = field(default_factory=dict)
    pending_capture: bool = False
    pending_f_star: int = 0
    pending_global_frame: int = -1
    pending_spatial_idx: Optional[torch.Tensor] = None
    pending_target_m: int = 0
    pending_pool_scores: Optional[torch.Tensor] = None
    best_contour_map: Optional[torch.Tensor] = None
    fg_focus: float = 1.0
    sink_novelty: float = 0.5
    promoted_entity_id: Optional[int] = None


def compute_ridge_leverage_scores(k_pool: torch.Tensor) -> torch.Tensor:
    """Return mean per-head ridge leverage for pre-RoPE keys [tokens, heads, dim].

    Set each head's ridge to the mean eigenvalue of its centered Gram matrix.
    Normalizing by the ridge before the solve makes the scores invariant to
    uniform feature scaling. A constant head contributes zero.
    """
    keys = k_pool.permute(1, 0, 2).float()
    keys = keys - keys.mean(dim=1, keepdim=True)
    gram = keys.transpose(1, 2) @ keys
    ridge = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    scale = torch.where(ridge > 0, ridge, torch.ones_like(ridge))
    gram = gram / scale[:, None, None]
    gram.diagonal(dim1=-2, dim2=-1).add_(1)
    lower = torch.linalg.cholesky(gram)
    whitened = torch.linalg.solve_triangular(
        lower, keys.transpose(1, 2) / scale.sqrt()[:, None, None], upper=False
    )
    return whitened.square().sum(dim=1).mean(dim=0)


@dataclass
class EntityView:
    """One captured appearance view of an entity on the pre-RoPE patch grid."""

    spatial_idx: torch.Tensor              # [M_view] int16
    src_box: Tuple[int, int, int, int]     # (y1, x1, y2, x2) inclusive patch coordinates
    k_blocks: Dict[int, torch.Tensor]      # block_idx -> [1, M_view, H, D] pre-RoPE
    v_blocks: Dict[int, torch.Tensor]      # block_idx -> [1, M_view, H, D]
    key_proto: Optional[torch.Tensor] = None  # [D_flat] unit-normalized prototype for view diversity
    segment_idx: int = 0


@dataclass
class EntityRecord:
    entity_id: int
    name: str
    head: str
    birth_segment: int
    token_embeds: torch.Tensor        # [|e|, text_dim] float32 on CPU
    spatial_idx: torch.Tensor         # [M_stored] int16 (ranked descending by promotion salience)
    k_blocks: Dict[int, torch.Tensor] # block_idx -> [1, M_stored, H, D] pre-RoPE unrotated
    v_blocks: Dict[int, torch.Tensor] # block_idx -> [1, M_stored, H, D]
    last_active_segment: int
    status: str = "active"            # "active" | "dormant" | "evicted"
    quota: int = 0
    number: str = "Sing"
    gender_hint: str = "unk"
    src_box: Optional[Tuple[int, int, int, int]] = None
    views: List[EntityView] = field(default_factory=list)
    target_box: Optional[Tuple[int, int, int, int]] = None
    live_target_box: Optional[Tuple[int, int, int, int]] = None
    manual_target_box: bool = False
    mirror_x: bool = False
    fg_focus: float = 1.0
    sink_novelty: float = 0.5
    role_priority: float = 1.0
    active_segment_count: int = 1
    contour_map: Optional[torch.Tensor] = None         # [frame_seqlen] latest smooth [0, 1] Looped-GRN ownership map
    contour_map_frames: Optional[torch.Tensor] = None  # [gen_frame, frame_seqlen] live per-frame t=750 contour maps
    prev_centroid: Optional[Tuple[float, float]] = None
    vel_yx: Tuple[float, float] = (0.0, 0.0)
    cur_token_indices: List[int] = field(default_factory=list)
    best_view_score: float = -1e9
    last_view_refresh_seg: int = -1
    pending_view_capture: bool = False
    pending_view_f_star: int = 0
    pending_view_spatial_idx: Optional[torch.Tensor] = None
    _pending_view_target: Optional[EntityView] = None

    def __post_init__(self) -> None:
        if self.src_box is None and self.spatial_idx is not None and self.spatial_idx.numel() > 0:
            self.src_box = compute_spatial_box(self.spatial_idx)
        if not self.views and self.spatial_idx is not None and self.spatial_idx.numel() > 0:
            self.views.append(
                EntityView(
                    spatial_idx=self.spatial_idx,
                    src_box=self.src_box or (0, 0, 29, 51),
                    k_blocks=self.k_blocks,
                    v_blocks=self.v_blocks,
                )
            )

    @property
    def stored_tokens(self) -> int:
        if self.views:
            return sum(int(v.spatial_idx.numel()) for v in self.views)
        return int(self.spatial_idx.numel())


class EntityBank:
    """Manages newborn probes, clean-pass capture, active/dormant routing, and telemetry."""

    def __init__(self, cfg: EntitySinkConfig, num_blocks: int = 30) -> None:
        cfg.validate()
        self.cfg = cfg
        self.num_blocks = num_blocks
        self.reset()

    def reset(self) -> None:
        self.prompt_history_clean: List[str] = []
        self.prompt_history_embeds: List[Tuple[torch.Tensor, int]] = []
        self.current_segment_idx: int = 0
        self.current_valid_len: int = 0

        self.probe_active: bool = False
        self.capture_clean_pass: bool = False
        self.in_recache_pass: bool = False
        self.current_chunk_is_p1_sink: bool = False
        self.current_step_idx: int = 0
        self.current_switch_mode: str = "continuous"
        self.current_shot_plan: Optional[Dict[str, Any]] = None
        self._probe_maps: Dict[int, torch.Tensor] = {}
        self._all_probe_maps: Dict[int, torch.Tensor] = {}
        self._noise_ca_maps: Dict[int, torch.Tensor] = {}
        self._reanchor_ca_maps: Dict[int, torch.Tensor] = {}
        self._reanchor_version: int = 0

        # Looped ConvNeXt-GRN Spatial Readiness state
        self.last_ca_block_mean: Optional[torch.Tensor] = None       # [F, 1560, L_valid]
        self.last_patch_features: Optional[torch.Tensor] = None      # [1560, D] pre-RoPE contour affinity features
        self._sink_mid_v: Optional[torch.Tensor] = None              # [1560, D] Frame-0 mid-block normalized V for Sink-Novelty
        self._prev_fg_centroid: Optional[Tuple[float, float]] = None
        self._prev_fg_vel: Tuple[float, float] = (0.0, 0.0)
        self._advected_motion_seed: Optional[torch.Tensor] = None    # [1560] predictive motion corridor
        self._switch_pred_seed: Optional[torch.Tensor] = None        # [1560] switch readiness seed
        self._switch_live_seed: Optional[torch.Tensor] = None        # [1560] fused with t=1000 new-prompt CA
        self._switch_w_new_cur: Optional[torch.Tensor] = None        # [L_cur] novelty weights at switch
        self._switch_rho: float = 0.0
        self._switch_tr_w_shared_cur: Optional[torch.Tensor] = None  # [L_cur] shared-token cos similarity for Switch Trust-Region
        self._switch_tr_blocks_remaining: int = 0
        self._switch_tr_ca_maps: Dict[int, torch.Tensor] = {}
        self.last_switch_frame: int = -1
        self.readiness_blocks_remaining: int = 0
        self._cached_conflict_maps: Dict[int, torch.Tensor] = {}
        self._cached_evict_masks: Dict[int, torch.Tensor] = {}
        self._cached_ent_log_bias: Optional[Tuple[Tuple[Any, ...], torch.Tensor]] = None
        self._last_active_slice_eids: List[int] = []

        self.candidates: List[NewbornCandidate] = []
        self.entities: Dict[int, EntityRecord] = {}
        self._next_entity_id: int = 1

        self.active_ids: List[int] = []
        self.prev_active_ids: List[int] = []
        self.dormant_ids: List[int] = []

        # Optional P1 sink entity registration (non-destructive read-time index gathering)
        self.p1_sink_entities: List[Tuple[str, str, torch.Tensor, torch.Tensor]] = []
        self.p1_dormant_indices: Optional[torch.Tensor] = None

        self.telemetry: Dict[str, object] = {
            "max_active_kv_tokens": 0,
            "max_dormant_tokens": 0,
            "probe_blocks_recorded": 0,
            "clean_captures_recorded": 0,
            "leverage_reranks": 0,
            "leverage_pool_tokens": 0,
            "leverage_selected_tokens": 0,
            "switch_latent_frames": [],
            "entity_inject_calls": 0,
            "max_entity_tokens_injected": 0,
            "region_mask_active_calls": 0,
            "lse_split_attn_calls": 0,
            "continuous_switch_attn_calls": 0,
            "zero_lag_t750_reanchor_calls": 0,
            "bridge_preserved_recaches": 0,
            "bridge_cut_flushes": 0,
            "switch_trust_region_calls": 0,
            "switch_trust_region_events": [],
            "multiview_cross_seg_captures": 0,
            "looped_readiness_switches": [],
            "segments": [],
            "events": [],
        }

    def _normalize_box(self, box: Sequence[float]) -> Tuple[int, int, int, int]:
        """Accept either normalized `[0.0..1.0]` float `(y1, x1, y2, x2)` or integer patch grid coordinates."""
        is_float_norm = any(isinstance(v, float) for v in box)
        y1, x1, y2, x2 = [float(v) for v in box]
        if is_float_norm and max(y1, x1, y2, x2) <= 1.0 and min(y1, x1, y2, x2) >= 0.0:
            iy1 = int(round(y1 * (self.cfg.grid_h - 1)))
            ix1 = int(round(x1 * (self.cfg.grid_w - 1)))
            iy2 = int(round(y2 * (self.cfg.grid_h - 1)))
            ix2 = int(round(x2 * (self.cfg.grid_w - 1)))
        else:
            iy1, ix1, iy2, ix2 = int(round(y1)), int(round(x1)), int(round(y2)), int(round(x2))
        iy1 = max(0, min(self.cfg.grid_h - 1, iy1))
        iy2 = max(iy1, min(self.cfg.grid_h - 1, iy2))
        ix1 = max(0, min(self.cfg.grid_w - 1, ix1))
        ix2 = max(ix1, min(self.cfg.grid_w - 1, ix2))
        return (iy1, ix1, iy2, ix2)

    def _match_entity_spec(self, rec: EntityRecord, spec_map: Dict[Any, Any]) -> Optional[Dict[str, Any]]:
        """Match an `EntityRecord` against a shot-plan `entities` dict by ID, exact name, or substring."""
        if rec.entity_id in spec_map:
            return spec_map[rec.entity_id]
        name_l = rec.name.lower()
        head_l = rec.head.lower()
        for key, val in spec_map.items():
            if not isinstance(key, str):
                continue
            kl = key.strip().lower()
            if kl == name_l or kl == head_l or kl in name_l or name_l in kl:
                return val
        return None

    def apply_shot_plan_layout(
        self,
        shot_plan: Optional[Dict[str, Any]],
        segment_idx: Optional[int] = None,
    ) -> None:
        """Apply optional per-segment target boxes, horizontal mirroring, and explicit active/dormant overrides."""
        self.current_shot_plan = shot_plan
        eff_seg = self.current_segment_idx if segment_idx is None else segment_idx
        for rec in self.entities.values():
            rec.target_box = None
            rec.manual_target_box = False
            rec.mirror_x = False

        if not shot_plan:
            return

        # Optional explicit active override (e.g., oracle / controlled ablation)
        if "active" in shot_plan and shot_plan["active"] is not None:
            want_keys = [str(k).strip().lower() for k in shot_plan["active"]]
            forced_active: List[int] = []
            for eid, rec in self.entities.items():
                if rec.status == "evicted":
                    continue
                nl, hl = rec.name.lower(), rec.head.lower()
                matched = any(k == str(eid) or k == nl or k == hl or k in nl for k in want_keys)
                if matched:
                    forced_active.append(eid)
                else:
                    rec.status = "dormant"
                    rec.quota = 0
                    if eid not in self.dormant_ids:
                        self.dormant_ids.append(eid)
            # Enforce strict iso-budget ceiling sum(quota) <= b_ent on forced overrides
            if forced_active:
                rel_scores = {eid: 1.0 for eid in forced_active}
                last_seg_map = {eid: self.entities[eid].last_active_segment for eid in forced_active}
                max_tok_map = {eid: self.entities[eid].stored_tokens for eid in forced_active}
                alloc, overflow_demoted = allocate_bounded_quotas(
                    forced_active,
                    rel_scores,
                    last_seg_map,
                    b_ent=self.cfg.b_ent,
                    m_min=self.cfg.m_min,
                    m_max=self.cfg.m_max,
                    entity_max_tokens=max_tok_map,
                )
                self.active_ids = list(alloc.keys())
                for eid in self.active_ids:
                    self.entities[eid].status = "active"
                    self.entities[eid].quota = min(alloc[eid], self.entities[eid].stored_tokens)
                    self.entities[eid].last_active_segment = eff_seg
                    if eid in self.dormant_ids:
                        self.dormant_ids.remove(eid)
                for eid in overflow_demoted:
                    self.entities[eid].status = "dormant"
                    self.entities[eid].quota = 0
                    if eid not in self.dormant_ids:
                        self.dormant_ids.append(eid)
            else:
                self.active_ids = []
            self._enforce_dormant_budget(eff_seg)

        self._apply_shot_plan_boxes_to_active()

    def _matches_shot_plan_active(self, rec: EntityRecord) -> bool:
        """Return True if `rec` is allowed to be active under `self.current_shot_plan`."""
        if not self.current_shot_plan or "active" not in self.current_shot_plan or self.current_shot_plan["active"] is None:
            return True
        want_keys = [str(k).strip().lower() for k in self.current_shot_plan["active"]]
        nl, hl = rec.name.lower(), rec.head.lower()
        return any(k == str(rec.entity_id) or k == nl or k == hl or k in nl for k in want_keys)

    def _enforce_dormant_budget(self, segment_idx: int) -> int:
        """Deterministic LRU eviction enforcing `k_max_dormant` and `b_dorm` (including `b_dorm == 0`)."""
        all_dorm = [
            eid for eid, rec in self.entities.items()
            if rec.status == "dormant" and eid not in self.active_ids
        ]
        all_dorm.sort(key=lambda eid: (self.entities[eid].last_active_segment, eid), reverse=True)
        kept_dorm: List[int] = []
        dorm_tok_total = 0
        for eid in all_dorm:
            rec = self.entities[eid]
            if len(kept_dorm) < self.cfg.k_max_dormant and dorm_tok_total + rec.stored_tokens <= self.cfg.b_dorm:
                kept_dorm.append(eid)
                dorm_tok_total += rec.stored_tokens
            else:
                rec.status = "evicted"
                rec.quota = 0
                rec.k_blocks.clear()
                rec.v_blocks.clear()
                for vw in rec.views:
                    vw.k_blocks.clear()
                    vw.v_blocks.clear()
                rec.views.clear()
                self.telemetry["events"].append({
                    "segment": segment_idx,
                    "event": "lru_evicted",
                    "entity_id": eid,
                    "name": rec.name,
                })
        self.dormant_ids = kept_dorm
        self.telemetry["max_dormant_tokens"] = max(int(self.telemetry["max_dormant_tokens"]), dorm_tok_total)
        return dorm_tok_total

    def _apply_shot_plan_boxes_to_active(self) -> None:
        if not self.current_shot_plan:
            return
        ent_specs = self.current_shot_plan.get("entities")
        if isinstance(ent_specs, dict):
            for eid in self.active_ids:
                rec = self.entities[eid]
                spec = self._match_entity_spec(rec, ent_specs)
                if isinstance(spec, dict):
                    if "box" in spec and spec["box"] is not None:
                        rec.target_box = self._normalize_box(spec["box"])
                        rec.manual_target_box = True
                    rec.mirror_x = bool(spec.get("mirror", False))

    def _entity_priority(self, rec: EntityRecord, omega_bar: float = 1.0) -> float:
        """Persistence-, foreground-, and Sink-Novelty-weighted priority protecting moving actors & props."""
        fg_factor = (0.85 + 0.15 * rec.fg_focus) if self.cfg.use_looped_readiness else 1.0
        nov_factor = (0.5 + float(rec.sink_novelty)) if self.cfg.use_looped_readiness else 1.0
        persist_boost = 1.0 + 0.20 * min(max(0, rec.active_segment_count - 1), 5)
        return float(omega_bar * rec.role_priority * persist_boost * fg_factor * nov_factor)

    def classify_switch_mode(
        self,
        prev_prompt_embeds: Optional[torch.Tensor],
        cur_prompt_embeds: Optional[torch.Tensor],
        prev_active_ids: Sequence[int],
        cur_active_ids: Sequence[int],
        shot_plan: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Optional[float]]:
        """Classify a prompt switch into `'continuous'` or `'camera_cut'` using pure embeddings & cast state (zero hardcoded words)."""
        prompt_cos_sim: Optional[float] = None
        if prev_prompt_embeds is not None and cur_prompt_embeds is not None:
            if prev_prompt_embeds.numel() > 0 and cur_prompt_embeds.numel() > 0:
                p_vec = prev_prompt_embeds.float().mean(dim=0)
                c_vec = cur_prompt_embeds.float().mean(dim=0)
                prompt_cos_sim = float(F.cosine_similarity(p_vec.unsqueeze(0), c_vec.unsqueeze(0)).item())

        if shot_plan and shot_plan.get("mode") in ("continuous", "camera_cut"):
            return str(shot_plan["mode"]), prompt_cos_sim
        if not self.cfg.enable_adaptive_switch:
            return "continuous", prompt_cos_sim
        if self.cfg.force_camera_cut_on_switch:
            return "camera_cut", prompt_cos_sim
        if prompt_cos_sim is not None and prompt_cos_sim < self.cfg.camera_cut_sim_thresh:
            return "camera_cut", prompt_cos_sim
        if self.cfg.camera_cut_on_disjoint_cast:
            prev_set = set(prev_active_ids)
            cur_set = set(cur_active_ids)
            if prev_set and prev_set.isdisjoint(cur_set):
                return "camera_cut", prompt_cos_sim
        return "continuous", prompt_cos_sim

    def should_inject_entities(self) -> bool:
        """Return True iff entity K/V should participate in attention on the current step."""
        if self.cfg.empty_bank_control:
            return False
        if not self.active_ids:
            return False
        if self.capture_clean_pass:
            return bool(self.cfg.entity_inject_clean_pass)
        return self.current_step_idx >= self.cfg.entity_inject_from_step

    def begin_segment(
        self,
        segment_idx: int,
        raw_prompt: str,
        prompt_embeds: torch.Tensor,
        valid_len: int,
        tokenizer_wrapper,
        shot_plan: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Register prompt history, route stored entities, apply optional shot plan, and return switch mode."""
        cleaned = clean_prompt(raw_prompt)
        embeds_cpu = prompt_embeds[0, :valid_len].detach().cpu()
        self.prev_active_ids = list(self.active_ids)

        # First evaluate routing of previously stored entities before finalizing history
        if segment_idx > 0:
            prev_embeds_cpu = self.prompt_history_embeds[-1][0] if self.prompt_history_embeds else None
            self._promote_candidates_from_prev_segment()
            has_explicit_cast = bool(shot_plan and "active" in shot_plan and shot_plan["active"] is not None)
            self._route_entities_for_prompt(segment_idx, cleaned, embeds_cpu, defer_eviction=has_explicit_cast)
            self.apply_shot_plan_layout(shot_plan, segment_idx=segment_idx)
            self.current_switch_mode, prompt_cos_sim = self.classify_switch_mode(
                prev_embeds_cpu, embeds_cpu, self.prev_active_ids, self.active_ids, shot_plan=shot_plan
            )
            if self.cfg.use_looped_readiness and prev_embeds_cpu is not None:
                self._prepare_looped_switch_readiness(segment_idx, prev_embeds_cpu, embeds_cpu)
            if self.cfg.enable_switch_trust_region and prev_embeds_cpu is not None:
                _, _, _tr_w_new_cur, _ = compute_prompt_diff_weights(prev_embeds_cpu, embeds_cpu)
                self._switch_tr_w_shared_cur = (1.0 - _tr_w_new_cur).clamp(0.0, 1.0)
                self._switch_tr_blocks_remaining = 1
                self._switch_tr_ca_maps.clear()
            else:
                self._switch_tr_w_shared_cur = None
                self._switch_tr_blocks_remaining = 0
                self._switch_tr_ca_maps.clear()
            if self.telemetry["segments"]:
                seg_log = self.telemetry["segments"][-1]
                seg_log["active_entities"] = [(eid, self.entities[eid].name, self.entities[eid].quota) for eid in self.active_ids]
                seg_log["dormant_entities"] = [(eid, self.entities[eid].name) for eid in self.dormant_ids]
                seg_log["active_entity_tokens"] = sum(self.entities[eid].quota for eid in self.active_ids)
                seg_log["dormant_tokens"] = sum(self.entities[eid].stored_tokens for eid in self.dormant_ids)
                seg_log["switch_mode"] = self.current_switch_mode
                seg_log["prompt_cos_sim"] = prompt_cos_sim
        else:
            self.current_switch_mode = "continuous"
            self.last_switch_frame = -1
            self.readiness_blocks_remaining = 0
            self._switch_tr_w_shared_cur = None
            self._switch_tr_blocks_remaining = 0
            self._switch_tr_ca_maps.clear()
            self._cached_conflict_maps.clear()
            self._cached_evict_masks.clear()
            self._cached_ent_log_bias = None
            self.apply_shot_plan_layout(shot_plan)

        self.current_segment_idx = segment_idx
        self.current_valid_len = valid_len
        self.candidates = []
        self._probe_maps = {}
        self._all_probe_maps = {}
        self._noise_ca_maps = {}
        self._reanchor_ca_maps = {}
        self._cached_ent_log_bias = None

        spans = extract_noun_chunks(cleaned, self.cfg.boilerplate_nouns)
        if self.cfg.filter_static_backdrop_entities and self.cfg.backdrop_surface_nouns and spans:
            backdrop_set = {w.lower() for w in self.cfg.backdrop_surface_nouns}
            non_backdrop = [sp for sp in spans if sp.head.lower() not in backdrop_set]
            if non_backdrop:
                spans = non_backdrop
        span_tokens = align_spans_to_umt5_tokens(cleaned, spans, tokenizer_wrapper)

        # Align every active entity's tokens in the CURRENT segment prompt for live 2D re-anchoring & multi-view capture
        for eid in self.active_ids:
            rec = self.entities[eid]
            rec.best_view_score = -1e9
            rec.pending_view_capture = False
            rec._pending_view_target = None
            rec.contour_map_frames = None
            rec.live_target_box = None
            if self.current_switch_mode == "camera_cut":
                rec.prev_centroid = None
                rec.vel_yx = (0.0, 0.0)
            matched_toks: List[int] = []
            for sp in spans:
                if is_same_entity_span(sp.text, sp.head, rec.name, rec.head, dedup_by_full_name=self.cfg.dedup_by_full_name):
                    matched_toks = list(span_tokens.get(sp.text, []))
                    if matched_toks:
                        break
            if not matched_toks:
                import re as _re_al
                # Try exact head noun first, then any content word from rec.name present in the prompt
                search_words = [rec.head] + [
                    w for w in reversed(_re_al.findall(r"[A-Za-z][A-Za-z0-9'-]+", rec.name))
                    if len(w) >= 3 and w.lower() != rec.head.lower()
                ]
                for sw in search_words:
                    head_m = _re_al.search(rf"\b{_re_al.escape(sw)}s?\b", cleaned, flags=_re_al.IGNORECASE)
                    if head_m is not None:
                        tmp_span = NounSpan(
                            text=cleaned[head_m.start() : head_m.end()],
                            head=sw,
                            start_char=head_m.start(),
                            end_char=head_m.end(),
                        )
                        tmp_aligned = align_spans_to_umt5_tokens(cleaned, [tmp_span], tokenizer_wrapper)
                        matched_toks = list(tmp_aligned.get(tmp_span.text, []))
                        if matched_toks:
                            break
            rec.cur_token_indices = [t for t in matched_toks if 0 <= t < valid_len]
            if self.cfg.auto_2d_reanchor and (not rec.manual_target_box) and rec.target_box is None and rec.src_box is not None:
                rec.target_box = rec.src_box

        # Keep foreground-salient spans first; drop low-priority locative background phrases when foreground spans exist
        min_prio = float(self.cfg.min_candidate_role_priority)
        fg_spans = [sp for sp in spans if sp.role_priority >= min_prio]
        cand_spans = fg_spans if fg_spans else spans

        if segment_idx == 0:
            # P_0: treat foreground spans as candidates (s_max = 0 -> w_birth = 1.0) so entities
            # appearing after frames 0..2 also receive entity memory (v2 spec Section 4.3).
            if self.cfg.track_p0_entities or self.cfg.use_p1_sink_masking:
                uniform_w = torch.ones(valid_len, dtype=torch.float32)
                for sp in cand_spans:
                    toks = span_tokens.get(sp.text)
                    if toks:
                        self.candidates.append(NewbornCandidate(
                            name=sp.text,
                            head=sp.head,
                            token_indices=toks,
                            birth_weights=uniform_w[toks],
                            token_embeds=embeds_cpu[toks],
                            number=sp.number,
                            gender_hint=sp.gender_hint,
                            role_priority=sp.role_priority,
                        ))
        else:
            birth_w = compute_token_birth_weights(
                embeds_cpu, valid_len, self.prompt_history_embeds, self.cfg.w_lo, self.cfg.w_hi
            )
            live_recs = [rec for rec in self.entities.values() if rec.status != "evicted"]
            for sp in cand_spans:
                toks = span_tokens.get(sp.text)
                if not toks:
                    continue
                if any(
                    is_same_entity_span(
                        sp.text, sp.head, rec.name, rec.head, dedup_by_full_name=self.cfg.dedup_by_full_name
                    )
                    for rec in live_recs
                ):
                    continue
                mean_w = float(birth_w[toks].mean().item())
                if mean_w > self.cfg.tau_birth:
                    self.candidates.append(NewbornCandidate(
                        name=sp.text,
                        head=sp.head,
                        token_indices=toks,
                        birth_weights=birth_w[toks],
                        token_embeds=embeds_cpu[toks],
                        number=sp.number,
                        gender_hint=sp.gender_hint,
                        role_priority=sp.role_priority,
                    ))

        self.prompt_history_clean.append(cleaned)
        self.prompt_history_embeds.append((embeds_cpu, valid_len))
        return self.current_switch_mode

    def record_cross_attn(self, block_idx: int, centered_attn: torch.Tensor) -> None:
        """Store head-averaged spatially centered cross-attn `[B, F*frame_seqlen, L_valid]`."""
        if not self.probe_active:
            return
        ca_cpu = centered_attn[0].detach().float().cpu()
        if (
            self.cfg.use_looped_readiness
            or self.cfg.auto_2d_reanchor
            or (self.cfg.max_views_per_entity > 1 and bool(self.active_ids))
        ):
            self._all_probe_maps[block_idx] = ca_cpu
        if not self.candidates:
            return
        self._probe_maps[block_idx] = ca_cpu
        self.telemetry["probe_blocks_recorded"] = int(self.telemetry["probe_blocks_recorded"]) + 1

    def get_reanchor_probe_layers(self) -> Tuple[int, ...]:
        """Return compact mid-semantic layer subset tapped at `t = 750` (falls back to `probe_layers`)."""
        if self.cfg.reanchor_probe_layers:
            valid = tuple(i for i in self.cfg.reanchor_probe_layers if 0 <= i < self.num_blocks)
            if valid:
                return valid
        return self.cfg.probe_layers

    def should_tap_reanchor_cross_attn(self) -> bool:
        """Return True on the free-motion step right before entity injection (e.g. `t = 750`, `step_idx == 1`)."""
        target_step = int(self.cfg.entity_inject_from_step) - 1
        return (
            self.cfg.enable_zero_lag_t750_reanchor
            and self.cfg.auto_2d_reanchor
            and target_step >= 0
            and self.current_step_idx == target_step
            and (not self.capture_clean_pass)
            and (not self.in_recache_pass)
            and (not self.cfg.empty_bank_control)
            and bool(self.active_ids)
        )

    def record_reanchor_cross_attn(self, block_idx: int, centered_attn: torch.Tensor) -> None:
        """Record per-frame cross-attention maps at `t = 750` for zero-lag physical-corridor re-anchoring."""
        if not self.should_tap_reanchor_cross_attn():
            return
        self._reanchor_ca_maps[block_idx] = centered_attn[0].detach().float().cpu()

    def finalize_zero_lag_reanchor(self, num_frames: int) -> None:
        """Update per-frame entity contours & zero-lag `target_box` from live `t = 750` CA BEFORE `t = 500` injection.

        Combines live same-block per-frame cross-attention with each entity's velocity-predicted physical
        corridor (`0.15 + 0.85 * P_phys`): allows unrestricted physical motion across/outside the old box
        while suppressing disconnected teleport/duplicate ghost peaks via Looped-GRN competition.
        """
        if not self._reanchor_ca_maps or not self.active_ids:
            self._reanchor_ca_maps.clear()
            return
        fs = self.cfg.frame_seqlen
        stacked = torch.stack(list(self._reanchor_ca_maps.values()), dim=0).mean(dim=0)
        self._reanchor_ca_maps.clear()
        if stacked.shape[0] != num_frames * fs:
            return

        ca_f = stacked.view(num_frames, fs, -1)
        l_all = ca_f.shape[2]
        k_score = min(self.cfg.m_min, fs)
        m_max_cap = min(self.cfg.m_max, fs)
        updated_any = False

        for eid in self.active_ids:
            rec = self.entities.get(eid)
            if rec is None or rec.manual_target_box or not rec.cur_token_indices:
                continue
            valid_toks = [t for t in rec.cur_token_indices if 0 <= t < l_all]
            if not valid_toks:
                continue
            idx_e = torch.tensor(valid_toks, dtype=torch.long)
            other_e = torch.ones(l_all, dtype=torch.bool)
            other_e[idx_e] = False
            pos_e = ca_f[:, :, idx_e].mean(dim=-1)
            neg_e = ca_f[:, :, other_e].max(dim=-1).values if other_e.any() else torch.zeros_like(pos_e)
            scores_e = pos_e - self.cfg.mu_contrast * neg_e  # [F, fs]

            if rec.contour_map is not None and rec.contour_map.numel() == fs:
                phys_corr = build_physical_corridor_2d(
                    rec.contour_map,
                    rec.vel_yx,
                    grid_h=self.cfg.grid_h,
                    grid_w=self.cfg.grid_w,
                    max_shift=6.0,
                )
                gate = 0.15 + 0.85 * phys_corr
            else:
                gate = torch.ones(fs, dtype=torch.float32)

            if self.cfg.clean_anchored_t750_reanchor:
                # Stateless, fast vectorized isotropic GRN anchored to CLEAN t=0 contour & velocity:
                # - Zero stale previous-block silhouette edges pulling moving objects backward.
                # - NEVER overwrites persistent clean contour_map / target_box / prev_centroid / vel_yx.
                seeds_f = F.relu(scores_e) * gate.unsqueeze(0)  # [F, fs]
                if self.cfg.use_looped_readiness:
                    cm_stack = looped_grn_propagate_batch(
                        seeds_f,
                        num_passes=2,
                        grid_h=self.cfg.grid_h,
                        grid_w=self.cfg.grid_w,
                    ).detach().float().cpu().clamp(0.0, 1.0)
                else:
                    cm_stack = normalize_map_01(
                        seeds_f.view(num_frames, 1, self.cfg.grid_h, self.cfg.grid_w)
                    ).view(num_frames, fs).cpu()
                rec.contour_map_frames = cm_stack
                cm_mean = cm_stack.mean(dim=0)
                mu_c = float(cm_mean.mean().item())
                sig_c = float(cm_mean.std().item())
                above_c = int((cm_mean > (mu_c + self.cfg.kappa_mask * sig_c)).sum().item())
                m_e = max(k_score, min(m_max_cap, above_c))
                _, top_idx = torch.topk(cm_mean, k=m_e, dim=-1)
                rec.live_target_box = compute_spatial_box(
                    top_idx.to(torch.int16).cpu(), self.cfg.grid_h, self.cfg.grid_w, trim_q=0.10
                )
            else:
                cm_frames: List[torch.Tensor] = []
                for f_i in range(num_frames):
                    seed_f = F.relu(scores_e[f_i]) * gate
                    if self.cfg.use_looped_readiness:
                        cm_f = looped_grn_propagate(
                            seed_f,
                            num_passes=3,
                            patch_features=self.last_patch_features,
                            grid_h=self.cfg.grid_h,
                            grid_w=self.cfg.grid_w,
                        ).detach().float().cpu().clamp(0.0, 1.0)
                    else:
                        cm_f = normalize_map_01(seed_f.view(1, 1, self.cfg.grid_h, self.cfg.grid_w)).view(fs).cpu()
                    cm_frames.append(cm_f)

                cm_stack = torch.stack(cm_frames, dim=0)  # [F, fs]
                rec.contour_map_frames = cm_stack
                rec.contour_map = cm_frames[-1]

                # Zero-lag box from current block's live per-frame trajectory (no 0.5-EMA backward drag)
                cm_mean = cm_stack.mean(dim=0)
                mu_c = float(cm_mean.mean().item())
                sig_c = float(cm_mean.std().item())
                above_c = int((cm_mean > (mu_c + self.cfg.kappa_mask * sig_c)).sum().item())
                m_e = max(k_score, min(m_max_cap, above_c))
                _, top_idx = torch.topk(cm_mean, k=m_e, dim=-1)
                rec.target_box = compute_spatial_box(
                    top_idx.to(torch.int16).cpu(), self.cfg.grid_h, self.cfg.grid_w, trim_q=0.10
                )

                # Update per-entity physical centroid & smoothed 2D velocity for the next block's corridor
                cy, cx = compute_soft_centroid_2d(cm_frames[-1], self.cfg.grid_h, self.cfg.grid_w)
                if rec.prev_centroid is not None:
                    raw_vy = cy - rec.prev_centroid[0]
                    raw_vx = cx - rec.prev_centroid[1]
                    rec.vel_yx = (0.5 * rec.vel_yx[0] + 0.5 * raw_vy, 0.5 * rec.vel_yx[1] + 0.5 * raw_vx)
                rec.prev_centroid = (cy, cx)
            updated_any = True

        if updated_any:
            self._reanchor_version += 1
            self._cached_ent_log_bias = None
            self.telemetry["zero_lag_t750_reanchor_calls"] = (
                int(self.telemetry.get("zero_lag_t750_reanchor_calls", 0)) + 1
            )

    def should_tap_noise_cross_attn(self) -> bool:
        """Return True on switch high-noise steps needing live cross-attention (Looped Readiness or Switch Trust-Region)."""
        if self.capture_clean_pass or self.in_recache_pass:
            return False
        tap_looped = (
            self.cfg.use_looped_readiness
            and self.readiness_blocks_remaining > 0
            and self.current_step_idx == 0
            and self._switch_w_new_cur is not None
        )
        tap_tr = (
            self.cfg.enable_switch_trust_region
            and self._switch_tr_blocks_remaining > 0
            and self.current_step_idx in self.cfg.switch_trust_region_steps
            and self._switch_tr_w_shared_cur is not None
        )
        return tap_looped or tap_tr

    def record_noise_level_cross_attn(self, block_idx: int, centered_attn: torch.Tensor) -> None:
        """Tap live switch cross-attention onto new-prompt tokens for Looped Readiness and/or Switch Trust-Region."""
        if not self.should_tap_noise_cross_attn():
            return
        fs = self.cfg.frame_seqlen
        ca0 = centered_attn[0].detach().float().cpu()
        n_f = ca0.shape[0] // fs
        if n_f * fs != ca0.shape[0]:
            return
        ca_f = ca0.view(n_f, fs, -1)  # [F, 1560, L_valid]

        if (
            self.cfg.enable_switch_trust_region
            and self._switch_tr_blocks_remaining > 0
            and self.current_step_idx in self.cfg.switch_trust_region_steps
            and self._switch_tr_w_shared_cur is not None
        ):
            self._switch_tr_ca_maps[block_idx] = ca_f

        if (
            self.cfg.use_looped_readiness
            and self.readiness_blocks_remaining > 0
            and self.current_step_idx == 0
            and self._switch_w_new_cur is not None
        ):
            self._noise_ca_maps[block_idx] = ca_f.mean(dim=0)  # [1560, L_valid]
            # Once mid-probe layer 14 arrives, fuse live noise-level placement into the readiness seed
            mid_trigger = self.cfg.probe_layers[len(self.cfg.probe_layers) // 2] if self.cfg.probe_layers else block_idx
            if block_idx == mid_trigger and self._noise_ca_maps:
                ca_mean = torch.stack(list(self._noise_ca_maps.values()), dim=0).mean(dim=0)
                l_eff = min(ca_mean.shape[1], self._switch_w_new_cur.numel())
                new_map = torch.matmul(F.relu(ca_mean[:, :l_eff]), self._switch_w_new_cur[:l_eff])
                new_norm = normalize_map_01(new_map.view(1, 1, self.cfg.grid_h, self.cfg.grid_w)).view(-1)
                base_seed = self._switch_pred_seed if self._switch_pred_seed is not None else torch.zeros_like(new_norm)
                self._switch_live_seed = torch.maximum(base_seed, 0.90 * new_norm)
                self._cached_conflict_maps.pop(0, None)
                self._cached_conflict_maps.pop(1, None)
                self._cached_evict_masks.pop(0, None)
                self._cached_evict_masks.pop(1, None)

    def should_apply_switch_trust_region(self) -> bool:
        """Return True after a denoising forward pass on the post-switch block when Trust-Region pull-back is ready."""
        return (
            self.cfg.enable_switch_trust_region
            and self._switch_tr_blocks_remaining > 0
            and self.current_step_idx in self.cfg.switch_trust_region_steps
            and self._switch_tr_w_shared_cur is not None
            and bool(self._switch_tr_ca_maps)
        )

    def consume_switch_preservation_mask(
        self,
        num_frames: int,
        target_h: int,
        target_w: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Consume tapped cross-attention maps and return `[1, F, 1, target_h, target_w]` preservation weight W_keep."""
        if not self._switch_tr_ca_maps or self._switch_tr_w_shared_cur is None:
            self._switch_tr_ca_maps.clear()
            return None
        ca_stack = torch.stack(list(self._switch_tr_ca_maps.values()), dim=0).mean(dim=0)  # [F, fs, L_valid]
        self._switch_tr_ca_maps.clear()
        if int(ca_stack.shape[0]) != int(num_frames):
            return None
        mask = compute_cross_attn_preservation_mask(
            ca_frames=ca_stack,
            w_shared_cur=self._switch_tr_w_shared_cur,
            grid_h=self.cfg.grid_h,
            grid_w=self.cfg.grid_w,
            target_h=target_h,
            target_w=target_w,
        )
        return mask.to(device=device)

    def _prepare_looped_switch_readiness(
        self,
        segment_idx: int,
        prev_embeds_cpu: torch.Tensor,
        cur_embeds_cpu: torch.Tensor,
    ) -> None:
        w_sh, w_sup, w_new, rho = compute_prompt_diff_weights(prev_embeds_cpu, cur_embeds_cpu)
        fs = self.cfg.frame_seqlen
        seed = torch.zeros(fs, dtype=torch.float32)
        if self.last_ca_block_mean is not None:
            a_pos = F.relu(self.last_ca_block_mean.float()).mean(dim=0)  # [1560, L_prev]
            l_eff = min(a_pos.shape[1], w_sup.numel())
            sup_map = torch.matmul(a_pos[:, :l_eff], w_sup[:l_eff])
            sh_map = torch.matmul(a_pos[:, :l_eff], w_sh[:l_eff])
            conflict = F.relu(sup_map - 0.55 * sh_map)
            seed = normalize_map_01(conflict.view(1, 1, self.cfg.grid_h, self.cfg.grid_w)).view(-1)
        if self._advected_motion_seed is not None and self._advected_motion_seed.numel() == fs:
            seed = torch.maximum(seed, 0.80 * self._advected_motion_seed)

        self._switch_pred_seed = seed
        self._switch_live_seed = seed
        self._switch_w_new_cur = w_new
        self._switch_rho = rho
        self.readiness_blocks_remaining = int(self.cfg.looped_switch_blocks)
        self._cached_conflict_maps.clear()
        self._cached_evict_masks.clear()
        self._noise_ca_maps.clear()

        sw_entry: Dict[str, Any] = {
            "segment": segment_idx,
            "rho": round(rho, 4),
            "mode": "continuous_attenuation" if self.cfg.use_continuous_switch_attenuation else "binary_evict",
            "vel_yx": (round(self._prev_fg_vel[0], 3), round(self._prev_fg_vel[1], 3)),
        }
        if not self.cfg.use_continuous_switch_attenuation:
            sw_entry["evict_frac_t1000"] = round(self._looped_evict_frac(0), 4)
            sw_entry["evict_frac_t750"] = round(self._looped_evict_frac(1), 4)
        self.telemetry["looped_readiness_switches"].append(sw_entry)

    def _looped_evict_frac(self, step_idx: int) -> float:
        """Ultra-clean surgical eviction ceiling (8-20% at t=1000, 3.2-8% at t=750) preserving switch continuity."""
        p0 = max(0.08, min(0.20, 0.06 + 0.25 * self._switch_rho))
        return p0 if step_idx == 0 else (0.40 * p0)

    def note_switch_frame(self, switch_latent_frame: int) -> None:
        """Record the exact latent frame index of the latest prompt switch."""
        self.last_switch_frame = int(switch_latent_frame)
        self.telemetry["switch_latent_frames"].append(int(switch_latent_frame))

    def get_looped_conflict_field(self, device: torch.device) -> Optional[torch.Tensor]:
        """Return continuous Looped ConvNeXt-GRN spatial conflict field `delta in [0, 1]^{1560}`.

        Uses noise-scheduled loop depth `r(t) = (5, 3, 0, 0)` with zero binary top-k thresholds:
        - `step_idx == 0` (`t = 1000`): 5 recurrent passes (`31x31` contour reach).
        - `step_idx == 1` (`t = 750`):  3 recurrent passes (`19x19` contour reach).
        - `step_idx >= 2` (`t in {500, 250}` or clean `t = 0`): returns `None`.
        """
        if (
            not self.cfg.use_looped_readiness
            or self.readiness_blocks_remaining <= 0
            or self.capture_clean_pass
            or self.in_recache_pass
            or self.current_step_idx not in (0, 1)
        ):
            return None

        step_i = int(self.current_step_idx)
        if step_i not in self._cached_conflict_maps:
            seed = self._switch_live_seed if self._switch_live_seed is not None else self._switch_pred_seed
            if seed is None or float(seed.max().item()) <= 1e-6:
                return None
            num_passes = 5 if step_i == 0 else 3
            ready_map = looped_grn_propagate(
                seed,
                num_passes=num_passes,
                patch_features=self.last_patch_features,
                grid_h=self.cfg.grid_h,
                grid_w=self.cfg.grid_w,
            )
            self._cached_conflict_maps[step_i] = ready_map.detach().float().cpu().clamp(0.0, 1.0)
        return self._cached_conflict_maps[step_i].to(device=device)

    def get_looped_local_evict_mask(self, device: torch.device) -> Optional[torch.Tensor]:
        """Return legacy `[1560]` boolean mask when `use_continuous_switch_attenuation=False`."""
        ready_cpu = self.get_looped_conflict_field(torch.device("cpu"))
        if ready_cpu is None:
            return None
        step_i = int(self.current_step_idx)
        if step_i not in self._cached_evict_masks:
            fs = self.cfg.frame_seqlen
            p_step = self._looped_evict_frac(step_i)
            n_drop = max(1, min(fs - self.cfg.m_min, int(round(p_step * fs))))
            evict_cpu = torch.zeros(fs, dtype=torch.bool)
            top_drop = torch.topk(ready_cpu, k=n_drop, dim=-1).indices
            evict_cpu[top_drop] = True
            self._cached_evict_masks[step_i] = evict_cpu
        return self._cached_evict_masks[step_i].to(device=device)

    def finish_block(self) -> None:
        """Advance block-level Looped Spatial Readiness & Switch Trust-Region state after the clean `t = 0` commit pass."""
        self._noise_ca_maps.clear()
        self._reanchor_ca_maps.clear()
        self._switch_tr_ca_maps.clear()
        self._cached_conflict_maps.clear()
        self._cached_evict_masks.clear()
        self._cached_ent_log_bias = None
        for rec in self.entities.values():
            rec.contour_map_frames = None
            rec.live_target_box = None
        if self.readiness_blocks_remaining > 0:
            self.readiness_blocks_remaining -= 1
        if self._switch_tr_blocks_remaining > 0:
            self._switch_tr_blocks_remaining -= 1

    def finalize_block_probe(self, num_frames: int, block_start_frame: int = 0) -> None:
        """Evaluate probe layers across the block using fixed top-M_min frame score & adaptive foreground mask."""
        fs = self.cfg.frame_seqlen
        k_score = min(self.cfg.m_min, fs)
        m_max_cap = min(self.cfg.m_max, fs)
        all_stacked_f: Optional[torch.Tensor] = None

        if self._all_probe_maps:
            all_stacked = torch.stack(list(self._all_probe_maps.values()), dim=0).mean(dim=0)
            self._all_probe_maps.clear()
            if all_stacked.shape[0] == num_frames * fs:
                all_stacked_f = all_stacked.view(num_frames, fs, -1)
                if self.cfg.use_looped_readiness:
                    self.last_ca_block_mean = all_stacked_f
                    fg_energy = F.relu(self.last_ca_block_mean[-1]).amax(dim=-1)  # [1560]
                    fg_looped = looped_grn_propagate(
                        fg_energy,
                        num_passes=3,
                        patch_features=self.last_patch_features,
                        grid_h=self.cfg.grid_h,
                        grid_w=self.cfg.grid_w,
                    )
                    cy, cx = compute_soft_centroid_2d(fg_looped, self.cfg.grid_h, self.cfg.grid_w)
                    if self._prev_fg_centroid is not None:
                        self._prev_fg_vel = (cy - self._prev_fg_centroid[0], cx - self._prev_fg_centroid[1])
                    self._prev_fg_centroid = (cy, cx)
                    self._advected_motion_seed = advect_map_2d(
                        fg_looped, self._prev_fg_vel, self.cfg.grid_h, self.cfg.grid_w
                    )

        # Cross-segment live 2D re-anchoring & diverse multi-view capture for already-active recurring entities
        if all_stacked_f is not None and self.active_ids and (self.cfg.auto_2d_reanchor or self.cfg.max_views_per_entity > 1):
            l_all = all_stacked_f.shape[2]
            for eid in self.active_ids:
                rec = self.entities.get(eid)
                if rec is None or not rec.cur_token_indices:
                    continue
                valid_toks = [t for t in rec.cur_token_indices if 0 <= t < l_all]
                if not valid_toks:
                    continue
                idx_e = torch.tensor(valid_toks, dtype=torch.long)
                other_e = torch.ones(l_all, dtype=torch.bool)
                other_e[idx_e] = False
                pos_e = all_stacked_f[:, :, idx_e].mean(dim=-1)
                neg_e = all_stacked_f[:, :, other_e].max(dim=-1).values if other_e.any() else torch.zeros_like(pos_e)
                scores_e = pos_e - self.cfg.mu_contrast * neg_e  # [F, fs]
                top_vals_e, _ = torch.topk(scores_e, k=k_score, dim=-1)
                f_scores_e = top_vals_e.mean(dim=-1)
                best_f_e = int(torch.argmax(f_scores_e).item())
                best_val_e = float(f_scores_e[best_f_e].item())
                cur_map_e = scores_e[best_f_e]
                mu_e = float(cur_map_e.mean().item())
                sig_e = float(cur_map_e.std().item())
                above_e = int((cur_map_e > (mu_e + self.cfg.kappa_mask * sig_e)).sum().item())
                m_e = max(k_score, min(m_max_cap, above_e))

                sel_e = cur_map_e
                cm_e_cpu: Optional[torch.Tensor] = None
                skip_clean_reanchor = bool(
                    self.cfg.enable_zero_lag_t750_reanchor
                    and (not self.cfg.clean_anchored_t750_reanchor)
                    and rec.contour_map_frames is not None
                )
                if self.cfg.use_looped_readiness:
                    cm_e = looped_grn_propagate(
                        F.relu(cur_map_e),
                        num_passes=3,
                        patch_features=self.last_patch_features,
                        grid_h=self.cfg.grid_h,
                        grid_w=self.cfg.grid_w,
                    ).to(device=cur_map_e.device, dtype=cur_map_e.dtype)
                    sel_e = (cur_map_e - mu_e) / (sig_e + 1e-6) + (cm_e - cm_e.mean()) / (cm_e.std() + 1e-6)
                    cm_e_cpu = cm_e.detach().float().cpu().clamp(0.0, 1.0)
                    if not skip_clean_reanchor:
                        if rec.contour_map is None or rec.contour_map.numel() != fs:
                            rec.contour_map = cm_e_cpu
                        else:
                            rec.contour_map = (0.5 * rec.contour_map + 0.5 * cm_e_cpu).clamp(0.0, 1.0)
                        if self.cfg.clean_anchored_t750_reanchor:
                            cy_c, cx_c = compute_soft_centroid_2d(cm_e_cpu, self.cfg.grid_h, self.cfg.grid_w)
                            if rec.prev_centroid is not None:
                                rec.vel_yx = (
                                    0.5 * rec.vel_yx[0] + 0.5 * (cy_c - rec.prev_centroid[0]),
                                    0.5 * rec.vel_yx[1] + 0.5 * (cx_c - rec.prev_centroid[1]),
                                )
                            rec.prev_centroid = (cy_c, cx_c)
                        elif rec.prev_centroid is None:
                            rec.prev_centroid = compute_soft_centroid_2d(cm_e_cpu, self.cfg.grid_h, self.cfg.grid_w)
                        self._cached_ent_log_bias = None
                _, top_idx_e = torch.topk(sel_e, k=m_e, dim=-1)
                top_idx_i16 = top_idx_e.to(torch.int16).cpu()

                if self.cfg.auto_2d_reanchor and (not rec.manual_target_box) and (not skip_clean_reanchor):
                    # Quantile-trimmed box prevents 1-2 noisy outlier patches from exploding centroid/box
                    new_box = compute_spatial_box(top_idx_i16, self.cfg.grid_h, self.cfg.grid_w, trim_q=0.10)
                    if rec.target_box is None:
                        rec.target_box = new_box
                    else:
                        oy1, ox1, oy2, ox2 = rec.target_box
                        ny1, nx1, ny2, nx2 = new_box
                        rec.target_box = (
                            int(round(0.5 * oy1 + 0.5 * ny1)),
                            int(round(0.5 * ox1 + 0.5 * nx1)),
                            int(round(0.5 * oy2 + 0.5 * ny2)),
                            int(round(0.5 * ox2 + 0.5 * nx2)),
                        )
                    self._cached_ent_log_bias = None

                # Threshold-free dual-view rolling pose refresh: capture the sharpest clean frame in each later segment
                allow_rolling_refresh = self.cfg.use_looped_readiness or (len(rec.views) < self.cfg.max_views_per_entity)
                if (
                    self.cfg.max_views_per_entity > 1
                    and self.current_segment_idx > rec.birth_segment
                    and allow_rolling_refresh
                    and best_val_e > rec.best_view_score
                ):
                    rec.best_view_score = best_val_e
                    rec.pending_view_capture = True
                    rec.pending_view_f_star = best_f_e
                    rec.pending_view_spatial_idx = top_idx_i16

        if not self._probe_maps or not self.candidates:
            self._probe_maps.clear()
            return

        stacked = torch.stack(list(self._probe_maps.values()), dim=0).mean(dim=0)  # [F*S, L_valid]
        self._probe_maps.clear()

        l_valid = stacked.shape[1]
        stacked_f = stacked.view(num_frames, fs, l_valid)

        # Precompute contrastive spatial score maps for all candidates so we can enforce
        # parameter-free argmax patch exclusivity (overlapping phrases cannot split into 2 slots).
        cand_scores_list: List[torch.Tensor] = []
        for cand in self.candidates:
            idx_t = torch.tensor(cand.token_indices, dtype=torch.long)
            w_t = cand.birth_weights
            w_sum = float(w_t.sum().item()) + 1e-6

            other_mask = torch.ones(l_valid, dtype=torch.bool)
            other_mask[idx_t] = False

            pos_map = (stacked_f[:, :, idx_t] * w_t.view(1, 1, -1)).sum(dim=-1) / w_sum
            if other_mask.any():
                neg_map = stacked_f[:, :, other_mask].max(dim=-1).values
            else:
                neg_map = torch.zeros_like(pos_map)
            cand_scores_list.append(pos_map - self.cfg.mu_contrast * neg_map)  # [F, fs]

        cand_owner: Optional[torch.Tensor] = None
        if self.cfg.use_looped_readiness and len(cand_scores_list) > 1:
            cand_owner = torch.argmax(torch.stack(cand_scores_list, dim=0), dim=0)  # [F, fs]

        for c_i, cand in enumerate(self.candidates):
            scores = cand_scores_list[c_i]  # [F, frame_seqlen]
            # Size-independent frame score: mean of fixed top-M_min patches (v2 spec Section 4.4)
            top_min_vals, _ = torch.topk(scores, k=k_score, dim=-1)
            frame_scores = top_min_vals.mean(dim=-1)

            best_f = int(torch.argmax(frame_scores).item())
            best_f_score = float(frame_scores[best_f].item())
            f_scores_cur = scores[best_f]
            mu_cur = float(f_scores_cur.mean().item())
            sigma_cur = float(f_scores_cur.std().item())
            peak_mask = f_scores_cur > (mu_cur + self.cfg.kappa_mask * sigma_cur)
            above_cur = int(peak_mask.sum().item())
            if cand_owner is not None:
                # Scale-invariant argmax patch exclusivity: require owning at least half of
                # this candidate's own peak region (works for both small props and large actors,
                # while suppressing duplicate overlapping spans like "mural" vs "large, colorful mural").
                if above_cur > 0:
                    own_frac = float((cand_owner[best_f][peak_mask] == c_i).float().mean().item())
                else:
                    top_k_idx = torch.topk(f_scores_cur, k=k_score, dim=-1).indices
                    own_frac = float((cand_owner[best_f][top_k_idx] == c_i).float().mean().item())
                if own_frac < 0.5:
                    continue
            m_cur = max(k_score, min(m_max_cap, above_cur))
            if (
                self.cfg.auto_2d_reanchor
                and cand.promoted_entity_id is not None
                and cand.promoted_entity_id in self.entities
            ):
                rec_cur = self.entities[cand.promoted_entity_id]
                if not rec_cur.manual_target_box:
                    _, cur_top_idx = torch.topk(f_scores_cur, k=m_cur, dim=-1)
                    rec_cur.target_box = compute_spatial_box(
                        cur_top_idx.to(torch.int16).cpu(), self.cfg.grid_h, self.cfg.grid_w, trim_q=0.10
                    )
                    self._cached_ent_log_bias = None
            if best_f_score > cand.best_score:
                m_mask = m_cur
                score_for_select = f_scores_cur
                if self.cfg.use_looped_readiness:
                    contour_map = looped_grn_propagate(
                        F.relu(f_scores_cur),
                        num_passes=5,
                        patch_features=self.last_patch_features,
                        grid_h=self.cfg.grid_h,
                        grid_w=self.cfg.grid_w,
                    ).to(device=f_scores_cur.device, dtype=f_scores_cur.dtype)
                    ca_z = (f_scores_cur - f_scores_cur.mean()) / (f_scores_cur.std() + 1e-6)
                    ct_z = (contour_map - contour_map.mean()) / (contour_map.std() + 1e-6)
                    score_for_select = ca_z + ct_z
                    cand.best_contour_map = contour_map.detach().float().cpu().clamp(0.0, 1.0)
                    cm2d = contour_map.float().view(self.cfg.grid_h, self.cfg.grid_w)
                    if self.cfg.grid_h > 2 and self.cfg.grid_w > 2:
                        inter_mean = float(cm2d[1:-1, 1:-1].mean().item())
                        border_vals = torch.cat([cm2d[0, :], cm2d[-1, :], cm2d[1:-1, 0], cm2d[1:-1, -1]])
                        perim_ratio = float(border_vals.mean().item()) / (inter_mean + 1e-6)
                        cand.fg_focus = float(1.0 / (1.0 + 0.35 * perim_ratio))
                if self.cfg.use_svd_leverage_selection:
                    pool_k = min(fs, max(m_mask, m_mask * 2))
                    top_vals, top_idx = torch.topk(score_for_select, k=pool_k, dim=-1)
                    cand.pending_target_m = m_mask
                    cand.pending_pool_scores = top_vals.detach().float().cpu()
                else:
                    _, top_idx = torch.topk(score_for_select, k=m_mask, dim=-1)
                    cand.pending_target_m = m_mask
                    cand.pending_pool_scores = None

                cand.best_score = best_f_score
                cand.pending_capture = True
                cand.pending_f_star = best_f
                cand.pending_global_frame = block_start_frame + best_f
                cand.pending_spatial_idx = top_idx.to(torch.int16).cpu()

    def capture_clean_block_kv(
        self,
        block_idx: int,
        k_unroped: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Slice pre-RoPE `(k, v)` on the clean pass (`t = 0`), overwriting previous capture & live bank copy."""
        if not self.capture_clean_pass:
            return
        fs = self.cfg.frame_seqlen
        mid_feat_blk = min(15, max(0, self.num_blocks - 1))
        if self.cfg.use_looped_readiness and block_idx == mid_feat_blk and k_unroped.shape[1] >= fs:
            # Record normalized head-averaged pre-RoPE patch features [1560, D] of latest clean frame
            k_last = F.normalize(k_unroped[0, -fs:].detach().float(), dim=-1).mean(dim=1)
            self.last_patch_features = F.normalize(k_last, dim=-1).cpu()
            # Cache Frame-0 mid-block normalized V once for parameter-free Sink-Novelty ranking
            if self._sink_mid_v is None and v.shape[1] >= fs:
                v0 = F.normalize(v[0, :fs].detach().float(), dim=-1).mean(dim=1)
                self._sink_mid_v = F.normalize(v0, dim=-1).cpu()

        # Cross-segment sharp dual-view capture (`views[0]=birth anchor`, `views[1]=latest sharp pose`)
        for eid in self.active_ids:
            rec = self.entities.get(eid)
            if rec is None or not rec.pending_view_capture or rec.pending_view_spatial_idx is None:
                continue
            f_off_v = rec.pending_view_f_star * fs
            if f_off_v + fs > k_unroped.shape[1]:
                continue
            s_idx_v = rec.pending_view_spatial_idx.long().to(device=k_unroped.device)
            k_sl_v = k_unroped[:1, f_off_v : f_off_v + fs][:, s_idx_v].detach()
            v_sl_v = v[:1, f_off_v : f_off_v + fs][:, s_idx_v].detach()
            if self.cfg.device_offload_dormant:
                k_sl_v = k_sl_v.cpu()
                v_sl_v = v_sl_v.cpu()
            if block_idx == 0:
                proto_v = F.normalize(k_sl_v.float().mean(dim=1).flatten().cpu(), dim=0)
                if self.cfg.use_looped_readiness:
                    # Threshold-free dual-view rolling pose refresh: never blocked by Block-0 DC cosine bias
                    vw_box = compute_spatial_box(
                        rec.pending_view_spatial_idx, self.cfg.grid_h, self.cfg.grid_w, trim_q=0.10
                    )
                    if len(rec.views) < self.cfg.max_views_per_entity:
                        new_vw = EntityView(
                            spatial_idx=rec.pending_view_spatial_idx,
                            src_box=vw_box,
                            k_blocks={},
                            v_blocks={},
                            key_proto=proto_v,
                            segment_idx=self.current_segment_idx,
                        )
                        rec.views.append(new_vw)
                        rec._pending_view_target = new_vw
                    else:
                        tgt_vw = rec.views[-1]
                        tgt_vw.spatial_idx = rec.pending_view_spatial_idx
                        tgt_vw.src_box = vw_box
                        tgt_vw.key_proto = proto_v
                        tgt_vw.segment_idx = self.current_segment_idx
                        tgt_vw.k_blocks.clear()
                        tgt_vw.v_blocks.clear()
                        rec._pending_view_target = tgt_vw
                    if rec.last_view_refresh_seg != self.current_segment_idx:
                        rec.last_view_refresh_seg = self.current_segment_idx
                        self.telemetry["multiview_cross_seg_captures"] = (
                            int(self.telemetry["multiview_cross_seg_captures"]) + 1
                        )
                else:
                    sims_v = [
                        float(F.cosine_similarity(proto_v.unsqueeze(0), vo.key_proto.unsqueeze(0)).item())
                        for vo in rec.views
                        if vo.key_proto is not None
                    ]
                    is_div = (not sims_v) or (max(sims_v) < self.cfg.view_diversity_cos_thresh)
                    if is_div and len(rec.views) < self.cfg.max_views_per_entity:
                        new_vw = EntityView(
                            spatial_idx=rec.pending_view_spatial_idx,
                            src_box=compute_spatial_box(rec.pending_view_spatial_idx, self.cfg.grid_h, self.cfg.grid_w),
                            k_blocks={},
                            v_blocks={},
                            key_proto=proto_v,
                            segment_idx=self.current_segment_idx,
                        )
                        rec.views.append(new_vw)
                        rec._pending_view_target = new_vw
                        self.telemetry["multiview_cross_seg_captures"] = (
                            int(self.telemetry["multiview_cross_seg_captures"]) + 1
                        )
                    else:
                        rec._pending_view_target = None
            if rec._pending_view_target is not None:
                rec._pending_view_target.k_blocks[block_idx] = k_sl_v
                rec._pending_view_target.v_blocks[block_idx] = v_sl_v

        if not self.candidates:
            return
        for cand in self.candidates:
            if not cand.pending_capture or cand.pending_spatial_idx is None:
                continue
            f_off = cand.pending_f_star * fs
            s_idx = cand.pending_spatial_idx.long().to(device=k_unroped.device)
            if (
                block_idx == 0
                and self.cfg.use_svd_leverage_selection
                and cand.pending_target_m > 0
                and int(s_idx.numel()) > cand.pending_target_m
            ):
                k_pool = k_unroped[0, f_off : f_off + fs][s_idx].detach()
                lev = compute_ridge_leverage_scores(k_pool)
                # Give the standardized attention and leverage scores equal weight.
                lev_z = (lev - lev.mean()) / (lev.std() + 1e-6)
                if cand.pending_pool_scores is not None and int(cand.pending_pool_scores.numel()) == int(s_idx.numel()):
                    ca = cand.pending_pool_scores.to(device=lev.device, dtype=lev.dtype)
                else:
                    ca = torch.linspace(1.0, 0.0, steps=int(s_idx.numel()), device=lev.device, dtype=lev.dtype)
                ca_z = (ca - ca.mean()) / (ca.std() + 1e-6)
                combined = ca_z + lev_z
                _, keep_pos = torch.topk(combined, k=cand.pending_target_m, dim=-1)
                self.telemetry["leverage_reranks"] += 1
                self.telemetry["leverage_pool_tokens"] += s_idx.numel()
                self.telemetry["leverage_selected_tokens"] += keep_pos.numel()
                s_idx = s_idx[keep_pos]
                cand.pending_spatial_idx = s_idx.to(torch.int16).cpu()
                cand.pending_pool_scores = None
            k_slice = k_unroped[:1, f_off : f_off + fs][:, s_idx].detach()
            v_slice = v[:1, f_off : f_off + fs][:, s_idx].detach()
            if self.cfg.device_offload_dormant:
                k_slice = k_slice.cpu()
                v_slice = v_slice.cpu()
            cand.best_k[block_idx] = k_slice
            cand.best_v[block_idx] = v_slice
            cand.best_spatial_idx = cand.pending_spatial_idx
            cand.best_global_frame = cand.pending_global_frame
            if self.cfg.use_looped_readiness and block_idx == mid_feat_blk and self._sink_mid_v is not None:
                v_cand_m = F.normalize(v_slice[0].detach().float(), dim=-1).mean(dim=1)
                v_cand_m = F.normalize(v_cand_m, dim=-1).cpu()
                if cand.pending_global_frame == 0:
                    # Measure temporal V change against the last frame in block 0 so static Frame-0 walls get true low novelty
                    if v.shape[1] >= 2 * fs:
                        v_end = F.normalize(v[0, -fs:].detach().float(), dim=-1).mean(dim=1)
                        v_end = F.normalize(v_end, dim=-1).cpu()
                        v_ref_m = v_end[cand.pending_spatial_idx.long().clamp(0, fs - 1)]
                        cos_s = (v_cand_m * v_ref_m).sum(dim=-1).clamp(-1.0, 1.0)
                        cand.sink_novelty = float((1.0 - cos_s).clamp(0.0, 1.0).mean().item())
                    else:
                        cand.sink_novelty = 0.5
                else:
                    v_sink_m = self._sink_mid_v[cand.pending_spatial_idx.long().clamp(0, fs - 1)]
                    cos_s = (v_cand_m * v_sink_m).sum(dim=-1).clamp(-1.0, 1.0)
                    cand.sink_novelty = float((1.0 - cos_s).clamp(0.0, 1.0).mean().item())
            self.telemetry["clean_captures_recorded"] = int(self.telemetry["clean_captures_recorded"]) + 1
            # If already promoted intra-segment, update or append diverse view on live bank copy
            if cand.promoted_entity_id is not None and cand.promoted_entity_id in self.entities:
                rec = self.entities[cand.promoted_entity_id]
                rec.sink_novelty = cand.sink_novelty
                if cand.best_contour_map is not None:
                    rec.contour_map = cand.best_contour_map
                new_box = compute_spatial_box(
                    cand.best_spatial_idx,
                    self.cfg.grid_h,
                    self.cfg.grid_w,
                    trim_q=0.10 if self.cfg.use_looped_readiness else 0.0,
                )
                if self.cfg.max_views_per_entity <= 1 or not rec.views:
                    rec.spatial_idx = cand.best_spatial_idx
                    rec.src_box = new_box
                    rec.k_blocks[block_idx] = k_slice
                    rec.v_blocks[block_idx] = v_slice
                    if rec.views:
                        rec.views[0].spatial_idx = cand.best_spatial_idx
                        rec.views[0].src_box = new_box
                        rec.views[0].k_blocks[block_idx] = k_slice
                        rec.views[0].v_blocks[block_idx] = v_slice
                else:
                    # Multi-view update: build/append a distinct view if key prototype differs
                    target_view = rec.views[-1]
                    if block_idx == 0:
                        proto = F.normalize(k_slice.float().mean(dim=1).flatten().cpu(), dim=0)
                        sims = [
                            float(F.cosine_similarity(proto.unsqueeze(0), v_obj.key_proto.unsqueeze(0)).item())
                            for v_obj in rec.views
                            if v_obj.key_proto is not None
                        ]
                        is_diverse = (not sims) or (max(sims) < self.cfg.view_diversity_cos_thresh)
                        if is_diverse and len(rec.views) < self.cfg.max_views_per_entity:
                            target_view = EntityView(
                                spatial_idx=cand.best_spatial_idx,
                                src_box=new_box,
                                k_blocks={},
                                v_blocks={},
                                key_proto=proto,
                            )
                            rec.views.append(target_view)
                        else:
                            target_view.spatial_idx = cand.best_spatial_idx
                            target_view.src_box = new_box
                            target_view.key_proto = proto
                    target_view.k_blocks[block_idx] = k_slice
                    target_view.v_blocks[block_idx] = v_slice
                rec.quota = min(rec.quota, rec.stored_tokens)

    def clear_pending_captures(self) -> None:
        for cand in self.candidates:
            cand.pending_capture = False
        for rec in self.entities.values():
            rec.pending_view_capture = False
            rec._pending_view_target = None

    def maybe_activate_intra_segment(self, local_window_start_frame: int) -> None:
        """Promote any candidate whose captured frame `f*` has left `K_local` (v2 spec Section 4.4 & 4.8)."""
        if not self.cfg.enable_intra_segment_activation or not self.candidates:
            return
        promoted_any = False
        max_slots = max(1, min(self.cfg.max_active_entities, self.cfg.b_ent // max(1, self.cfg.m_min)))
        for cand in self.candidates:
            if cand.promoted_entity_id is not None:
                continue
            if cand.best_spatial_idx is None or len(cand.best_k) == 0 or cand.best_global_frame < 0:
                continue
            nov_thr = float(self.cfg.static_sink_novelty_thresh)
            if (
                self.cfg.filter_static_backdrop_entities
                and cand.sink_novelty < nov_thr
                and (bool(self.active_ids) or any(c is not cand and c.sink_novelty >= nov_thr for c in self.candidates))
            ):
                continue
            if cand.best_global_frame < local_window_start_frame:
                # Protect recurring foreground subjects: do not let a lower-priority newborn prop
                # displace an already-active higher-priority recurring character!
                cand_fg = (0.85 + 0.15 * cand.fg_focus) if self.cfg.use_looped_readiness else 1.0
                cand_nov = (0.5 + float(cand.sink_novelty)) if self.cfg.use_looped_readiness else 1.0
                cand_prio = float(cand.role_priority * cand_fg * cand_nov)
                if len(self.active_ids) >= max_slots:
                    min_active_prio = min(self._entity_priority(self.entities[aid], 1.0) for aid in self.active_ids)
                    if cand_prio <= min_active_prio:
                        continue

                eid = self._next_entity_id
                self._next_entity_id += 1
                src_box = compute_spatial_box(
                    cand.best_spatial_idx,
                    self.cfg.grid_h,
                    self.cfg.grid_w,
                    trim_q=0.10 if self.cfg.use_looped_readiness else 0.0,
                )
                rec = EntityRecord(
                    entity_id=eid,
                    name=cand.name,
                    head=cand.head,
                    birth_segment=self.current_segment_idx,
                    token_embeds=cand.token_embeds,
                    spatial_idx=cand.best_spatial_idx,
                    k_blocks=dict(cand.best_k),
                    v_blocks=dict(cand.best_v),
                    last_active_segment=self.current_segment_idx,
                    status="active",
                    quota=0,
                    number=cand.number,
                    gender_hint=cand.gender_hint,
                    src_box=src_box,
                    target_box=src_box if self.cfg.auto_2d_reanchor else None,
                    fg_focus=cand.fg_focus,
                    sink_novelty=cand.sink_novelty,
                    role_priority=cand.role_priority,
                    active_segment_count=1,
                    contour_map=cand.best_contour_map,
                    cur_token_indices=list(cand.token_indices),
                )
                self._cached_ent_log_bias = None
                # Populate View-0 prototype so future segments can accurately measure view diversity
                if 0 in rec.k_blocks and rec.views:
                    rec.views[0].key_proto = F.normalize(rec.k_blocks[0].float().mean(dim=1).flatten().cpu(), dim=0)
                self.entities[eid] = rec
                cand.promoted_entity_id = eid
                if self._matches_shot_plan_active(rec):
                    if eid not in self.active_ids:
                        self.active_ids.append(eid)
                else:
                    rec.status = "dormant"
                    rec.quota = 0
                    if eid not in self.dormant_ids:
                        self.dormant_ids.append(eid)
                promoted_any = True
                self.telemetry["events"].append({
                    "segment": self.current_segment_idx,
                    "event": "intra_segment_activated",
                    "entity_id": eid,
                    "name": cand.name,
                    "f_star": cand.best_global_frame,
                    "tokens": rec.stored_tokens,
                })
        if promoted_any and self.active_ids:
            rel_scores = {eid: self._entity_priority(self.entities[eid], 1.0) for eid in self.active_ids}
            last_seg_map = {eid: self.entities[eid].last_active_segment for eid in self.active_ids}
            max_tok_map = {eid: self.entities[eid].stored_tokens for eid in self.active_ids}
            alloc, demoted = allocate_bounded_quotas(
                self.active_ids, rel_scores, last_seg_map,
                b_ent=self.cfg.b_ent, m_min=self.cfg.m_min, m_max=self.cfg.m_max,
                entity_max_tokens=max_tok_map,
                max_entities=self.cfg.max_active_entities,
            )
            self.active_ids = list(alloc.keys())
            for eid in self.active_ids:
                self.entities[eid].status = "active"
                self.entities[eid].quota = min(alloc[eid], self.entities[eid].stored_tokens)
            for eid in demoted:
                self.entities[eid].status = "dormant"
                self.entities[eid].quota = 0
                if eid not in self.dormant_ids:
                    self.dormant_ids.append(eid)
            # Apply current shot plan's target boxes & mirror flags to newly promoted entities
            self._apply_shot_plan_boxes_to_active()
        if promoted_any:
            self._enforce_dormant_budget(self.current_segment_idx)

    def _promote_candidates_from_prev_segment(self) -> None:
        prev_seg = self.current_segment_idx
        for cand in self.candidates:
            if cand.promoted_entity_id is not None:
                continue  # Already promoted intra-segment
            if cand.best_spatial_idx is None or len(cand.best_k) == 0:
                continue
            nov_thr = float(self.cfg.static_sink_novelty_thresh)
            if (
                self.cfg.filter_static_backdrop_entities
                and cand.sink_novelty < nov_thr
                and (bool(self.active_ids) or any(c is not cand and c.sink_novelty >= nov_thr for c in self.candidates))
            ):
                continue
            if prev_seg == 0 and self.cfg.use_p1_sink_masking:
                self.p1_sink_entities.append((
                    cand.name, cand.head, cand.token_embeds, cand.best_spatial_idx.long(),
                ))
                if not self.cfg.track_p0_entities:
                    continue

            eid = self._next_entity_id
            self._next_entity_id += 1
            rec = EntityRecord(
                entity_id=eid,
                name=cand.name,
                head=cand.head,
                birth_segment=prev_seg,
                token_embeds=cand.token_embeds,
                spatial_idx=cand.best_spatial_idx,
                k_blocks=cand.best_k,
                v_blocks=cand.best_v,
                last_active_segment=prev_seg,
                status="dormant",
                quota=0,
                number=cand.number,
                gender_hint=cand.gender_hint,
                src_box=compute_spatial_box(
                    cand.best_spatial_idx,
                    self.cfg.grid_h,
                    self.cfg.grid_w,
                    trim_q=0.10 if self.cfg.use_looped_readiness else 0.0,
                ),
                fg_focus=cand.fg_focus,
                sink_novelty=cand.sink_novelty,
                role_priority=cand.role_priority,
                contour_map=cand.best_contour_map,
            )
            if 0 in rec.k_blocks and rec.views:
                rec.views[0].key_proto = F.normalize(rec.k_blocks[0].float().mean(dim=1).flatten().cpu(), dim=0)
            self.entities[eid] = rec
            self.dormant_ids.append(eid)
            self.telemetry["events"].append({
                "segment": prev_seg,
                "event": "born_pinned",
                "entity_id": eid,
                "name": cand.name,
                "tokens": rec.stored_tokens,
            })

    def _route_entities_for_prompt(
        self,
        segment_idx: int,
        cleaned_prompt: str,
        cur_embeds_valid: torch.Tensor,
        defer_eviction: bool = False,
    ) -> None:
        rel_scores: Dict[int, float] = {}
        shot_ids: List[int] = []
        dormant_ids: List[int] = []

        live_records = [rec for rec in self.entities.values() if rec.status != "evicted"]
        coref_info = [
            {
                "entity_id": rec.entity_id,
                "name": rec.name,
                "head": rec.head,
                "prev_was_active": (rec.status == "active"),
                "last_active_segment": rec.last_active_segment,
                "number": rec.number,
                "gender_hint": rec.gender_hint,
            }
            for rec in live_records
        ]
        coref_map = resolve_entity_specific_coreference(
            coref_info,
            cleaned_prompt,
            enable_coref=self.cfg.enable_coref,
            enable_shot_filter=self.cfg.enable_shot_presence_filter,
            w_coref=self.cfg.w_coref,
        )

        for rec in live_records:
            eid = rec.entity_id
            omega_lex = compute_entity_lexical_persistence(
                rec.token_embeds, cur_embeds_valid, self.cfg.w_lo, self.cfg.w_hi
            )
            omega_coref, shot_allowed = coref_map[eid]
            omega_bar = max(omega_lex, omega_coref)
            r_e = omega_bar >= self.cfg.tau_ref
            s_e = r_e and shot_allowed

            if s_e:
                rel_scores[eid] = self._entity_priority(rec, omega_bar)
                shot_ids.append(eid)
            else:
                dormant_ids.append(eid)

        last_seg_map = {eid: self.entities[eid].last_active_segment for eid in shot_ids}
        max_tok_map = {eid: self.entities[eid].stored_tokens for eid in shot_ids}
        alloc, overflow_demoted = allocate_bounded_quotas(
            shot_ids,
            rel_scores,
            last_seg_map,
            b_ent=self.cfg.b_ent,
            m_min=self.cfg.m_min,
            m_max=self.cfg.m_max,
            entity_max_tokens=max_tok_map,
            max_entities=self.cfg.max_active_entities,
        )

        self.active_ids = list(alloc.keys())
        for eid in self.active_ids:
            rec = self.entities[eid]
            rec.status = "active"
            rec.quota = min(alloc[eid], rec.stored_tokens)
            if not defer_eviction:
                if segment_idx > rec.last_active_segment:
                    rec.active_segment_count += 1
                rec.last_active_segment = segment_idx

        all_dorm = dormant_ids + overflow_demoted
        if self.cfg.active_only_no_dormant:
            for eid in all_dorm:
                rec = self.entities[eid]
                rec.status = "evicted"
                rec.quota = 0
                rec.k_blocks.clear()
                rec.v_blocks.clear()
                rec.views.clear()
            self.dormant_ids = []
            dorm_tok_total = 0
        else:
            for eid in all_dorm:
                rec = self.entities[eid]
                rec.status = "dormant"
                rec.quota = 0

            if defer_eviction:
                self.dormant_ids = all_dorm
                dorm_tok_total = sum(self.entities[eid].stored_tokens for eid in all_dorm)
            else:
                dorm_tok_total = self._enforce_dormant_budget(segment_idx)

        # Optional P1 sink read-time masking index computation
        if self.cfg.use_p1_sink_masking and self.p1_sink_entities:
            mask_idx_list = []
            for name, head, tok_emb, s_idx in self.p1_sink_entities:
                o_lex = compute_entity_lexical_persistence(tok_emb, cur_embeds_valid, self.cfg.w_lo, self.cfg.w_hi)
                o_cor, s_ok = detect_coreference_and_presence(
                    name, head, cleaned_prompt, True, self.cfg.enable_coref, self.cfg.enable_shot_presence_filter, self.cfg.w_coref
                )
                if not ((max(o_lex, o_cor) > self.cfg.tau_ref) and s_ok):
                    # Mask across all sink frames (0..sink_frames-1)
                    for f in range(self.cfg.sink_frames):
                        mask_idx_list.append(s_idx + f * self.cfg.frame_seqlen)
            self.p1_dormant_indices = torch.cat(mask_idx_list).unique() if mask_idx_list else None
        else:
            self.p1_dormant_indices = None

        self.telemetry["segments"].append({
            "segment": segment_idx,
            "prompt": cleaned_prompt,
            "active_entities": [(eid, self.entities[eid].name, self.entities[eid].quota) for eid in self.active_ids],
            "dormant_entities": [(eid, self.entities[eid].name) for eid in self.dormant_ids],
            "active_entity_tokens": sum(self.entities[eid].quota for eid in self.active_ids),
            "dormant_tokens": dorm_tok_total,
        })

    def get_active_entity_kv_with_layout(
        self,
        block_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[
        Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            List[Tuple[int, int, Optional[Tuple[int, int, int, int]]]],
        ]
    ]:
        """Gather active entity `(k_unroped, v, temporal_slots, spatial_idx, ent_slices)` for `block_idx`.

        Supports multi-view records, 2D spatial RoPE remapping (`B_src -> B_tgt`, optional `mirror_x`),
        and returns `(s0, s1, target_box)` slices for region-gated SDPA masking.
        """
        if not self.should_inject_entities():
            return None

        k_parts, v_parts, t_parts, s_parts = [], [], [], []
        ent_slices: List[Tuple[int, int, Optional[Tuple[int, int, int, int]]]] = []
        slice_eids: List[int] = []
        cursor = 0

        for slot_offset, eid in enumerate(self.active_ids):
            rec = self.entities[eid]
            q_total = min(rec.quota, rec.stored_tokens)
            if q_total <= 0:
                continue

            # Collect views that have this block_idx populated
            avail_views = [vw for vw in rec.views if block_idx in vw.k_blocks and vw.spatial_idx.numel() > 0]
            if not avail_views:
                if block_idx in rec.k_blocks and rec.spatial_idx.numel() > 0:
                    avail_views = [
                        EntityView(
                            spatial_idx=rec.spatial_idx,
                            src_box=rec.src_box or compute_spatial_box(rec.spatial_idx, self.cfg.grid_h, self.cfg.grid_w),
                            k_blocks=rec.k_blocks,
                            v_blocks=rec.v_blocks,
                        )
                    ]
                else:
                    continue

            n_views = len(avail_views)
            per_view_base = q_total // n_views
            rem = q_total - per_view_base * n_views

            ent_start = cursor
            # Fixed-layout entity temporal slots strictly inside [S, S+2] (zero overlap with K_local/Q)
            slot = self.cfg.sink_frames if self.cfg.rope_slot_mode == "shared" else (self.cfg.sink_frames + (slot_offset % 3))

            for v_i, vw in enumerate(avail_views):
                v_take = min(int(vw.spatial_idx.numel()), per_view_base + (1 if v_i < rem else 0))
                if v_take <= 0:
                    continue
                k_part = vw.k_blocks[block_idx][:, :v_take].to(device=device, dtype=dtype)
                v_part = vw.v_blocks[block_idx][:, :v_take].to(device=device, dtype=dtype)
                s_part = vw.spatial_idx[:v_take].to(device=device, dtype=torch.long)

                eff_target_box = (
                    rec.live_target_box
                    if (rec.live_target_box is not None and not rec.manual_target_box)
                    else rec.target_box
                )
                if self.cfg.enable_spatial_rope_remap and (eff_target_box is not None or rec.mirror_x):
                    tgt_box = eff_target_box if eff_target_box is not None else vw.src_box
                    if rec.manual_target_box:
                        s_part = remap_spatial_indices(
                            s_part,
                            src_box=vw.src_box,
                            tgt_box=tgt_box,
                            grid_h=self.cfg.grid_h,
                            grid_w=self.cfg.grid_w,
                            mirror_x=rec.mirror_x,
                        )
                    elif self.cfg.use_isotropic_scale_rope:
                        # Aspect-preserving isotropic similarity transform: far=small, near=big, zero distortion
                        s_part = similarity_remap_spatial_indices(
                            s_part,
                            src_box=vw.src_box,
                            tgt_box=tgt_box,
                            grid_h=self.cfg.grid_h,
                            grid_w=self.cfg.grid_w,
                            mirror_x=rec.mirror_x,
                        )
                    else:
                        # Aspect-preserving translation for auto-reanchored boxes prevents face/body stretching
                        s_part = translate_spatial_indices(
                            s_part,
                            src_box=vw.src_box,
                            tgt_box=tgt_box,
                            grid_h=self.cfg.grid_h,
                            grid_w=self.cfg.grid_w,
                            mirror_x=rec.mirror_x,
                        )

                t_part = torch.full((v_take,), slot, device=device, dtype=torch.long)
                k_parts.append(k_part)
                v_parts.append(v_part)
                t_parts.append(t_part)
                s_parts.append(s_part)
                cursor += v_take

            if cursor > ent_start:
                eff_slice_box = (
                    rec.live_target_box
                    if (rec.live_target_box is not None and not rec.manual_target_box)
                    else rec.target_box
                )
                ent_slices.append((ent_start, cursor, eff_slice_box))
                slice_eids.append(eid)

        if not k_parts:
            self._last_active_slice_eids = []
            return None
        self._last_active_slice_eids = slice_eids
        return (
            torch.cat(k_parts, dim=1),
            torch.cat(v_parts, dim=1),
            torch.cat(t_parts, dim=0),
            torch.cat(s_parts, dim=0),
            ent_slices,
        )

    def get_cached_ent_log_bias(
        self,
        gen_frame: int,
        n_ent: int,
        ent_slices: Sequence[Tuple[int, int, Optional[Tuple[int, int, int, int]]]],
        device: torch.device,
    ) -> torch.Tensor:
        """Return chunk-cached `[1, 1, gen_frame*fs, n_ent]` soft contour ownership log-bias (built once per chunk)."""
        slice_eids = tuple(self._last_active_slice_eids[: len(ent_slices)])
        cache_key = (int(gen_frame), int(n_ent), tuple(ent_slices), slice_eids, int(self._reanchor_version), str(device))
        if self._cached_ent_log_bias is not None and self._cached_ent_log_bias[0] == cache_key:
            return self._cached_ent_log_bias[1]

        fs = self.cfg.frame_seqlen
        ent_contour_slices: List[
            Tuple[int, int, Optional[torch.Tensor], Optional[Tuple[int, int, int, int]]]
        ] = []
        for idx, (s0, s1, box) in enumerate(ent_slices):
            eid = slice_eids[idx] if idx < len(slice_eids) else None
            rec = self.entities.get(eid) if eid is not None else None
            if rec is None or rec.manual_target_box:
                c_map = None
            elif (
                rec.contour_map_frames is not None
                and rec.contour_map_frames.ndim == 2
                and tuple(rec.contour_map_frames.shape) == (gen_frame, fs)
            ):
                c_map = rec.contour_map_frames
            else:
                c_map = rec.contour_map
            ent_contour_slices.append((s0, s1, c_map, box))

        log_bias = build_soft_contour_ent_log_bias(
            gen_frame=gen_frame,
            n_ent=n_ent,
            ent_contour_slices=ent_contour_slices,
            grid_h=self.cfg.grid_h,
            grid_w=self.cfg.grid_w,
            peak_normalize=bool(self.cfg.peak_normalize_contour),
            device=device,
        )
        self._cached_ent_log_bias = (cache_key, log_bias)
        return log_bias

    def get_active_entity_kv(
        self,
        block_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Gather active entity `(k_unroped, v, temporal_slots, spatial_idx)` for block `block_idx`."""
        packed = self.get_active_entity_kv_with_layout(block_idx, device=device, dtype=dtype)
        if packed is None:
            return None
        return packed[0], packed[1], packed[2], packed[3]

    def record_active_attention_size(self, num_tokens: int, num_entity_tokens: int = 0) -> None:
        if num_tokens > int(self.telemetry["max_active_kv_tokens"]):
            self.telemetry["max_active_kv_tokens"] = int(num_tokens)
        if num_entity_tokens > 0:
            self.telemetry["entity_inject_calls"] = int(self.telemetry["entity_inject_calls"]) + 1
            if num_entity_tokens > int(self.telemetry["max_entity_tokens_injected"]):
                self.telemetry["max_entity_tokens_injected"] = int(num_entity_tokens)
