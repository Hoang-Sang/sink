"""Elastic Entity Bank: two-pass streaming argmax capture, 3-way routing, and LRU dormant storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from .config import EntitySinkConfig
from .text_entities import (
    NounSpan,
    align_spans_to_umt5_tokens,
    clean_prompt,
    compute_entity_lexical_persistence,
    compute_token_birth_weights,
    detect_coreference_and_presence,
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
    best_score: float = -1e9
    best_f_star_in_block: int = 0
    best_spatial_idx: Optional[torch.Tensor] = None
    best_k: Dict[int, torch.Tensor] = field(default_factory=dict)
    best_v: Dict[int, torch.Tensor] = field(default_factory=dict)
    pending_capture: bool = False
    pending_f_star: int = 0
    pending_spatial_idx: Optional[torch.Tensor] = None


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

    @property
    def stored_tokens(self) -> int:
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
        self.current_chunk_is_p1_sink: bool = False
        self._probe_maps: Dict[int, torch.Tensor] = {}

        self.candidates: List[NewbornCandidate] = []
        self.entities: Dict[int, EntityRecord] = {}
        self._next_entity_id: int = 1

        self.active_ids: List[int] = []
        self.dormant_ids: List[int] = []

        # Optional P1 sink entity registration (non-destructive read-time index gathering)
        self.p1_sink_entities: List[Tuple[str, str, torch.Tensor, torch.Tensor]] = []
        self.p1_dormant_indices: Optional[torch.Tensor] = None

        self.telemetry: Dict[str, object] = {
            "max_active_kv_tokens": 0,
            "max_dormant_tokens": 0,
            "segments": [],
            "events": [],
        }

    def begin_segment(
        self,
        segment_idx: int,
        raw_prompt: str,
        prompt_embeds: torch.Tensor,
        valid_len: int,
        tokenizer_wrapper,
    ) -> None:
        """Register prompt history and initialize newborn entity candidates (or P1 sink indices)."""
        cleaned = clean_prompt(raw_prompt)
        embeds_cpu = prompt_embeds[0, :valid_len].detach().cpu()

        # First evaluate routing of previously stored entities before finalizing history
        if segment_idx > 0:
            self._promote_candidates_from_prev_segment()
            self._route_entities_for_prompt(segment_idx, cleaned, embeds_cpu)

        self.current_segment_idx = segment_idx
        self.current_valid_len = valid_len
        self.candidates = []
        self._probe_maps = {}

        spans = extract_noun_chunks(cleaned, self.cfg.boilerplate_nouns)
        span_tokens = align_spans_to_umt5_tokens(cleaned, spans, tokenizer_wrapper)

        if segment_idx == 0:
            # P1 enters K_sink; optionally track spans for read-time sink index gathering
            if self.cfg.use_p1_sink_masking:
                uniform_w = torch.ones(valid_len, dtype=torch.float32)
                for sp in spans:
                    toks = span_tokens.get(sp.text)
                    if toks:
                        self.candidates.append(NewbornCandidate(
                            name=sp.text,
                            head=sp.head,
                            token_indices=toks,
                            birth_weights=uniform_w[toks],
                            token_embeds=embeds_cpu[toks],
                        ))
        else:
            birth_w = compute_token_birth_weights(
                embeds_cpu, valid_len, self.prompt_history_embeds, self.cfg.w_lo, self.cfg.w_hi
            )
            existing_heads = {rec.head for rec in self.entities.values() if rec.status != "evicted"}
            for sp in spans:
                toks = span_tokens.get(sp.text)
                if not toks or sp.head in existing_heads:
                    continue
                mean_w = float(birth_w[toks].mean().item())
                if mean_w > self.cfg.tau_birth:
                    self.candidates.append(NewbornCandidate(
                        name=sp.text,
                        head=sp.head,
                        token_indices=toks,
                        birth_weights=birth_w[toks],
                        token_embeds=embeds_cpu[toks],
                    ))

        self.prompt_history_clean.append(cleaned)
        self.prompt_history_embeds.append((embeds_cpu, valid_len))

    def record_cross_attn(self, block_idx: int, centered_attn: torch.Tensor) -> None:
        """Store head-averaged spatially centered cross-attn `[B, F*frame_seqlen, L_valid]`."""
        if not self.probe_active or not self.candidates:
            return
        self._probe_maps[block_idx] = centered_attn[0].detach().float().cpu()

    def finalize_block_probe(self, num_frames: int) -> None:
        """Evaluate accumulated probe layers across the block and latch pending clean-pass captures."""
        if not self._probe_maps or not self.candidates:
            self._probe_maps.clear()
            return

        stacked = torch.stack(list(self._probe_maps.values()), dim=0).mean(dim=0)  # [F*S, L_valid]
        self._probe_maps.clear()

        l_valid = stacked.shape[1]
        fs = self.cfg.frame_seqlen
        stacked_f = stacked.view(num_frames, fs, l_valid)

        for cand in self.candidates:
            idx_t = torch.tensor(cand.token_indices, dtype=torch.long)
            w_t = cand.birth_weights
            w_sum = float(w_t.sum().item()) + 1e-6

            other_mask = torch.ones(l_valid, dtype=torch.bool)
            other_mask[idx_t] = False
            n_other = max(1, int(other_mask.sum().item()))

            pos_map = (stacked_f[:, :, idx_t] * w_t.view(1, 1, -1)).sum(dim=-1) / w_sum
            if other_mask.any():
                neg_map = stacked_f[:, :, other_mask].sum(dim=-1) / n_other
            else:
                neg_map = torch.zeros_like(pos_map)

            scores = pos_map - self.cfg.mu_contrast * neg_map  # [F, frame_seqlen]
            m_cap = min(self.cfg.m_max, fs)
            top_vals, top_idx = torch.topk(scores, k=m_cap, dim=-1)
            frame_scores = top_vals.mean(dim=-1)

            best_f = int(torch.argmax(frame_scores).item())
            best_f_score = float(frame_scores[best_f].item())
            if best_f_score > cand.best_score:
                cand.best_score = best_f_score
                cand.pending_capture = True
                cand.pending_f_star = best_f
                cand.pending_spatial_idx = top_idx[best_f].to(torch.int16).cpu()

    def capture_clean_block_kv(
        self,
        block_idx: int,
        k_unroped: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Slice pre-RoPE `(k, v)` on the 5th clean pass (`context_timestep == 0`)."""
        if not self.capture_clean_pass or not self.candidates:
            return

        fs = self.cfg.frame_seqlen
        for cand in self.candidates:
            if not cand.pending_capture or cand.pending_spatial_idx is None:
                continue
            f_off = cand.pending_f_star * fs
            s_idx = cand.pending_spatial_idx.long().to(device=k_unroped.device)
            k_slice = k_unroped[:1, f_off : f_off + fs][:, s_idx].detach()
            v_slice = v[:1, f_off : f_off + fs][:, s_idx].detach()
            if self.cfg.device_offload_dormant:
                k_slice = k_slice.cpu()
                v_slice = v_slice.cpu()
            cand.best_k[block_idx] = k_slice
            cand.best_v[block_idx] = v_slice
            cand.best_spatial_idx = cand.pending_spatial_idx

    def clear_pending_captures(self) -> None:
        for cand in self.candidates:
            cand.pending_capture = False

    def _promote_candidates_from_prev_segment(self) -> None:
        prev_seg = self.current_segment_idx
        for cand in self.candidates:
            if cand.best_spatial_idx is None or len(cand.best_k) == 0:
                continue
            if prev_seg == 0 and self.cfg.use_p1_sink_masking:
                self.p1_sink_entities.append((
                    cand.name, cand.head, cand.token_embeds, cand.best_spatial_idx.long(),
                ))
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
            )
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
    ) -> None:
        rel_scores: Dict[int, float] = {}
        shot_ids: List[int] = []
        dormant_ids: List[int] = []

        for eid, rec in list(self.entities.items()):
            if rec.status == "evicted":
                continue
            omega_lex = compute_entity_lexical_persistence(
                rec.token_embeds, cur_embeds_valid, self.cfg.w_lo, self.cfg.w_hi
            )
            omega_coref, shot_allowed = detect_coreference_and_presence(
                rec.name,
                rec.head,
                cleaned_prompt,
                prev_was_active=(rec.status == "active"),
                enable_coref=self.cfg.enable_coref,
                enable_shot_filter=self.cfg.enable_shot_presence_filter,
                w_coref=self.cfg.w_coref,
            )
            omega_bar = max(omega_lex, omega_coref)
            r_e = omega_bar > self.cfg.tau_ref
            s_e = r_e and shot_allowed

            if s_e:
                rel_scores[eid] = omega_bar
                shot_ids.append(eid)
            else:
                dormant_ids.append(eid)

        last_seg_map = {eid: self.entities[eid].last_active_segment for eid in shot_ids}
        alloc, overflow_demoted = allocate_bounded_quotas(
            shot_ids,
            rel_scores,
            last_seg_map,
            b_ent=self.cfg.b_ent,
            m_min=self.cfg.m_min,
            m_max=self.cfg.m_max,
        )

        # Cap active slots at remaining in-distribution Wan2.1 temporal gap [3..11] (9 slots max)
        max_slots = max(1, (self.cfg.rope_max_frames - self.cfg.local_attn_size) )
        if self.cfg.rope_slot_mode == "per_entity" and len(alloc) > max_slots:
            keep_ids = sorted(alloc.keys(), key=lambda i: rel_scores[i], reverse=True)[:max_slots]
            for extra in list(alloc.keys()):
                if extra not in keep_ids:
                    alloc.pop(extra)
                    overflow_demoted.append(extra)

        self.active_ids = list(alloc.keys())
        for eid in self.active_ids:
            rec = self.entities[eid]
            rec.status = "active"
            rec.quota = min(alloc[eid], rec.stored_tokens)
            rec.last_active_segment = segment_idx

        all_dorm = dormant_ids + overflow_demoted
        for eid in all_dorm:
            rec = self.entities[eid]
            rec.status = "dormant"
            rec.quota = 0

        # Deterministic LRU eviction on bounded dormant buffer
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
                rec.k_blocks.clear()
                rec.v_blocks.clear()
                self.telemetry["events"].append({
                    "segment": segment_idx,
                    "event": "lru_evicted",
                    "entity_id": eid,
                    "name": rec.name,
                })

        self.dormant_ids = kept_dorm
        self.telemetry["max_dormant_tokens"] = max(int(self.telemetry["max_dormant_tokens"]), dorm_tok_total)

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

    def get_active_entity_kv(
        self,
        block_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Gather active entity `(k_unroped, v, temporal_slots, spatial_idx)` for block `block_idx`."""
        if not self.active_ids:
            return None

        k_parts, v_parts, t_parts, s_parts = [], [], [], []
        for slot_offset, eid in enumerate(self.active_ids):
            rec = self.entities[eid]
            q_n = min(rec.quota, rec.stored_tokens)
            if q_n <= 0 or block_idx not in rec.k_blocks:
                continue
            k_part = rec.k_blocks[block_idx][:, :q_n].to(device=device, dtype=dtype)
            v_part = rec.v_blocks[block_idx][:, :q_n].to(device=device, dtype=dtype)
            s_part = rec.spatial_idx[:q_n].to(device=device, dtype=torch.long)

            slot = self.cfg.sink_frames if self.cfg.rope_slot_mode == "shared" else (self.cfg.sink_frames + slot_offset)
            t_part = torch.full((q_n,), slot, device=device, dtype=torch.long)

            k_parts.append(k_part)
            v_parts.append(v_part)
            t_parts.append(t_part)
            s_parts.append(s_part)

        if not k_parts:
            return None
        return (
            torch.cat(k_parts, dim=1),
            torch.cat(v_parts, dim=1),
            torch.cat(t_parts, dim=0),
            torch.cat(s_parts, dim=0),
        )

    def record_active_attention_size(self, num_tokens: int) -> None:
        if num_tokens > int(self.telemetry["max_active_kv_tokens"]):
            self.telemetry["max_active_kv_tokens"] = int(num_tokens)
