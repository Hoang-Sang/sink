# Adopted from https://github.com/guandeh17/Self-Forcing & https://github.com/NVlabs/LongLive
# Unified Wan2.1-T2V-1.3B Causal DiT backbone for Self-Forcing and LongLive
# with native training-free Entity Sink & Looped ConvNeXt-GRN Spatial Readiness KV management.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from diffusers.configuration_utils import ConfigMixin, register_to_config
    from diffusers.models.modeling_utils import ModelMixin
except ImportError:
    class ModelMixin(nn.Module):
        pass

    class ConfigMixin:
        pass

    def register_to_config(fn):
        return fn

from entity_sink.rope_ragged import (
    apply_ragged_3d_rope,
    build_region_gated_attn_mask,
    make_contiguous_frame_rope_indices,
    make_trimmed_local_rope_indices,
)
from wan.modules.attention import attention, compute_head_logit_std, split_lse_attention
from wan.modules.model import (
    MLPProj,
    WAN_CROSSATTENTION_CLASSES,
    WanLayerNorm,
    WanRMSNorm,
    rope_apply,
    rope_params,
    sinusoidal_embedding_1d,
)

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention as _raw_flex_attention

    flex_attention = torch.compile(_raw_flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")
except Exception:
    BlockMask = object
    create_block_mask = None
    flex_attention = None


def causal_rope_apply(x, grid_sizes, freqs, start_frame=0, relative_frame_indices=None):
    """Apply 3D causal Rotary Position Embedding (RoPE) to `[B, L, H, D]`."""
    n, c = x.size(2), x.size(3) // 2
    freqs_split = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []

    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2))
        if relative_frame_indices is not None:
            frame_indices = relative_frame_indices.long()
            freqs_temporal = freqs_split[0][frame_indices].view(f, 1, 1, -1).expand(f, h, w, -1)
        else:
            freqs_temporal = freqs_split[0][start_frame : start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1)

        freqs_i = torch.cat(
            [
                freqs_temporal,
                freqs_split[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                freqs_split[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(seq_len, 1, -1)

        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output).type_as(x)


def _probe_cross_attn_tokens(cross_attn, block_idx: int, x, context, crossattn_cache, entity_bank) -> None:
    """Lightweight side-probe tapping cross-attention maps on `probe_layers` for EntityBank / Looped Readiness."""
    in_probe = block_idx in entity_bank.cfg.probe_layers
    in_reanchor = block_idx in entity_bank.get_reanchor_probe_layers()
    need_probe = entity_bank.probe_active and in_probe
    need_noise_tap = entity_bank.should_tap_noise_cross_attn() and in_probe
    need_reanchor_tap = entity_bank.should_tap_reanchor_cross_attn() and in_reanchor
    if not (need_probe or need_noise_tap or need_reanchor_tap) or entity_bank.current_valid_len <= 0:
        return

    b, l_q, n, d = x.size(0), x.size(1), cross_attn.num_heads, cross_attn.head_dim
    q = cross_attn.norm_q(cross_attn.q(x)).view(b, l_q, n, d)
    if crossattn_cache is not None and crossattn_cache.get("is_init", False):
        k = crossattn_cache["k"]
    else:
        k = cross_attn.norm_k(cross_attn.k(context)).view(b, -1, n, d)

    l_valid = min(entity_bank.current_valid_len, k.size(1))
    k_val = k[:, :l_valid]
    scores = torch.matmul(
        q.transpose(1, 2).float(),
        k_val.transpose(1, 2).float().transpose(-2, -1),
    ) / math.sqrt(d)
    probs = F.softmax(scores, dim=-1).mean(dim=1)  # [B, L_q, L_valid]

    fs = entity_bank.cfg.frame_seqlen
    n_f = l_q // fs
    if n_f * fs == l_q:
        p_f = probs.view(b, n_f, fs, l_valid)
        p_f = p_f - p_f.mean(dim=2, keepdim=True)
        centered = p_f.view(b, l_q, l_valid)
    else:
        centered = probs - probs.mean(dim=1, keepdim=True)

    if need_probe:
        entity_bank.record_cross_attn(block_idx, centered)
    if need_noise_tap:
        entity_bank.record_noise_level_cross_attn(block_idx, centered)
    if need_reanchor_tap:
        entity_bank.record_reanchor_cross_attn(block_idx, centered)


class CausalWanSelfAttention(nn.Module):
    """Unified causal self-attention supporting both stock rolling KV cache and native Entity Sink."""

    def __init__(
        self,
        dim,
        num_heads,
        local_attn_size=-1,
        sink_size=0,
        qk_norm=True,
        eps=1e-6,
    ):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.eps = eps
        self.max_attention_size = 32760 if local_attn_size == -1 else local_attn_size * 1560

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def _compute_cache_update(
        self,
        kv_cache: dict,
        key_to_store: torch.Tensor,
        v: torch.Tensor,
        current_start: int,
        sink_tokens: int,
        sink_recache_after_switch: bool,
    ):
        """Compute deferred rolling/direct cache update without mutating `kv_cache` mid-forward."""
        num_new_tokens = key_to_store.shape[1]
        current_end = current_start + num_new_tokens
        kv_cache_size = kv_cache["k"].shape[1]
        is_recompute = current_end <= kv_cache["global_end_index"].item() and current_start > 0

        if (
            self.local_attn_size != -1
            and current_end > kv_cache["global_end_index"].item()
            and num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size
        ):
            num_evicted = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled = kv_cache["local_end_index"].item() - num_evicted - sink_tokens
            local_end_index = (
                kv_cache["local_end_index"].item()
                + current_end
                - kv_cache["global_end_index"].item()
                - num_evicted
            )
            local_start_index = local_end_index - num_new_tokens

            temp_k = kv_cache["k"].clone()
            temp_v = kv_cache["v"].clone()
            if num_rolled > 0:
                temp_k[:, sink_tokens : sink_tokens + num_rolled] = (
                    temp_k[:, sink_tokens + num_evicted : sink_tokens + num_evicted + num_rolled].clone()
                )
                temp_v[:, sink_tokens : sink_tokens + num_rolled] = (
                    temp_v[:, sink_tokens + num_evicted : sink_tokens + num_evicted + num_rolled].clone()
                )

            write_start_index = max(local_start_index, sink_tokens) if is_recompute else local_start_index
            off = max(0, write_start_index - local_start_index)
            wlen = max(0, local_end_index - write_start_index)
            if wlen > 0:
                temp_k[:, write_start_index:local_end_index] = key_to_store[:, off : off + wlen]
                temp_v[:, write_start_index:local_end_index] = v[:, off : off + wlen]

            update_info = {
                "action": "roll_and_insert",
                "sink_tokens": sink_tokens,
                "num_rolled_tokens": num_rolled,
                "num_evicted_tokens": num_evicted,
                "local_start_index": local_start_index,
                "local_end_index": local_end_index,
                "write_start_index": write_start_index,
                "write_end_index": local_end_index,
                "new_k": key_to_store[:, off : off + wlen],
                "new_v": v[:, off : off + wlen],
                "current_end": current_end,
                "is_recompute": is_recompute,
            }
        else:
            local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
            local_start_index = local_end_index - num_new_tokens

            temp_k = kv_cache["k"].clone()
            temp_v = kv_cache["v"].clone()
            write_start_index = max(local_start_index, sink_tokens) if is_recompute else local_start_index
            if sink_recache_after_switch:
                write_start_index = local_start_index
            off = max(0, write_start_index - local_start_index)
            wlen = max(0, local_end_index - write_start_index)
            if wlen > 0:
                temp_k[:, write_start_index:local_end_index] = key_to_store[:, off : off + wlen]
                temp_v[:, write_start_index:local_end_index] = v[:, off : off + wlen]

            update_info = {
                "action": "direct_insert",
                "sink_tokens": sink_tokens,
                "local_start_index": local_start_index,
                "local_end_index": local_end_index,
                "write_start_index": write_start_index,
                "write_end_index": local_end_index,
                "new_k": key_to_store[:, off : off + wlen],
                "new_v": v[:, off : off + wlen],
                "current_end": current_end,
                "is_recompute": is_recompute,
            }

        return temp_k, temp_v, current_end, local_end_index, update_info

    def _forward_entity_sink(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
        kv_cache: dict,
        current_start: int,
        sink_recache_after_switch: bool,
        entity_bank,
        block_idx: int,
    ):
        """Native pre-RoPE iso-budget Entity Sink + Looped Readiness attention path."""
        frame_seqlen = int(math.prod(grid_sizes[0][1:]).item())
        current_start_frame = current_start // frame_seqlen
        gen_frame = q.shape[1] // frame_seqlen
        num_new_tokens = q.shape[1]
        sink_tokens = self.sink_size * frame_seqlen

        # Capture un-roped clean K/V strictly on the clean context pass (t = 0)
        if entity_bank.capture_clean_pass:
            entity_bank.capture_clean_block_kv(block_idx, k, v)

        # Store UN-ROPED K in rolling cache
        allow_sink_recache = sink_recache_after_switch and (not entity_bank.cfg.disable_recache_after_switch)
        temp_k, temp_v, current_end, local_end_index, cache_update_info = self._compute_cache_update(
            kv_cache=kv_cache,
            key_to_store=k,
            v=v,
            current_start=current_start,
            sink_tokens=sink_tokens,
            sink_recache_after_switch=allow_sink_recache,
        )

        # Resolve RoPE mode:
        # - "native_absolute" (LongLive / sink_size >= 3 auto): Q and K_local stay at native absolute frame space.
        # - "relativistic" (Self-Forcing / Infinite-Forcing / sink_size <= 1 auto): wrapped inside [0..rope_max_frames-1].
        rope_mode = entity_bank.cfg.rope_mode
        use_native_abs = (rope_mode == "native_absolute") or (rope_mode == "auto" and self.sink_size >= 3)
        max_freq_frames = int(freqs.shape[0])

        mute_sink_now = (
            entity_bank.cfg.mute_sink_before_step > 0
            and current_start_frame >= self.sink_size
            and (not entity_bank.capture_clean_pass)
            and (not entity_bank.in_recache_pass)
            and entity_bank.current_step_idx < entity_bank.cfg.mute_sink_before_step
        )
        actual_sink = (
            0
            if mute_sink_now
            else (min(sink_tokens, local_end_index) if (sink_tokens > 0 and local_end_index > 0) else 0)
        )
        n_sink_f = actual_sink // frame_seqlen
        planned_sink_used = n_sink_f * frame_seqlen

        ent_pack = (
            entity_bank.get_active_entity_kv_with_layout(block_idx, device=k.device, dtype=v.dtype)
            if (not entity_bank.in_recache_pass and current_start_frame >= self.sink_size)
            else None
        )
        has_active_ent = (
            ent_pack is not None
            and ent_pack[0].shape[1] > 0
            and self.max_attention_size > planned_sink_used
        )

        if use_native_abs:
            rope_start_f = min(max(0, max_freq_frames - gen_frame), current_start_frame)
            local_base_frame = 0 if current_start_frame < self.sink_size else self.sink_size
        elif entity_bank.in_recache_pass:
            local_base_frame = self.sink_size
            rope_start_f = max(0, (local_end_index // frame_seqlen) - gen_frame)
        elif current_start_frame < self.sink_size:
            local_base_frame = 0
            rope_start_f = min(entity_bank.cfg.rope_max_frames - gen_frame, current_start_frame)
        else:
            local_base_frame = (self.sink_size + 3) if has_active_ent else self.sink_size
            l_roll_frames = max(gen_frame, (local_end_index - sink_tokens) // frame_seqlen)
            rope_start_f = min(entity_bank.cfg.rope_max_frames - gen_frame, local_base_frame + l_roll_frames - gen_frame)

        roped_query = causal_rope_apply(q, grid_sizes, freqs, start_frame=rope_start_f).type_as(v)

        # Assemble strictly iso-budget [K_sink; K_entity^act; K_local] <= max_attention_size
        base_k_parts: List[torch.Tensor] = []
        base_v_parts: List[torch.Tensor] = []
        base_u_parts: List[torch.Tensor] = []
        k_ent_roped: Optional[torch.Tensor] = None
        v_ent_roped: Optional[torch.Tensor] = None
        used_tokens = 0
        n_sink_used = 0
        n_ent_used = 0
        n_local_used = 0
        ent_slices_used: List[Tuple[int, int, Optional[Tuple[int, int, int, int]]]] = []

        use_cont_switch = bool(entity_bank.cfg.use_continuous_switch_attenuation)
        conflict_1f = (
            entity_bank.get_looped_conflict_field(device=k.device) if use_cont_switch else None
        )
        evict_mask_1f = (
            None if use_cont_switch else entity_bank.get_looped_local_evict_mask(device=k.device)
        )
        # Noise ratio t/T for 4-step schedule [1000, 750, 500, 250] -> (1.0, 0.75, 0.5, 0.25)
        noise_frac = max(0.0, 1.0 - 0.25 * float(entity_bank.current_step_idx))

        if n_sink_f > 0:
            k_sink_raw = temp_k[:, :planned_sink_used]
            v_sink = temp_v[:, :planned_sink_used]
            t_sink, s_sink = make_contiguous_frame_rope_indices(n_sink_f, 0, frame_seqlen, k.device)
            k_sink_raw = k_sink_raw[:, : t_sink.numel()]
            v_sink = v_sink[:, : t_sink.numel()]
            if (
                evict_mask_1f is not None
                and entity_bank.cfg.readiness_mask_sink_t1000
                and entity_bank.current_step_idx == 0
                and current_start_frame >= self.sink_size
            ):
                # Legacy binary K_sink mask at t=1000 when continuous attenuation is disabled
                sink_keep = ~evict_mask_1f[s_sink]
                if bool(sink_keep.any().item()):
                    k_sink_raw = k_sink_raw[:, sink_keep]
                    v_sink = v_sink[:, sink_keep]
                    t_sink = t_sink[sink_keep]
                    s_sink = s_sink[sink_keep]
            k_sink = apply_ragged_3d_rope(
                k_sink_raw, t_sink, s_sink, freqs, grid_w=entity_bank.cfg.grid_w
            ).type_as(v)
            base_k_parts.append(k_sink)
            base_v_parts.append(v_sink)
            if conflict_1f is not None:
                if (
                    entity_bank.cfg.readiness_mask_sink_t1000
                    and entity_bank.current_step_idx == 0
                    and current_start_frame >= self.sink_size
                ):
                    u_sink = noise_frac * conflict_1f[s_sink]
                else:
                    u_sink = torch.zeros(k_sink.shape[1], device=k.device, dtype=torch.float32)
                base_u_parts.append(u_sink)
            n_sink_used = int(k_sink.shape[1])
            used_tokens += n_sink_used

        if has_active_ent:
            k_ent_raw, v_ent, t_ent, s_ent, raw_slices = ent_pack
            max_ent = max(0, self.max_attention_size - used_tokens)
            if k_ent_raw.shape[1] > max_ent:
                k_ent_raw = k_ent_raw[:, :max_ent]
                v_ent = v_ent[:, :max_ent]
                t_ent = t_ent[:max_ent]
                s_ent = s_ent[:max_ent]
            if k_ent_raw.shape[1] > 0:
                if use_native_abs:
                    planned_local_budget = max(0, self.max_attention_size - used_tokens - k_ent_raw.shape[1])
                    planned_take_local = min(planned_local_budget, max(0, local_end_index - sink_tokens))
                    loc_frames_cov = (
                        (planned_take_local + frame_seqlen - 1) // frame_seqlen if planned_take_local > 0 else 0
                    )
                    first_local_f = max(self.sink_size, (rope_start_f + gen_frame) - loc_frames_cov)
                    ent_base_f = max(self.sink_size, first_local_f - 3)
                    slot_off = (t_ent - entity_bank.cfg.sink_frames).clamp(min=0)
                    t_ent = (ent_base_f + slot_off).clamp(max=max_freq_frames - 1)
                elif self.sink_size != entity_bank.cfg.sink_frames:
                    t_ent = (self.sink_size + (t_ent - entity_bank.cfg.sink_frames)).clamp(min=0)

                k_ent_roped = apply_ragged_3d_rope(
                    k_ent_raw, t_ent, s_ent, freqs, grid_w=entity_bank.cfg.grid_w
                ).type_as(v)
                v_ent_roped = v_ent
                n_ent_used = int(k_ent_roped.shape[1])
                used_tokens += n_ent_used
                for s0, s1, box in raw_slices:
                    cs0, cs1 = min(s0, n_ent_used), min(s1, n_ent_used)
                    if cs1 > cs0:
                        ent_slices_used.append((cs0, cs1, box))

        local_budget = max(0, self.max_attention_size - used_tokens)
        avail_local = max(0, local_end_index - sink_tokens)
        take_local = min(local_budget, avail_local)
        if take_local > 0:
            loc_start = local_end_index - take_local
            k_loc_raw = temp_k[:, loc_start:local_end_index]
            v_loc = temp_v[:, loc_start:local_end_index]
            t_loc, s_loc = make_trimmed_local_rope_indices(
                take_local,
                end_frame_exclusive=rope_start_f + gen_frame,
                frame_seqlen=frame_seqlen,
                device=k.device,
                min_temporal_frame=local_base_frame,
            )

            # Determine pre-switch token prefix length cleanly for both native_absolute & relativistic RoPE
            if entity_bank.last_switch_frame > 0:
                post_sw_toks = max(0, current_start_frame - entity_bank.last_switch_frame) * frame_seqlen
                pre_sw_len = max(0, take_local - (num_new_tokens + post_sw_toks))
            else:
                pre_sw_len = max(0, take_local - num_new_tokens)

            # Legacy binary eviction path (only when continuous attenuation is disabled)
            if evict_mask_1f is not None and take_local > num_new_tokens:
                preserve_toks = max(0, int(entity_bank.cfg.readiness_preserve_recent_frames)) * frame_seqlen
                evict_prefix_len = max(0, pre_sw_len - preserve_toks)
                if evict_prefix_len > 0:
                    hist_keep = ~evict_mask_1f[s_loc[:evict_prefix_len]]
                    tail_keep = torch.ones(take_local - evict_prefix_len, dtype=torch.bool, device=k.device)
                    full_keep = torch.cat([hist_keep, tail_keep], dim=0)
                    if bool(full_keep.any().item()):
                        k_loc_raw = k_loc_raw[:, full_keep]
                        v_loc = v_loc[:, full_keep]
                        t_loc = t_loc[full_keep]
                        s_loc = s_loc[full_keep]

            k_loc = apply_ragged_3d_rope(
                k_loc_raw, t_loc, s_loc, freqs, grid_w=entity_bank.cfg.grid_w
            ).type_as(v)
            base_k_parts.append(k_loc)
            base_v_parts.append(v_loc)
            if conflict_1f is not None:
                u_loc = torch.zeros(k_loc.shape[1], device=k.device, dtype=torch.float32)
                if pre_sw_len > 0 and k_loc.shape[1] >= pre_sw_len:
                    # Age in frames before bridge frame tk-1: dt=0 on immediate bridge frame -> 1 - exp(0) = 0!
                    idx_pre = torch.arange(pre_sw_len, device=k.device, dtype=torch.long)
                    dt_frames = ((pre_sw_len - 1 - idx_pre) // frame_seqlen).float()
                    if entity_bank.cfg.scale_switch_attenuation_by_rho:
                        # Parameter-free orthogonal prompt energy sin^2(theta) = 1 - cos^2(theta),
                        # quadratic noise ramp (t/T)^2, and smoother bridge decay 1 - exp(-dt / 2).
                        cos_p = 1.0 - max(0.0, min(1.0, float(entity_bank._switch_rho)))
                        rho_energy = max(0.0, 1.0 - cos_p * cos_p)
                        step_weight = rho_energy * (noise_frac * noise_frac)
                        age_weight = 1.0 - torch.exp(-0.5 * dt_frames)
                    else:
                        step_weight = noise_frac
                        age_weight = 1.0 - torch.exp(-dt_frames)
                    u_loc[:pre_sw_len] = step_weight * age_weight * conflict_1f[s_loc[:pre_sw_len]]
                base_u_parts.append(u_loc)
            n_local_used = int(k_loc.shape[1])

        k_base = torch.cat(base_k_parts, dim=1) if base_k_parts else k_ent_roped
        v_base = torch.cat(base_v_parts, dim=1) if base_v_parts else v_ent_roped
        total_active_kv = int(k_base.shape[1]) + (n_ent_used if base_k_parts else 0)
        entity_bank.record_active_attention_size(total_active_kv, num_entity_tokens=n_ent_used)

        use_soft_lse = (
            entity_bank.cfg.use_soft_contour_lse_gating
            and n_ent_used > 0
            and k_ent_roped is not None
            and v_ent_roped is not None
            and bool(base_k_parts)
            and conflict_1f is None
        )
        use_legacy_region_mask = (
            (not entity_bank.cfg.use_soft_contour_lse_gating)
            and entity_bank.cfg.enable_region_gated_mask
            and n_ent_used > 0
            and any(box is not None for _, _, box in ent_slices_used)
        )

        if conflict_1f is not None and base_u_parts:
            # Continuous self-calibrated 1D key-side attenuation on switch high-noise steps (t=1000, 750):
            # b(h, j, t) = -(t/T) * (1 - exp(-dt_j)) * delta(p_j) * sigma_logit(h) * sqrt(2 ln F_seq)
            if n_ent_used > 0 and k_ent_roped is not None and v_ent_roped is not None:
                k_cat = torch.cat([k_base[:, :n_sink_used], k_ent_roped, k_base[:, n_sink_used:]], dim=1)
                v_cat = torch.cat([v_base[:, :n_sink_used], v_ent_roped, v_base[:, n_sink_used:]], dim=1)
                u_sink_p = base_u_parts[0] if n_sink_used > 0 else torch.empty(0, device=k.device)
                u_loc_p = base_u_parts[-1] if n_local_used > 0 else torch.empty(0, device=k.device)
                u_ent_p = torch.zeros(n_ent_used, device=k.device, dtype=torch.float32)
                u_cat = torch.cat([u_sink_p, u_ent_p, u_loc_p], dim=0)
            else:
                k_cat = k_base
                v_cat = v_base
                u_cat = torch.cat(base_u_parts, dim=0)

            if float(u_cat.max().item()) > 1e-6:
                sigma_logit = compute_head_logit_std(roped_query, k_cat)  # [B, H, 1, 1]
                ev_scale = math.sqrt(2.0 * math.log(float(max(2, frame_seqlen))))
                bias_1d = (-(sigma_logit * ev_scale) * u_cat.view(1, 1, 1, -1)).to(v_cat.dtype)
                entity_bank.telemetry["continuous_switch_attn_calls"] = (
                    int(entity_bank.telemetry.get("continuous_switch_attn_calls", 0)) + 1
                )
                out = F.scaled_dot_product_attention(
                    roped_query.transpose(1, 2),
                    k_cat.transpose(1, 2),
                    v_cat.transpose(1, 2),
                    attn_mask=bias_1d,
                ).transpose(1, 2)
            else:
                out = attention(roped_query, k_cat, v_cat)
        elif use_soft_lse:
            # Split FlashAttention-2 on unmasked K_base (~97% KV) + Online LSE-Merge on contour-gated K_entity (~3% KV)
            entity_bank.telemetry["lse_split_attn_calls"] = (
                int(entity_bank.telemetry.get("lse_split_attn_calls", 0)) + 1
            )
            entity_bank.telemetry["region_mask_active_calls"] = (
                int(entity_bank.telemetry.get("region_mask_active_calls", 0)) + 1
            )
            ent_log_bias = entity_bank.get_cached_ent_log_bias(
                gen_frame=gen_frame,
                n_ent=n_ent_used,
                ent_slices=ent_slices_used,
                device=k.device,
            )
            out = split_lse_attention(
                roped_query,
                k_base,
                v_base,
                k_ent_roped,
                v_ent_roped,
                ent_log_bias=ent_log_bias,
                tile_q=frame_seqlen,
            )
        elif use_legacy_region_mask:
            k_cat = torch.cat([k_base[:, :n_sink_used], k_ent_roped, k_base[:, n_sink_used:]], dim=1)
            v_cat = torch.cat([v_base[:, :n_sink_used], v_ent_roped, v_base[:, n_sink_used:]], dim=1)
            entity_bank.telemetry["region_mask_active_calls"] = (
                int(entity_bank.telemetry.get("region_mask_active_calls", 0)) + 1
            )
            attn_mask = build_region_gated_attn_mask(
                gen_frame=gen_frame,
                n_sink=n_sink_used,
                n_ent=n_ent_used,
                n_local=n_local_used,
                ent_slices=ent_slices_used,
                grid_h=entity_bank.cfg.grid_h,
                grid_w=entity_bank.cfg.grid_w,
                dilate=entity_bank.cfg.region_mask_dilate,
                mask_background_from_entities=entity_bank.cfg.mask_background_from_entities,
                device=k_cat.device,
            )
            out = F.scaled_dot_product_attention(
                roped_query.transpose(1, 2),
                k_cat.transpose(1, 2),
                v_cat.transpose(1, 2),
                attn_mask=attn_mask,
            ).transpose(1, 2)
        else:
            if n_ent_used > 0 and k_ent_roped is not None and v_ent_roped is not None and bool(base_k_parts):
                k_cat = torch.cat([k_base[:, :n_sink_used], k_ent_roped, k_base[:, n_sink_used:]], dim=1)
                v_cat = torch.cat([v_base[:, :n_sink_used], v_ent_roped, v_base[:, n_sink_used:]], dim=1)
            else:
                k_cat = k_base
                v_cat = v_base
            out = attention(roped_query, k_cat, v_cat)

        out = self.o(out.flatten(2))
        return out, (current_end, local_end_index, cache_update_info)

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        sink_recache_after_switch=False,
        entity_bank=None,
        block_idx: int = 0,
    ):
        b, s, n, d = x.shape[0], x.shape[1], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)

        if kv_cache is None:
            if flex_attention is None:
                raise RuntimeError("Non-cached block-mask forward requires PyTorch flex_attention.")
            roped_query = rope_apply(q, grid_sizes, freqs).type_as(v)
            roped_key = rope_apply(k, grid_sizes, freqs).type_as(v)
            padded_length = math.ceil(q.shape[1] / 128) * 128 - q.shape[1]
            pad_q = torch.cat(
                [roped_query, torch.zeros([b, padded_length, n, d], device=q.device, dtype=v.dtype)], dim=1
            )
            pad_k = torch.cat(
                [roped_key, torch.zeros([b, padded_length, n, d], device=k.device, dtype=v.dtype)], dim=1
            )
            pad_v = torch.cat(
                [v, torch.zeros([b, padded_length, n, d], device=v.device, dtype=v.dtype)], dim=1
            )
            out = flex_attention(
                query=pad_q.transpose(2, 1),
                key=pad_k.transpose(2, 1),
                value=pad_v.transpose(2, 1),
                block_mask=block_mask,
            )
            if padded_length > 0:
                out = out[:, :, :-padded_length]
            out = out.transpose(2, 1).flatten(2)
            return self.o(out)

        if entity_bank is not None:
            return self._forward_entity_sink(
                q=q,
                k=k,
                v=v,
                grid_sizes=grid_sizes,
                freqs=freqs,
                kv_cache=kv_cache,
                current_start=current_start,
                sink_recache_after_switch=sink_recache_after_switch,
                entity_bank=entity_bank,
                block_idx=block_idx,
            )

        # Stock Self-Forcing (sink_size=0) / Stock LongLive (sink_size=3) rolling KV cache
        frame_seqlen = int(math.prod(grid_sizes[0][1:]).item())
        current_start_frame = current_start // frame_seqlen
        roped_query = causal_rope_apply(q, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
        roped_key = causal_rope_apply(k, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
        sink_tokens = self.sink_size * frame_seqlen

        temp_k, temp_v, current_end, local_end_index, cache_update_info = self._compute_cache_update(
            kv_cache=kv_cache,
            key_to_store=roped_key,
            v=v,
            current_start=current_start,
            sink_tokens=sink_tokens,
            sink_recache_after_switch=sink_recache_after_switch,
        )

        if sink_tokens > 0 and local_end_index > sink_tokens:
            local_budget = self.max_attention_size - sink_tokens
            k_sink = temp_k[:, :sink_tokens]
            v_sink = temp_v[:, :sink_tokens]
            if local_budget > 0:
                local_start_for_window = max(sink_tokens, local_end_index - local_budget)
                k_cat = torch.cat([k_sink, temp_k[:, local_start_for_window:local_end_index]], dim=1)
                v_cat = torch.cat([v_sink, temp_v[:, local_start_for_window:local_end_index]], dim=1)
            else:
                k_cat, v_cat = k_sink, v_sink
            out = attention(roped_query, k_cat, v_cat)
        else:
            window_start = max(0, local_end_index - self.max_attention_size)
            out = attention(
                roped_query,
                temp_k[:, window_start:local_end_index],
                temp_v[:, window_start:local_end_index],
            )

        out = self.o(out.flatten(2))
        return out, (current_end, local_end_index, cache_update_info)


class CausalWanAttentionBlock(nn.Module):
    """Wan2.1 causal transformer block (name preserved for LongLive PEFT LoRA targeting)."""

    def __init__(
        self,
        cross_attn_type,
        dim,
        ffn_dim,
        num_heads,
        local_attn_size=-1,
        sink_size=0,
        qk_norm=True,
        cross_attn_norm=False,
        eps=1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(dim, num_heads, local_attn_size, sink_size, qk_norm, eps)
        self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim, num_heads, (-1, -1), qk_norm, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        block_mask,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=None,
        sink_recache_after_switch=False,
        entity_bank=None,
        block_idx: int = 0,
    ):
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)

        self_attn_result = self.self_attn(
            (self.norm1(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]).flatten(1, 2),
            seq_lens,
            grid_sizes,
            freqs,
            block_mask,
            kv_cache,
            current_start,
            cache_start,
            sink_recache_after_switch,
            entity_bank=entity_bank,
            block_idx=block_idx,
        )
        if kv_cache is not None:
            y, cache_update_info = self_attn_result
        else:
            y = self_attn_result
            cache_update_info = None

        x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[2]).flatten(1, 2)

        ca_in = self.norm3(x)
        if entity_bank is not None:
            _probe_cross_attn_tokens(self.cross_attn, block_idx, ca_in, context, crossattn_cache, entity_bank)
        x = x + self.cross_attn(ca_in, context, context_lens, crossattn_cache=crossattn_cache)

        y = self.ffn(
            (self.norm2(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[4]) + e[3]).flatten(1, 2)
        )
        x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[5]).flatten(1, 2)

        if cache_update_info is not None:
            return x, cache_update_info
        return x


class CausalHead(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        return self.head(self.norm(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0])


class CausalWanModel(ModelMixin, ConfigMixin):
    """Unified Wan2.1-T2V-1.3B Causal DiT compatible with both Self-Forcing and LongLive checkpoints."""

    ignore_for_config = ["patch_size", "cross_attn_norm", "qk_norm", "text_dim"]
    _no_split_modules = ["CausalWanAttentionBlock"]
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        model_type="t2v",
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        local_attn_size=-1,
        sink_size=0,
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
    ):
        super().__init__()
        assert model_type in ["t2v", "i2v"]
        self.model_type = model_type
        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        cross_attn_type = "t2v_cross_attn" if model_type == "t2v" else "i2v_cross_attn"
        self.blocks = nn.ModuleList(
            [
                CausalWanAttentionBlock(
                    cross_attn_type, dim, ffn_dim, num_heads, local_attn_size, sink_size, qk_norm, cross_attn_norm, eps
                )
                for _ in range(num_layers)
            ]
        )
        self.head = CausalHead(dim, out_dim, patch_size, eps)

        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
            ],
            dim=1,
        )

        if model_type == "i2v":
            self.img_emb = MLPProj(1280, dim)

        self.init_weights()
        self.gradient_checkpointing = False
        self.block_mask = None
        self.num_frame_per_block = 1
        self.independent_first_frame = False
        self.entity_bank = None

    def set_entity_bank(self, entity_bank) -> None:
        """Attach or clear a training-free EntityBank directly on the model."""
        self.entity_bank = entity_bank

    @staticmethod
    def _prepare_blockwise_causal_attn_mask(
        device: torch.device | str,
        num_frames: int = 21,
        frame_seqlen: int = 1560,
        num_frame_per_block: int = 1,
        local_attn_size: int = -1,
    ):
        if create_block_mask is None:
            return None
        total_length = num_frames * frame_seqlen
        padded_length = math.ceil(total_length / 128) * 128 - total_length
        ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        frame_indices = torch.arange(0, total_length, step=frame_seqlen * num_frame_per_block, device=device)
        for tmp in frame_indices:
            ends[tmp : tmp + frame_seqlen * num_frame_per_block] = tmp + frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | (
                q_idx == kv_idx
            )

        return create_block_mask(
            attention_mask,
            B=None,
            H=None,
            Q_LEN=total_length + padded_length,
            KV_LEN=total_length + padded_length,
            _compile=False,
            device=device,
        )

    def _apply_cache_updates(self, kv_cache, cache_update_infos) -> None:
        for block_index, (current_end, local_end_index, update_info) in cache_update_infos:
            if update_info is not None:
                cache = kv_cache[block_index]
                action = update_info["action"]
                write_start = update_info.get("write_start_index", update_info["local_start_index"])
                write_end = update_info.get("write_end_index", update_info["local_end_index"])
                new_k = update_info["new_k"]
                new_v = update_info["new_v"]

                if action == "roll_and_insert":
                    sink_tokens = update_info["sink_tokens"]
                    num_rolled = update_info["num_rolled_tokens"]
                    num_evicted = update_info["num_evicted_tokens"]
                    if num_rolled > 0:
                        cache["k"][:, sink_tokens : sink_tokens + num_rolled] = (
                            cache["k"][:, sink_tokens + num_evicted : sink_tokens + num_evicted + num_rolled].clone()
                        )
                        cache["v"][:, sink_tokens : sink_tokens + num_rolled] = (
                            cache["v"][:, sink_tokens + num_evicted : sink_tokens + num_evicted + num_rolled].clone()
                        )

                if write_end > write_start and new_k.shape[1] == (write_end - write_start):
                    cache["k"][:, write_start:write_end] = new_k
                    cache["v"][:, write_start:write_end] = new_v

            is_recompute = False if update_info is None else update_info.get("is_recompute", False)
            if not is_recompute:
                kv_cache[block_index]["global_end_index"].fill_(current_end)
                kv_cache[block_index]["local_end_index"].fill_(local_end_index)

    def _forward_inference(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        kv_cache: Optional[List[dict]] = None,
        crossattn_cache: Optional[List[dict]] = None,
        current_start: int = 0,
        cache_start: int = 0,
        sink_recache_after_switch: bool = False,
        entity_bank=None,
    ):
        if self.model_type == "i2v":
            assert clip_fea is not None and y is not None
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat(x)

        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)

        context_lens = None
        context = self.text_embedding(
            torch.stack([torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context])
        )
        if clip_fea is not None:
            context = torch.concat([self.img_emb(clip_fea), context], dim=1)

        active_bank = entity_bank if entity_bank is not None else self.entity_bank
        cache_update_infos = []

        for block_index, block in enumerate(self.blocks):
            result = block(
                x,
                e=e0,
                seq_lens=seq_lens,
                grid_sizes=grid_sizes,
                freqs=self.freqs,
                context=context,
                context_lens=context_lens,
                block_mask=self.block_mask,
                kv_cache=kv_cache[block_index] if kv_cache is not None else None,
                crossattn_cache=crossattn_cache[block_index] if crossattn_cache is not None else None,
                current_start=current_start,
                cache_start=cache_start,
                sink_recache_after_switch=sink_recache_after_switch,
                entity_bank=active_bank,
                block_idx=block_index,
            )
            if kv_cache is not None and isinstance(result, tuple):
                x, block_cache_update_info = result
                cache_update_infos.append((block_index, block_cache_update_info))
            else:
                x = result

        if kv_cache is not None and cache_update_infos:
            self._apply_cache_updates(kv_cache, cache_update_infos)

        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def forward(self, *args, **kwargs):
        kv_cache = kwargs.get("kv_cache", None)
        if isinstance(kv_cache, bool) and kv_cache is True:
            kwargs["kv_cache"] = self._kv_cache_attr
            kwargs["crossattn_cache"] = self._crossattn_cache_attr
        return self._forward_inference(*args, **kwargs)

    def unpatchify(self, x, grid_sizes):
        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[: math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum("fhwpqrc->cfphqwr", u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.head.head.weight)
