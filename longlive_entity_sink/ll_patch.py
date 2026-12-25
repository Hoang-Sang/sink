"""Non-invasive runtime KV-cache patch & interactive runner for LongLive (Wan2.1-T2V-1.3B).

Attaches Elastic Compositional Entity Sink cleanly onto LongLive's `CausalWanModel`
with ZERO modifications to the `LongLive` repository:
- Stores pre-RoPE (un-rotated) keys in LongLive's rolling `kv_cache` (deferred via
  LongLive's `cache_update_info` convention so denoising steps never mutate cache).
- Carves `K_entity^act` (`<= B_ent = 1560`) out of `K_local` under the strict
  iso-budget invariant `|K_sink| + |K_entity^act| + |K_local| <= C_max = 18,720`.
- Applies vectorized `apply_ragged_3d_rope` inside Wan2.1's in-distribution
  temporal span `[0..20]` (`K_sink` at `[0..2]`, `K_entity^act` at `[3..11]`,
  trimmed `K_local` ending at `rope_start_f + gen_frame`).
"""

from __future__ import annotations

import math
import os
import sys
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from entity_sink.config import EntitySinkConfig
from entity_sink.entity_bank import EntityBank
from entity_sink.rope_ragged import (
    apply_ragged_3d_rope,
    build_region_gated_attn_mask,
    make_contiguous_frame_rope_indices,
    make_trimmed_local_rope_indices,
)


def flush_local_kv_cache(kv_cache_list, keep_tokens: int, bridge_tokens: int = 0) -> None:
    """Flush stale rolling `K_local` tokens beyond `keep_tokens` on a switch.

    When `bridge_tokens > 0` (soft-bridge mode), preserves the most recent `bridge_tokens`
    from the tail of `K_local` immediately after `keep_tokens` so the first block of the
    new segment continues smoothly from the last generated frame without a hard jump.
    Preserves `global_end_index` so `current_end - global_end_index` advances `local_end_index` cleanly.
    """
    keep = max(0, int(keep_tokens))
    bridge = max(0, int(bridge_tokens))
    for blk_cache in kv_cache_list:
        cur_loc = int(blk_cache["local_end_index"].item())
        cap = int(blk_cache["k"].shape[1])
        keep_eff = min(cur_loc, keep)
        avail_local = max(0, cur_loc - keep_eff)
        take_bridge = min(bridge, avail_local, max(0, cap - keep_eff))
        if take_bridge > 0:
            src_start = cur_loc - take_bridge
            if src_start != keep_eff:
                blk_cache["k"][:, keep_eff : keep_eff + take_bridge] = (
                    blk_cache["k"][:, src_start:cur_loc].clone()
                )
                blk_cache["v"][:, keep_eff : keep_eff + take_bridge] = (
                    blk_cache["v"][:, src_start:cur_loc].clone()
                )
        new_loc = keep_eff + take_bridge
        blk_cache["local_end_index"].fill_(new_loc)
        if new_loc < cap:
            blk_cache["k"][:, new_loc:].zero_()
            blk_cache["v"][:, new_loc:].zero_()


def _unwrap_wan_model(model):
    """Unwrap PEFT LoraModel / PeftModel wrappers to reach LongLive's CausalWanModel."""
    cur = model
    visited = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if hasattr(cur, "blocks"):
            return cur
        if hasattr(cur, "base_model") and cur.base_model is not cur:
            cur = cur.base_model
        elif hasattr(cur, "model") and cur.model is not cur:
            cur = cur.model
        else:
            break
    raise AttributeError("Could not locate `.blocks` on LongLive generator.model")


def _make_ll_cross_attn_hook(block_idx: int, bank: EntityBank, orig_forward):
    def hooked_cross_forward(self_ca, x, context, context_lens, crossattn_cache=None):
        need_probe = bank.probe_active
        need_noise_tap = bank.should_tap_noise_cross_attn()
        if (need_probe or need_noise_tap) and block_idx in bank.cfg.probe_layers and bank.current_valid_len > 0:
            b, l_q, n, d = x.size(0), x.size(1), self_ca.num_heads, self_ca.head_dim
            q = self_ca.norm_q(self_ca.q(x)).view(b, l_q, n, d)
            if crossattn_cache is not None and crossattn_cache.get("is_init", False):
                k = crossattn_cache["k"]
            else:
                k = self_ca.norm_k(self_ca.k(context)).view(b, -1, n, d)
            l_valid = min(bank.current_valid_len, k.size(1))
            k_val = k[:, :l_valid]
            scores = torch.matmul(
                q.transpose(1, 2).float(),
                k_val.transpose(1, 2).float().transpose(-2, -1),
            ) / math.sqrt(d)
            probs = F.softmax(scores, dim=-1).mean(dim=1)
            fs = bank.cfg.frame_seqlen
            n_f = l_q // fs
            if n_f * fs == l_q:
                p_f = probs.view(b, n_f, fs, l_valid)
                p_f = p_f - p_f.mean(dim=2, keepdim=True)
                centered = p_f.view(b, l_q, l_valid)
            else:
                centered = probs - probs.mean(dim=1, keepdim=True)
            if need_probe:
                bank.record_cross_attn(block_idx, centered)
            if need_noise_tap:
                bank.record_noise_level_cross_attn(block_idx, centered)

        return orig_forward(x, context, context_lens, crossattn_cache=crossattn_cache)

    return hooked_cross_forward


def _make_ll_self_attn_hook(block_idx: int, bank: EntityBank, attn_fn, causal_rope_fn):
    def hooked_self_forward(
        self_sa,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        sink_recache_after_switch=False,
    ):
        # Non-cached / training path delegates verbatim
        if kv_cache is None:
            return self_sa._orig_ll_entity_sink_forward(
                x, seq_lens, grid_sizes, freqs, block_mask,
                kv_cache=kv_cache, current_start=current_start, cache_start=cache_start,
                sink_recache_after_switch=sink_recache_after_switch,
            )

        b, s, n, d = x.shape[0], x.shape[1], self_sa.num_heads, self_sa.head_dim
        q = self_sa.norm_q(self_sa.q(x)).view(b, s, n, d)
        k = self_sa.norm_k(self_sa.k(x)).view(b, s, n, d)
        v = self_sa.v(x).view(b, s, n, d)

        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        current_start_frame = current_start // frame_seqlen
        gen_frame = q.shape[1] // frame_seqlen
        current_end = current_start + q.shape[1]
        sink_tokens = self_sa.sink_size * frame_seqlen
        kv_cache_size = kv_cache["k"].shape[1]
        num_new_tokens = q.shape[1]
        is_recompute = current_end <= kv_cache["global_end_index"].item() and current_start > 0

        # Capture un-roped clean K/V on the clean context pass (t = 0)
        if bank.capture_clean_pass:
            bank.capture_clean_block_kv(block_idx, k, v)

        # Store UN-ROPED K in LongLive's deferred rolling cache
        if self_sa.local_attn_size != -1 and (current_end > kv_cache["global_end_index"].item()) and (
            num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size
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
                temp_k[:, write_start_index:local_end_index] = k[:, off : off + wlen]
                temp_v[:, write_start_index:local_end_index] = v[:, off : off + wlen]

            cache_update_info = {
                "action": "roll_and_insert",
                "sink_tokens": sink_tokens,
                "num_rolled_tokens": num_rolled,
                "num_evicted_tokens": num_evicted,
                "local_start_index": local_start_index,
                "local_end_index": local_end_index,
                "write_start_index": write_start_index,
                "write_end_index": local_end_index,
                "new_k": k[:, off : off + wlen],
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
            if sink_recache_after_switch and not bank.cfg.disable_recache_after_switch:
                write_start_index = local_start_index
            off = max(0, write_start_index - local_start_index)
            wlen = max(0, local_end_index - write_start_index)
            if wlen > 0:
                temp_k[:, write_start_index:local_end_index] = k[:, off : off + wlen]
                temp_v[:, write_start_index:local_end_index] = v[:, off : off + wlen]

            cache_update_info = {
                "action": "direct_insert",
                "sink_tokens": sink_tokens,
                "local_start_index": local_start_index,
                "local_end_index": local_end_index,
                "write_start_index": write_start_index,
                "write_end_index": local_end_index,
                "new_k": k[:, off : off + wlen],
                "new_v": v[:, off : off + wlen],
                "current_end": current_end,
                "is_recompute": is_recompute,
            }

        # Plug-and-play RoPE selection:
        # - "auto" / "native_absolute" (LongLive default): Q and K_local stay at LongLive's exact native
        #   absolute frame coordinates (`current_start_frame`), so empty-bank / early pose / clean-pass
        #   steps match stock LongLive bit-for-bit (preserving full motion dynamics!), while active
        #   K_entity^act sits in the 3 temporal slots right before K_local (`first_local - 3`).
        # - "relativistic": fixed-span wrapped RoPE inside `[0..rope_max_frames-1]` (ablation mode).
        mute_sink_now = (
            bank.cfg.mute_sink_before_step > 0
            and current_start_frame >= self_sa.sink_size
            and (not bank.capture_clean_pass)
            and (not bank.in_recache_pass)
            and bank.current_step_idx < bank.cfg.mute_sink_before_step
        )
        actual_sink = (
            0 if mute_sink_now
            else (min(sink_tokens, local_end_index) if (sink_tokens > 0 and local_end_index > 0) else 0)
        )
        n_sink_f = actual_sink // frame_seqlen
        planned_sink_used = n_sink_f * frame_seqlen
        # Use explicit `bank.in_recache_pass` (NOT `is_recompute`!) to gate entity injection:
        # LongLive commits `global_end_index = current_end` on step 0, so `is_recompute` is True
        # on denoising steps 1..3 of every block after Block 0!
        ent_pack = (
            bank.get_active_entity_kv_with_layout(block_idx, device=k.device, dtype=v.dtype)
            if (not bank.in_recache_pass and current_start_frame >= self_sa.sink_size)
            else None
        )
        has_active_ent = (
            ent_pack is not None
            and ent_pack[0].shape[1] > 0
            and self_sa.max_attention_size > planned_sink_used
        )
        use_native_abs = bank.cfg.rope_mode in ("auto", "native_absolute")
        max_freq_frames = int(freqs.shape[0])

        if use_native_abs:
            rope_start_f = min(max(0, max_freq_frames - gen_frame), current_start_frame)
            local_base_frame = 0 if current_start_frame < self_sa.sink_size else self_sa.sink_size
        elif bank.in_recache_pass:
            local_base_frame = self_sa.sink_size
            rope_start_f = max(0, (local_end_index // frame_seqlen) - gen_frame)
        elif sink_tokens > 0 and current_start_frame >= self_sa.sink_size:
            local_base_frame = (self_sa.sink_size + 3) if has_active_ent else self_sa.sink_size
            l_roll_frames = max(gen_frame, (local_end_index - sink_tokens) // frame_seqlen)
            rope_start_f = min(bank.cfg.rope_max_frames - gen_frame, local_base_frame + l_roll_frames - gen_frame)
        else:
            local_base_frame = 0
            rope_start_f = min(bank.cfg.rope_max_frames - gen_frame, current_start_frame)
        roped_query = causal_rope_fn(q, grid_sizes, freqs, start_frame=rope_start_f).type_as(v)

        # Assemble strictly iso-budget [K_sink; K_entity^act; K_local] <= max_attention_size
        parts_k: List[torch.Tensor] = []
        parts_v: List[torch.Tensor] = []
        used_tokens = 0
        n_sink_used = 0
        n_ent_used = 0
        n_local_used = 0
        ent_slices_used: List[Tuple[int, int, Optional[Tuple[int, int, int, int]]]] = []

        if n_sink_f > 0:
            k_sink_raw = temp_k[:, :planned_sink_used]
            v_sink = temp_v[:, :planned_sink_used]
            t_sink, s_sink = make_contiguous_frame_rope_indices(
                n_sink_f, 0, frame_seqlen, k.device
            )
            k_sink = apply_ragged_3d_rope(
                k_sink_raw[:, : t_sink.numel()], t_sink, s_sink, freqs, grid_w=bank.cfg.grid_w
            ).type_as(v)
            v_sink = v_sink[:, : t_sink.numel()]
            parts_k.append(k_sink)
            parts_v.append(v_sink)
            n_sink_used = int(k_sink.shape[1])
            used_tokens += n_sink_used

        if has_active_ent:
            k_ent_raw, v_ent, t_ent, s_ent, raw_slices = ent_pack
            max_ent = max(0, self_sa.max_attention_size - used_tokens)
            if k_ent_raw.shape[1] > max_ent:
                k_ent_raw = k_ent_raw[:, :max_ent]
                v_ent = v_ent[:, :max_ent]
                t_ent = t_ent[:max_ent]
                s_ent = s_ent[:max_ent]
            if k_ent_raw.shape[1] > 0:
                if use_native_abs:
                    # Place entity slots right behind the active K_local window in LongLive's absolute frame space
                    planned_local_budget = max(0, self_sa.max_attention_size - used_tokens - k_ent_raw.shape[1])
                    planned_take_local = min(planned_local_budget, max(0, local_end_index - sink_tokens))
                    loc_frames_cov = (planned_take_local + frame_seqlen - 1) // frame_seqlen if planned_take_local > 0 else 0
                    first_local_f = max(self_sa.sink_size, (rope_start_f + gen_frame) - loc_frames_cov)
                    ent_base_f = max(self_sa.sink_size, first_local_f - 3)
                    slot_off = (t_ent - bank.cfg.sink_frames).clamp(min=0)
                    t_ent = (ent_base_f + slot_off).clamp(max=max_freq_frames - 1)
                k_ent = apply_ragged_3d_rope(
                    k_ent_raw, t_ent, s_ent, freqs, grid_w=bank.cfg.grid_w
                ).type_as(v)
                parts_k.append(k_ent)
                parts_v.append(v_ent)
                n_ent_used = int(k_ent.shape[1])
                used_tokens += n_ent_used
                for s0, s1, box in raw_slices:
                    cs0, cs1 = min(s0, n_ent_used), min(s1, n_ent_used)
                    if cs1 > cs0:
                        ent_slices_used.append((cs0, cs1, box))

        local_budget = max(0, self_sa.max_attention_size - used_tokens)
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
            evict_mask_1f = bank.get_looped_local_evict_mask(device=k.device)
            if evict_mask_1f is not None and take_local > num_new_tokens:
                if bank.last_switch_frame > 0:
                    post_sw_toks = max(0, current_start_frame - bank.last_switch_frame) * frame_seqlen
                    pre_sw_len = max(0, take_local - (num_new_tokens + post_sw_toks))
                else:
                    pre_sw_len = take_local - num_new_tokens
                if pre_sw_len > 0:
                    hist_keep = ~evict_mask_1f[s_loc[:pre_sw_len]]
                    tail_keep = torch.ones(take_local - pre_sw_len, dtype=torch.bool, device=k.device)
                    full_keep = torch.cat([hist_keep, tail_keep], dim=0)
                    if bool(full_keep.any().item()):
                        k_loc_raw = k_loc_raw[:, full_keep]
                        v_loc = v_loc[:, full_keep]
                        t_loc = t_loc[full_keep]
                        s_loc = s_loc[full_keep]
            k_loc = apply_ragged_3d_rope(
                k_loc_raw, t_loc, s_loc, freqs, grid_w=bank.cfg.grid_w
            ).type_as(v)
            parts_k.append(k_loc)
            parts_v.append(v_loc)
            n_local_used = int(k_loc.shape[1])

        k_cat = torch.cat(parts_k, dim=1)
        v_cat = torch.cat(parts_v, dim=1)
        bank.record_active_attention_size(k_cat.shape[1], num_entity_tokens=n_ent_used)

        use_region_mask = (
            bank.cfg.enable_region_gated_mask
            and n_ent_used > 0
            and any(box is not None for _, _, box in ent_slices_used)
        )
        if use_region_mask:
            attn_mask = build_region_gated_attn_mask(
                gen_frame=gen_frame,
                n_sink=n_sink_used,
                n_ent=n_ent_used,
                n_local=n_local_used,
                ent_slices=ent_slices_used,
                grid_h=bank.cfg.grid_h,
                grid_w=bank.cfg.grid_w,
                dilate=bank.cfg.region_mask_dilate,
                mask_background_from_entities=bank.cfg.mask_background_from_entities,
                device=k_cat.device,
            )
            out = F.scaled_dot_product_attention(
                roped_query.transpose(1, 2),
                k_cat.transpose(1, 2),
                v_cat.transpose(1, 2),
                attn_mask=attn_mask,
            ).transpose(1, 2)
        else:
            out = attn_fn(roped_query, k_cat, v_cat)
        out = out.flatten(2)
        out = self_sa.o(out)

        # LongLive CausalWanAttentionBlock expects (out, (current_end, local_end_index, cache_update_info))
        return out, (current_end, local_end_index, cache_update_info)

    return hooked_self_forward


def attach_longlive_entity_sink(
    wan_model,
    bank: EntityBank,
    attn_fn,
    causal_rope_fn,
) -> None:
    """Attach non-invasive Entity Sink hooks onto LongLive's `CausalWanModel`."""
    core = _unwrap_wan_model(wan_model)
    for b_idx, blk in enumerate(core.blocks):
        if not hasattr(blk.self_attn, "_orig_ll_entity_sink_forward"):
            blk.self_attn._orig_ll_entity_sink_forward = blk.self_attn.forward
        blk.self_attn.forward = types.MethodType(
            _make_ll_self_attn_hook(b_idx, bank, attn_fn, causal_rope_fn),
            blk.self_attn,
        )
        if not hasattr(blk.cross_attn, "_orig_ll_entity_sink_forward"):
            blk.cross_attn._orig_ll_entity_sink_forward = blk.cross_attn.forward
        blk.cross_attn.forward = types.MethodType(
            _make_ll_cross_attn_hook(b_idx, bank, blk.cross_attn._orig_ll_entity_sink_forward),
            blk.cross_attn,
        )


def detach_longlive_entity_sink(wan_model) -> None:
    """Restore original LongLive attention methods cleanly."""
    core = _unwrap_wan_model(wan_model)
    for blk in core.blocks:
        if hasattr(blk.self_attn, "_orig_ll_entity_sink_forward"):
            blk.self_attn.forward = blk.self_attn._orig_ll_entity_sink_forward
            delattr(blk.self_attn, "_orig_ll_entity_sink_forward")
        if hasattr(blk.cross_attn, "_orig_ll_entity_sink_forward"):
            blk.cross_attn.forward = blk.cross_attn._orig_ll_entity_sink_forward
            delattr(blk.cross_attn, "_orig_ll_entity_sink_forward")


class LongLiveEntitySinkRunner:
    """Plug-and-play interactive inference wrapper for LongLive + Entity Sink."""

    def __init__(
        self,
        pipeline,
        cfg: Optional[EntitySinkConfig] = None,
        attn_fn=None,
        causal_rope_fn=None,
    ) -> None:
        self.pipeline = pipeline
        self.cfg = cfg or EntitySinkConfig()
        core = _unwrap_wan_model(pipeline.generator.model)
        self.bank = EntityBank(self.cfg, num_blocks=len(core.blocks))

        if attn_fn is None or causal_rope_fn is None:
            import wan.modules.causal_model as ll_cm

            attn_fn = attn_fn or ll_cm.attention
            causal_rope_fn = causal_rope_fn or ll_cm.causal_rope_apply

        self._attn_fn = attn_fn
        self._causal_rope_fn = causal_rope_fn
        self._attached = False

    def attach(self) -> None:
        if not self._attached:
            attach_longlive_entity_sink(
                self.pipeline.generator.model,
                self.bank,
                self._attn_fn,
                self._causal_rope_fn,
            )
            self._attached = True

    def detach(self) -> None:
        if self._attached:
            detach_longlive_entity_sink(self.pipeline.generator.model)
            self._attached = False

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.detach()
        return False

    def inference(
        self,
        noise: torch.Tensor,
        text_prompts_list: Sequence[List[str]],
        switch_frame_indices: Sequence[int],
        return_latents: bool = False,
        low_memory: bool = False,
        shot_plans: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
    ):
        """Run LongLive interactive multi-segment generation with Elastic Entity Sink."""
        self.attach()
        self.bank.reset()

        pipe = self.pipeline
        batch_size, num_output_frames, num_channels, height, width = noise.shape
        num_blocks = num_output_frames // pipe.num_frame_per_block
        all_num_frames = [pipe.num_frame_per_block] * num_blocks

        cond_list = [pipe.text_encoder(text_prompts=p) for p in text_prompts_list]
        if low_memory:
            from utils.memory import move_model_to_device_with_memory_preservation
            move_model_to_device_with_memory_preservation(
                pipe.text_encoder, target_device=torch.device("cpu"), preserved_memory_gb=6
            )

        output_device = torch.device("cpu") if low_memory else noise.device
        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=output_device,
            dtype=noise.dtype,
        )

        # Initialize LongLive KV cache & cross-attention cache (plus max_attention_size if stock hasn't run yet)
        pipe._initialize_kv_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        pipe._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        if hasattr(pipe, "_set_all_modules_max_attention_size") and hasattr(pipe, "local_attn_size"):
            pipe._set_all_modules_max_attention_size(pipe.local_attn_size)

        segment_boundaries = [0] + list(switch_frame_indices) + [num_output_frames]
        current_start_frame = 0
        block_cursor = 0

        for seg_idx in range(len(text_prompts_list)):
            seg_end_frame = segment_boundaries[seg_idx + 1]
            cond_dict = cond_list[seg_idx]
            prompt_embeds = cond_dict["prompt_embeds"]
            raw_prompt = text_prompts_list[seg_idx][0]

            # Valid umT5 length from text_encoder tokenizer
            tok_wrapper = getattr(pipe.text_encoder, "tokenizer", None)
            if tok_wrapper is not None:
                ids, mask = tok_wrapper([raw_prompt], return_mask=True, add_special_tokens=True)
                valid_len = int(mask[0].sum().item())
            else:
                valid_len = int(prompt_embeds.shape[1])

            if seg_idx > 0:
                self.bank.note_switch_frame(current_start_frame)
                # Reset crossattn_cache on prompt switch (standard LongLive behavior)
                pipe._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)

            shot_plan = shot_plans[seg_idx] if (shot_plans is not None and seg_idx < len(shot_plans)) else None
            switch_mode = self.bank.begin_segment(
                segment_idx=seg_idx,
                raw_prompt=raw_prompt,
                prompt_embeds=prompt_embeds,
                valid_len=valid_len,
                tokenizer_wrapper=tok_wrapper,
                shot_plan=shot_plan,
            )

            if seg_idx > 0 and switch_mode == "camera_cut" and self.cfg.enable_adaptive_switch:
                core_m = _unwrap_wan_model(pipe.generator.model)
                blk_sink_frames = int(getattr(core_m.blocks[0].self_attn, "sink_size", self.cfg.sink_frames))
                keep_toks = 0 if self.cfg.flush_sink_on_camera_cut else (blk_sink_frames * pipe.frame_seq_length)
                bridge_toks = int(self.cfg.switch_bridge_frames) * pipe.frame_seq_length
                flush_local_kv_cache(pipe.kv_cache1, keep_tokens=keep_toks, bridge_tokens=bridge_toks)
            elif (
                seg_idx > 0
                and (not self.cfg.disable_recache_after_switch)
                and hasattr(pipe, "_recache_after_switch")
                and int(pipe.kv_cache1[0]["local_end_index"].item())
                >= min(pipe.local_attn_size, current_start_frame) * pipe.frame_seq_length
            ):
                # Refresh K_local under the new prompt (protecting K_sink) just like stock LongLive,
                # keeping motion & prompt responsiveness alive on continuous transitions.
                self.bank.probe_active = False
                self.bank.capture_clean_pass = False
                self.bank.in_recache_pass = True
                try:
                    pipe._recache_after_switch(output, current_start_frame, cond_dict)
                finally:
                    self.bank.in_recache_pass = False

            while current_start_frame < seg_end_frame and block_cursor < len(all_num_frames):
                cur_num_frames = all_num_frames[block_cursor]
                block_cursor += 1
                noisy_input = noise[:, current_start_frame : current_start_frame + cur_num_frames]

                # 4 denoising steps (probe on probe_step_idx; timestep-scheduled entity injection)
                for step_idx, current_timestep in enumerate(pipe.denoising_step_list):
                    self.bank.current_step_idx = step_idx
                    self.bank.probe_active = (step_idx == self.cfg.probe_step_idx)
                    self.bank.capture_clean_pass = False
                    timestep = torch.ones([batch_size, cur_num_frames], device=noise.device, dtype=torch.int64) * current_timestep
                    _, denoised_pred = pipe.generator(
                        noisy_image_or_video=noisy_input,
                        conditional_dict=cond_dict,
                        timestep=timestep,
                        kv_cache=pipe.kv_cache1,
                        crossattn_cache=pipe.crossattn_cache,
                        current_start=current_start_frame * pipe.frame_seq_length,
                    )
                    if self.bank.probe_active:
                        self.bank.finalize_block_probe(cur_num_frames, block_start_frame=current_start_frame)
                        self.bank.probe_active = False

                    if step_idx < len(pipe.denoising_step_list) - 1:
                        next_t = pipe.denoising_step_list[step_idx + 1]
                        noisy_input = pipe.scheduler.add_noise(
                            denoised_pred.flatten(0, 1),
                            torch.randn_like(denoised_pred.flatten(0, 1)),
                            next_t * torch.ones([batch_size * cur_num_frames], device=noise.device, dtype=torch.long),
                        ).unflatten(0, denoised_pred.shape[:2])

                output[:, current_start_frame : current_start_frame + cur_num_frames] = denoised_pred.to(output.device)

                # 5th clean context pass (t = 0): capture clean pre-RoPE K/V & commit KV cache
                context_timestep = torch.ones([batch_size, cur_num_frames], device=noise.device, dtype=torch.int64) * pipe.args.context_noise
                self.bank.probe_active = False
                self.bank.capture_clean_pass = True
                pipe.generator(
                    noisy_image_or_video=denoised_pred,
                    conditional_dict=cond_dict,
                    timestep=context_timestep,
                    kv_cache=pipe.kv_cache1,
                    crossattn_cache=pipe.crossattn_cache,
                    current_start=current_start_frame * pipe.frame_seq_length,
                )
                self.bank.capture_clean_pass = False
                self.bank.clear_pending_captures()
                self.bank.finish_block()

                current_start_frame += cur_num_frames
                local_span = max(1, self.cfg.local_attn_size - self.cfg.sink_frames)
                self.bank.maybe_activate_intra_segment(max(0, current_start_frame - local_span))

        video = pipe.vae.decode_to_pixel(output.to(noise.device), use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)
        if return_latents:
            return video, output
        return video
