"""Non-invasive runtime KV-cache patch & interactive runner for Self-Forcing (Wan2.1-T2V-1.3B).

Attaches Elastic Compositional Entity Sink cleanly onto Self-Forcing's `CausalWanModel`
with ZERO modifications to the `Self-Forcing` repository:
- Matches Self-Forcing's exact `CausalWanSelfAttention.forward` signature (in-place
  `kv_cache` writes, returns `x` directly rather than `(x, cache_update_info)`).
- Supports BOTH `sink_size == 0` (standard Self-Forcing FIFO rolling window) and
  `sink_size > 0` (e.g., Infinite-Forcing / attention-sink checkpoints).
- Stores pre-RoPE (un-rotated) keys in `kv_cache["k"]` and applies vectorized
  `apply_ragged_3d_rope` inside Wan2.1's `[0..20]` trained temporal span.
- Carves `K_entity^act` (`<= B_ent = 1560`) out of `K_local` under the strict
  iso-budget invariant `|K_sink| + |K_entity^act| + |K_local| <= max_attention_size`.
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
if __package__:
    from .region_guidance import (
        background_anchor_statistics, background_preservation_mask, stabilize_background_appearance,
    )
else:
    from region_guidance import (
        background_anchor_statistics, background_preservation_mask, stabilize_background_appearance,
    )
from entity_sink.rope_ragged import (
    apply_ragged_3d_rope,
    build_region_gated_attn_mask,
    make_contiguous_frame_rope_indices,
    make_trimmed_local_rope_indices,
)


def build_sf_block_schedule(
    num_frames: int,
    num_frame_per_block: int,
    independent_first_frame: bool = False,
) -> List[int]:
    """Compute and validate exact block frame sizes matching Self-Forcing's schedule."""
    if num_frames <= 0:
        raise ValueError(f"num_frames must be > 0, got {num_frames}")
    if num_frame_per_block <= 0:
        raise ValueError(f"num_frame_per_block must be > 0, got {num_frame_per_block}")
    if independent_first_frame:
        rem = num_frames - 1
        if rem < 0 or rem % num_frame_per_block != 0:
            raise ValueError(
                f"With independent_first_frame=True, num_frames - 1 ({rem}) must be divisible by "
                f"num_frame_per_block ({num_frame_per_block}); got num_frames={num_frames}."
            )
        return [1] + [num_frame_per_block] * (rem // num_frame_per_block)
    if num_frames % num_frame_per_block != 0:
        raise ValueError(
            f"num_frames ({num_frames}) must be divisible by num_frame_per_block ({num_frame_per_block})."
        )
    return [num_frame_per_block] * (num_frames // num_frame_per_block)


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
    """Unwrap wrappers to reach Self-Forcing's CausalWanModel."""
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
    raise AttributeError("Could not locate `.blocks` on Self-Forcing generator.model")


def _make_sf_cross_attn_hook(block_idx: int, bank: EntityBank, orig_forward):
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


def _make_sf_self_attn_hook(block_idx: int, bank: EntityBank, attn_fn, causal_rope_fn):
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
        **kwargs,
    ):
        # Non-cached / training path delegates verbatim
        if kv_cache is None:
            return self_sa._orig_sf_entity_sink_forward(
                x, seq_lens, grid_sizes, freqs, block_mask,
                kv_cache=kv_cache, current_start=current_start, cache_start=cache_start,
                **kwargs,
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

        # Capture un-roped clean K/V on the clean context pass (t = 0)
        if bank.capture_clean_pass:
            bank.capture_clean_block_kv(block_idx, k, v)

        # Store UN-ROPED K in Self-Forcing's in-place rolling cache
        if self_sa.local_attn_size != -1 and (current_end > kv_cache["global_end_index"].item()) and (
            num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size
        ):
            num_evicted = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled = kv_cache["local_end_index"].item() - num_evicted - sink_tokens
            kv_cache["k"][:, sink_tokens : sink_tokens + num_rolled] = (
                kv_cache["k"][:, sink_tokens + num_evicted : sink_tokens + num_evicted + num_rolled].clone()
            )
            kv_cache["v"][:, sink_tokens : sink_tokens + num_rolled] = (
                kv_cache["v"][:, sink_tokens + num_evicted : sink_tokens + num_evicted + num_rolled].clone()
            )
            local_end_index = (
                kv_cache["local_end_index"].item()
                + current_end
                - kv_cache["global_end_index"].item()
                - num_evicted
            )
            local_start_index = local_end_index - num_new_tokens
            kv_cache["k"][:, local_start_index:local_end_index] = k
            kv_cache["v"][:, local_start_index:local_end_index] = v
        else:
            local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
            local_start_index = local_end_index - num_new_tokens
            kv_cache["k"][:, local_start_index:local_end_index] = k
            kv_cache["v"][:, local_start_index:local_end_index] = v

        # Check active entity injection BEFORE choosing temporal RoPE layout so that:
        # 1) Block 0 (current_start_frame < sink_size) uses exact [0..gen_frame-1] with zero clamping,
        # 2) Steps with 0 injected entity tokens (Seg 0, early pose steps, clean pass, empty-bank control)
        #    use stock contiguous RoPE with zero dead temporal gap, preserving natural motion dynamics,
        # 3) Steps with active entities reserve [sink_size .. sink_size+2] for K_entity^act cleanly.
        ent_pack = (
            bank.get_active_entity_kv_with_layout(block_idx, device=k.device, dtype=v.dtype)
            if current_start_frame >= self_sa.sink_size
            else None
        )
        mute_sink_now = (
            bank.cfg.mute_sink_before_step > 0
            and current_start_frame >= self_sa.sink_size
            and (not bank.capture_clean_pass)
            and bank.current_step_idx < bank.cfg.mute_sink_before_step
        )
        actual_sink_tokens = (
            0 if mute_sink_now
            else (min(sink_tokens, local_end_index) if (sink_tokens > 0 and local_end_index > 0) else 0)
        )
        n_sink_f = actual_sink_tokens // frame_seqlen
        planned_sink_used = n_sink_f * frame_seqlen
        has_active_ent = (
            ent_pack is not None
            and ent_pack[0].shape[1] > 0
            and self_sa.max_attention_size > planned_sink_used
        )

        if current_start_frame < self_sa.sink_size:
            local_base_frame = 0
            rope_start_f = min(bank.cfg.rope_max_frames - gen_frame, current_start_frame)
        else:
            local_base_frame = (self_sa.sink_size + 3) if has_active_ent else self_sa.sink_size
            l_roll_frames = max(gen_frame, (local_end_index - sink_tokens) // frame_seqlen)
            rope_start_f = min(bank.cfg.rope_max_frames - gen_frame, local_base_frame + l_roll_frames - gen_frame)
        roped_query = causal_rope_fn(q, grid_sizes, freqs, start_frame=rope_start_f).type_as(v)

        # Assemble strictly iso-budget [K_sink (if sink_size>0); K_entity^act; K_local] <= max_attention_size
        parts_k: List[torch.Tensor] = []
        parts_v: List[torch.Tensor] = []
        used_tokens = 0
        n_sink_used = 0
        n_ent_used = 0
        n_local_used = 0
        ent_slices_used: List[Tuple[int, int, Optional[Tuple[int, int, int, int]]]] = []

        if n_sink_f > 0:
            k_sink_raw = kv_cache["k"][:, : n_sink_f * frame_seqlen]
            v_sink = kv_cache["v"][:, : n_sink_f * frame_seqlen]
            t_sink, s_sink = make_contiguous_frame_rope_indices(n_sink_f, 0, frame_seqlen, k.device)
            k_sink = apply_ragged_3d_rope(
                k_sink_raw, t_sink, s_sink, freqs, grid_w=bank.cfg.grid_w
            ).type_as(v)
            parts_k.append(k_sink)
            parts_v.append(v_sink)
            n_sink_used = int(k_sink.shape[1])
            used_tokens += n_sink_used

        if has_active_ent:
            k_ent_raw, v_ent, t_ent, s_ent, raw_slices = ent_pack
            # Align entity temporal slots strictly to [sink_size .. sink_size+2] (no collision with K_local)
            if self_sa.sink_size != bank.cfg.sink_frames:
                t_ent = (self_sa.sink_size + (t_ent - bank.cfg.sink_frames)).clamp(min=0)
            max_ent = max(0, self_sa.max_attention_size - used_tokens)
            if k_ent_raw.shape[1] > max_ent:
                k_ent_raw = k_ent_raw[:, :max_ent]
                v_ent = v_ent[:, :max_ent]
                t_ent = t_ent[:max_ent]
                s_ent = s_ent[:max_ent]
            if k_ent_raw.shape[1] > 0:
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
            k_loc_raw = kv_cache["k"][:, loc_start:local_end_index]
            v_loc = kv_cache["v"][:, loc_start:local_end_index]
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
        kv_cache["global_end_index"].fill_(current_end)
        kv_cache["local_end_index"].fill_(local_end_index)

        out = out.flatten(2)
        out = self_sa.o(out)
        return out

    return hooked_self_forward


def attach_self_forcing_entity_sink(
    wan_model,
    bank: EntityBank,
    attn_fn,
    causal_rope_fn,
) -> None:
    """Attach non-invasive Entity Sink hooks onto Self-Forcing's `CausalWanModel`."""
    core = _unwrap_wan_model(wan_model)
    for b_idx, blk in enumerate(core.blocks):
        if not hasattr(blk.self_attn, "_orig_sf_entity_sink_forward"):
            blk.self_attn._orig_sf_entity_sink_forward = blk.self_attn.forward
        blk.self_attn.forward = types.MethodType(
            _make_sf_self_attn_hook(b_idx, bank, attn_fn, causal_rope_fn),
            blk.self_attn,
        )
        if not hasattr(blk.cross_attn, "_orig_sf_entity_sink_forward"):
            blk.cross_attn._orig_sf_entity_sink_forward = blk.cross_attn.forward
        blk.cross_attn.forward = types.MethodType(
            _make_sf_cross_attn_hook(b_idx, bank, blk.cross_attn._orig_sf_entity_sink_forward),
            blk.cross_attn,
        )


def detach_self_forcing_entity_sink(wan_model) -> None:
    """Restore original Self-Forcing attention methods cleanly."""
    core = _unwrap_wan_model(wan_model)
    for blk in core.blocks:
        if hasattr(blk.self_attn, "_orig_sf_entity_sink_forward"):
            blk.self_attn.forward = blk.self_attn._orig_sf_entity_sink_forward
            delattr(blk.self_attn, "_orig_sf_entity_sink_forward")
        if hasattr(blk.cross_attn, "_orig_sf_entity_sink_forward"):
            blk.cross_attn.forward = blk.cross_attn._orig_sf_entity_sink_forward
            delattr(blk.cross_attn, "_orig_sf_entity_sink_forward")


class SelfForcingEntitySinkRunner:
    """Plug-and-play interactive inference wrapper for Self-Forcing + Entity Sink."""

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
            import wan.modules.causal_model as sf_cm

            attn_fn = attn_fn or sf_cm.attention
            causal_rope_fn = (
                causal_rope_fn
                or getattr(sf_cm, "causal_rope_apply", None)
                or getattr(sf_cm, "block_relativistic_rope", None)
            )
            if causal_rope_fn is None:
                raise AttributeError("wan.modules.causal_model provides neither causal_rope_apply nor block_relativistic_rope")

        self._attn_fn = attn_fn
        self._causal_rope_fn = causal_rope_fn
        self._attached = False

    def attach(self) -> None:
        if not self._attached:
            attach_self_forcing_entity_sink(
                self.pipeline.generator.model,
                self.bank,
                self._attn_fn,
                self._causal_rope_fn,
            )
            self._attached = True

    def detach(self) -> None:
        if self._attached:
            detach_self_forcing_entity_sink(self.pipeline.generator.model)
            self._attached = False

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.detach()
        return False

    def inference_interactive(
        self,
        noise: torch.Tensor,
        text_prompts_list: Sequence[List[str]],
        switch_frame_indices: Sequence[int],
        return_latents: bool = False,
        shot_plans: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
        stabilize_background: bool = False,
    ):
        """Run multi-segment interactive streaming on Self-Forcing's CausalInferencePipeline."""
        self.attach()
        self.bank.reset()
        self.bank.telemetry["region_guidance"] = []
        self.bank.telemetry["background_anchor"] = []

        pipe = self.pipeline
        batch_size, num_output_frames, num_channels, height, width = noise.shape
        all_num_frames = build_sf_block_schedule(
            num_frames=num_output_frames,
            num_frame_per_block=int(pipe.num_frame_per_block),
            independent_first_frame=bool(getattr(pipe, "independent_first_frame", False)),
        )

        cond_list = [pipe.text_encoder(text_prompts=p) for p in text_prompts_list]
        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype,
        )

        pipe._initialize_kv_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        pipe._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)

        segment_boundaries = [0] + list(switch_frame_indices) + [num_output_frames]
        current_start_frame = 0
        block_cursor = 0
        appearance_reference = None
        appearance_reference_start = 0
        appearance_reference_boxes = []

        for seg_idx in range(len(text_prompts_list)):
            seg_end_frame = segment_boundaries[seg_idx + 1]
            cond_dict = cond_list[seg_idx]
            prompt_embeds = cond_dict["prompt_embeds"]
            raw_prompt = text_prompts_list[seg_idx][0]

            tok_wrapper = getattr(pipe.text_encoder, "tokenizer", None)
            if tok_wrapper is not None:
                ids, mask = tok_wrapper([raw_prompt], return_mask=True, add_special_tokens=True)
                valid_len = int(mask[0].sum().item())
            else:
                valid_len = int(prompt_embeds.shape[1])

            if seg_idx > 0:
                self.bank.note_switch_frame(current_start_frame)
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

            edit_boxes = shot_plan.get("edit_boxes") if shot_plan else None
            reference_mask = None
            if seg_idx > 0 and current_start_frame > 0 and switch_mode == "continuous" and edit_boxes:
                reference_mask = background_preservation_mask(edit_boxes, height, width, noise.device)
                reference_frame = output[:, current_start_frame - 1 : current_start_frame]

            if switch_mode == "camera_cut":
                appearance_reference = None
                appearance_reference_boxes = []
            appearance_mask = None
            appearance_statistics = None
            if stabilize_background and edit_boxes:
                appearance_mask = background_preservation_mask(
                    [*appearance_reference_boxes, *edit_boxes], height, width, noise.device
                )
                if appearance_reference is not None:
                    appearance_statistics = background_anchor_statistics(appearance_reference, appearance_mask)

            while current_start_frame < seg_end_frame and block_cursor < len(all_num_frames):
                cur_num_frames = all_num_frames[block_cursor]
                block_cursor += 1
                noisy_input = noise[:, current_start_frame : current_start_frame + cur_num_frames]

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
                        if reference_mask is not None:
                            denoised_pred = torch.lerp(
                                denoised_pred.float(), reference_frame.float(), reference_mask
                            ).to(denoised_pred.dtype)
                            self.bank.telemetry["region_guidance"].append({
                                "segment": seg_idx,
                                "reference_latent_frame": current_start_frame - 1,
                                "target_latent_frame": current_start_frame,
                                "target_latent_frame_count": cur_num_frames,
                                "edit_boxes": edit_boxes,
                                "mean_preservation_weight": float(reference_mask.mean().item()),
                                "next_timestep": int(next_t),
                            })
                            reference_mask = None
                        noisy_input = pipe.scheduler.add_noise(
                            denoised_pred.flatten(0, 1),
                            torch.randn_like(denoised_pred.flatten(0, 1)),
                            next_t * torch.ones([batch_size * cur_num_frames], device=noise.device, dtype=torch.long),
                        ).unflatten(0, denoised_pred.shape[:2])

                if appearance_mask is not None:
                    if appearance_reference is None:
                        appearance_reference = denoised_pred.detach().clone()
                        appearance_reference_start = current_start_frame
                        appearance_reference_boxes = list(edit_boxes)
                        appearance_statistics = background_anchor_statistics(appearance_reference, appearance_mask)
                    else:
                        denoised_pred = stabilize_background_appearance(
                            denoised_pred, appearance_mask, appearance_statistics
                        )
                        self.bank.telemetry["background_anchor"].append({
                            "segment": seg_idx,
                            "reference_latent_frame": appearance_reference_start,
                            "target_latent_frame": current_start_frame,
                        })

                output[:, current_start_frame : current_start_frame + cur_num_frames] = denoised_pred

                # 5th clean context pass (t = 0): capture clean pre-RoPE K/V & commit KV cache
                context_noise = getattr(pipe.args, "context_noise", 0)
                context_timestep = torch.ones([batch_size, cur_num_frames], device=noise.device, dtype=torch.int64) * context_noise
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

        video = pipe.vae.decode_to_pixel(output, use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)
        if return_latents:
            return video, output
        return video
