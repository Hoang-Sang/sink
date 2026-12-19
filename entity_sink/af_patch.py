"""Non-invasive runtime patch and interactive inference runner for Anchor-Forcing."""

from __future__ import annotations

import math
import types
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import EntitySinkConfig
from .entity_bank import EntityBank
from .rope_ragged import (
    apply_ragged_3d_rope,
    make_contiguous_frame_rope_indices,
    make_trimmed_local_rope_indices,
)


def _unwrap_wan_model(model):
    """Unwrap PEFT LoraModel / PeftModel wrappers to reach the underlying CausalWanModel."""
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
    raise AttributeError("Could not locate `.blocks` on generator.model (even after unwrapping PEFT)")


def _make_cross_attn_hook(block_idx: int, bank: EntityBank, orig_forward):
    def hooked_cross_forward(self_ca, x, context, context_lens, crossattn_cache=None):
        if bank.probe_active and block_idx in bank.cfg.probe_layers and bank.current_valid_len > 0:
            b, l_q, n, d = x.size(0), x.size(1), self_ca.num_heads, self_ca.head_dim
            q = self_ca.norm_q(self_ca.q(x)).view(b, l_q, n, d)
            if crossattn_cache is not None and crossattn_cache.get("is_init", False):
                k = crossattn_cache["k"]
            else:
                k = self_ca.norm_k(self_ca.k(context)).view(b, -1, n, d)
            l_valid = min(bank.current_valid_len, k.size(1))
            k_val = k[:, :l_valid]
            # Lightweight side-probe over valid umT5 tokens only: [B, H, L_q, L_valid]
            scores = torch.matmul(
                q.transpose(1, 2).float(),
                k_val.transpose(1, 2).float().transpose(-2, -1),
            ) / math.sqrt(d)
            probs = F.softmax(scores, dim=-1).mean(dim=1)  # [B, L_q, L_valid]
            # Spatially center per frame to suppress background uniform bias
            fs = bank.cfg.frame_seqlen
            n_f = l_q // fs
            if n_f * fs == l_q:
                p_f = probs.view(b, n_f, fs, l_valid)
                p_f = p_f - p_f.mean(dim=2, keepdim=True)
                centered = p_f.view(b, l_q, l_valid)
            else:
                centered = probs - probs.mean(dim=1, keepdim=True)
            bank.record_cross_attn(block_idx, centered)

        return orig_forward(x, context, context_lens, crossattn_cache=crossattn_cache)

    return hooked_cross_forward


def _make_self_attn_hook(block_idx: int, bank: EntityBank, attn_fn, rope_apply_fn, causal_rope_fn):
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
        rope_enhance=False,
        prompt_cache=None,
    ):
        # Delegate training/non-cached path verbatim
        if kv_cache is None:
            return self_sa._orig_entity_sink_forward(
                x, seq_lens, grid_sizes, freqs, block_mask,
                kv_cache=kv_cache, current_start=current_start, cache_start=cache_start,
                sink_recache_after_switch=sink_recache_after_switch,
                rope_enhance=rope_enhance, prompt_cache=prompt_cache,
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

        # Capture un-roped clean K/V strictly on the 5th clean pass (context_timestep = 0)
        if bank.capture_clean_pass:
            bank.capture_clean_block_kv(block_idx, k, v)

        # Always store UN-ROPED K in rolling cache (matching Anchor-Forcing rope_enhance=True)
        if self_sa.local_attn_size != -1 and (current_end > kv_cache["global_end_index"].item()) and (
            num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size
        ):
            num_evicted = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled = kv_cache["local_end_index"].item() - num_evicted - sink_tokens
            local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item() - num_evicted
            local_start_index = local_end_index - num_new_tokens

            temp_k = kv_cache["k"].clone()
            temp_v = kv_cache["v"].clone()
            temp_k[:, sink_tokens:sink_tokens + num_rolled] = (
                temp_k[:, sink_tokens + num_evicted:sink_tokens + num_evicted + num_rolled].clone()
            )
            temp_v[:, sink_tokens:sink_tokens + num_rolled] = (
                temp_v[:, sink_tokens + num_evicted:sink_tokens + num_evicted + num_rolled].clone()
            )
            write_start_index = max(local_start_index, sink_tokens) if is_recompute else local_start_index
            off = max(0, write_start_index - local_start_index)
            wlen = max(0, local_end_index - write_start_index)
            if wlen > 0:
                temp_k[:, write_start_index:local_end_index] = k[:, off:off + wlen]
                temp_v[:, write_start_index:local_end_index] = v[:, off:off + wlen]

            cache_update_info = {
                "action": "roll_and_insert",
                "sink_tokens": sink_tokens,
                "num_rolled_tokens": num_rolled,
                "num_evicted_tokens": num_evicted,
                "local_start_index": local_start_index,
                "local_end_index": local_end_index,
                "write_start_index": write_start_index,
                "write_end_index": local_end_index,
                "new_k": k[:, off:off + wlen],
                "new_v": v[:, off:off + wlen],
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
                temp_k[:, write_start_index:local_end_index] = k[:, off:off + wlen]
                temp_v[:, write_start_index:local_end_index] = v[:, off:off + wlen]

            cache_update_info = {
                "action": "direct_insert",
                "sink_tokens": sink_tokens,
                "local_start_index": local_start_index,
                "local_end_index": local_end_index,
                "write_start_index": write_start_index,
                "write_end_index": local_end_index,
                "new_k": k[:, off:off + wlen],
                "new_v": v[:, off:off + wlen],
                "current_end": current_end,
                "is_recompute": is_recompute,
            }

        # --- Fixed-Layout Tri-Region 3D-RoPE (v2 spec Section 4.6) ---
        # K_sink: [0, 2], K_entity^act: [3, 5], K_local: [6, 6+L_roll-1]=[6, 14], Q: [12, 14]
        if sink_tokens > 0 and current_start_frame >= self_sa.sink_size:
            local_base_frame = self_sa.sink_size + 3  # 6 (strictly after entity slots [3, 5])
            l_roll_frames = max(gen_frame, (local_end_index - sink_tokens) // frame_seqlen)
            rope_start_f = min(bank.cfg.rope_max_frames - gen_frame, local_base_frame + l_roll_frames - gen_frame)
        else:
            local_base_frame = 0
            rope_start_f = min(bank.cfg.rope_max_frames - gen_frame, current_start_frame)
        roped_query = causal_rope_fn(q, grid_sizes, freqs, start_frame=rope_start_f).type_as(v)

        if sink_tokens <= 0:
            avail = min(local_end_index, self_sa.max_attention_size)
            start_w = local_end_index - avail
            k_loc = temp_k[:, start_w:local_end_index]
            v_loc = temp_v[:, start_w:local_end_index]
            t_loc, s_loc = make_trimmed_local_rope_indices(avail, rope_start_f + gen_frame, frame_seqlen, k.device)
            k_loc = apply_ragged_3d_rope(k_loc, t_loc, s_loc, freqs, grid_w=bank.cfg.grid_w).type_as(v)
            bank.record_active_attention_size(k_loc.shape[1])
            out = attn_fn(roped_query, k_loc, v_loc)
        else:
            # 1. K_sink (0..sink_tokens-1), with optional non-destructive read-time index gathering
            k_sink_full = temp_k[:, :sink_tokens]
            v_sink_full = temp_v[:, :sink_tokens]
            t_sink, s_sink = make_contiguous_frame_rope_indices(self_sa.sink_size, 0, frame_seqlen, k.device)

            if bank.p1_dormant_indices is not None and current_start_frame >= self_sa.sink_size:
                dorm_mask = torch.zeros(sink_tokens, dtype=torch.bool, device=k.device)
                dorm_mask[bank.p1_dormant_indices.to(k.device)] = True
                keep_idx = (~dorm_mask).nonzero(as_tuple=False).squeeze(-1)
                k_sink = apply_ragged_3d_rope(
                    k_sink_full[:, keep_idx], t_sink[keep_idx], s_sink[keep_idx], freqs, grid_w=bank.cfg.grid_w
                ).type_as(v)
                v_sink = v_sink_full[:, keep_idx]
            else:
                k_sink = apply_ragged_3d_rope(
                    k_sink_full, t_sink, s_sink, freqs, grid_w=bank.cfg.grid_w
                ).type_as(v)
                v_sink = v_sink_full

            # 2. K_entity^act (replaces Anchor-Forcing's prompt_cache when replace_prompt_cache=True)
            ent_pack = bank.get_active_entity_kv(block_idx, device=k.device, dtype=v.dtype) if bank.cfg.replace_prompt_cache else None
            if ent_pack is not None:
                k_ent_raw, v_ent, t_ent, s_ent = ent_pack
                # Ensure entity slice never pushes K_sink + K_entity beyond max_attention_size
                max_ent_allowed = max(0, self_sa.max_attention_size - k_sink.shape[1])
                if k_ent_raw.shape[1] > max_ent_allowed:
                    k_ent_raw = k_ent_raw[:, :max_ent_allowed]
                    v_ent = v_ent[:, :max_ent_allowed]
                    t_ent = t_ent[:max_ent_allowed]
                    s_ent = s_ent[:max_ent_allowed]
                k_ent = apply_ragged_3d_rope(k_ent_raw, t_ent, s_ent, freqs, grid_w=bank.cfg.grid_w).type_as(v)
            else:
                k_ent, v_ent = None, None

            # 3. K_local (strictly iso-budget: remaining tokens after K_sink + K_entity^act)
            ent_len = k_ent.shape[1] if k_ent is not None else 0
            local_budget = max(0, self_sa.max_attention_size - k_sink.shape[1] - ent_len)
            avail_local = max(0, local_end_index - sink_tokens)
            take_local = min(local_budget, avail_local)

            parts_k = [k_sink]
            parts_v = [v_sink]
            if k_ent is not None and ent_len > 0:
                parts_k.append(k_ent)
                parts_v.append(v_ent)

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
                k_loc = apply_ragged_3d_rope(k_loc_raw, t_loc, s_loc, freqs, grid_w=bank.cfg.grid_w).type_as(v)
                parts_k.append(k_loc)
                parts_v.append(v_loc)

            k_cat = torch.cat(parts_k, dim=1)
            v_cat = torch.cat(parts_v, dim=1)
            bank.record_active_attention_size(k_cat.shape[1])
            out = attn_fn(roped_query, k_cat, v_cat)

        out = self_sa.o(out.flatten(2))
        return out, (current_end, local_end_index, cache_update_info)

    return hooked_self_forward


def patch_anchor_forcing_pipeline(
    pipeline,
    cfg: Optional[EntitySinkConfig] = None,
    attn_fn=None,
    causal_rope_fn=None,
) -> EntityBank:
    """Attach Elastic Compositional Entity Sink hooks to an Anchor-Forcing pipeline in memory."""
    cfg = cfg or EntitySinkConfig()
    wan_model = _unwrap_wan_model(pipeline.generator.model)
    num_blocks = len(wan_model.blocks)
    bank = EntityBank(cfg, num_blocks=num_blocks)

    if attn_fn is None:
        from wan.modules.attention import attention as _wan_attention

        def _dtype_safe_attn(q, k, v):
            return _wan_attention(q, k, v, dtype=q.dtype).to(q.dtype)

        attn_fn = _dtype_safe_attn
    if causal_rope_fn is None:
        from wan.modules.causal_model import causal_rope_apply as _af_causal_rope_apply
        causal_rope_fn = _af_causal_rope_apply

    for blk_idx, blk in enumerate(wan_model.blocks):
        sa = blk.self_attn
        if not hasattr(sa, "_orig_entity_sink_forward"):
            sa._orig_entity_sink_forward = sa.forward
        sa.forward = types.MethodType(
            _make_self_attn_hook(blk_idx, bank, attn_fn, None, causal_rope_fn),
            sa,
        )

        ca = blk.cross_attn
        if not hasattr(ca, "_orig_entity_sink_forward"):
            ca._orig_entity_sink_forward = ca.forward
        ca.forward = types.MethodType(
            _make_cross_attn_hook(blk_idx, bank, ca._orig_entity_sink_forward),
            ca,
        )

    pipeline._entity_bank = bank
    return bank


class EntitySinkRunner:
    """Interactive multi-segment runner using Anchor-Forcing + Elastic Entity Sink."""

    def __init__(
        self,
        pipeline,
        cfg: Optional[EntitySinkConfig] = None,
        attn_fn=None,
        causal_rope_fn=None,
    ) -> None:
        self.pipeline = pipeline
        self.cfg = cfg or EntitySinkConfig()
        self.bank = patch_anchor_forcing_pipeline(
            pipeline, self.cfg, attn_fn=attn_fn, causal_rope_fn=causal_rope_fn
        )

    def _encode_prompts_with_lengths(self, text_prompts_list: List[List[str]]) -> Tuple[List[dict], List[int]]:
        """Encode prompts using pipeline.text_encoder while recording valid token counts."""
        cond_list: List[dict] = []
        valid_lens: List[int] = []
        tok_wrapper = getattr(self.pipeline.text_encoder, "tokenizer", None)

        for seg_prompts in text_prompts_list:
            cond = self.pipeline.text_encoder(text_prompts=seg_prompts)
            if tok_wrapper is not None:
                _, mask = tok_wrapper(seg_prompts, return_mask=True, add_special_tokens=True)
                vlen = int(mask.gt(0).sum(dim=1)[0].item())
            else:
                vlen = int((cond["prompt_embeds"][0].abs().sum(dim=-1) > 0).sum().item())
            cond_list.append(cond)
            valid_lens.append(max(1, vlen))
        return cond_list, valid_lens

    @torch.no_grad()
    def generate_interactive(
        self,
        noise: torch.Tensor,
        text_prompts_list: List[List[str]],
        switch_frame_indices: List[int],
        low_memory: bool = False,
        return_latents: bool = False,
    ):
        """Run interactive streaming generation identical to Anchor-Forcing with Entity Sink."""
        p = self.pipeline
        self.bank.reset()

        batch_size, num_output_frames, num_channels, height, width = noise.shape
        assert len(text_prompts_list) >= 1
        assert len(switch_frame_indices) == len(text_prompts_list) - 1
        assert num_output_frames % p.num_frame_per_block == 0
        num_blocks = num_output_frames // p.num_frame_per_block

        cond_list, valid_lens = self._encode_prompts_with_lengths(text_prompts_list)
        tok_wrapper = getattr(p.text_encoder, "tokenizer", None)

        if low_memory and not getattr(p.text_encoder, "_keep_on_cpu", False):
            from utils.memory import gpu, get_cuda_free_memory_gb, move_model_to_device_with_memory_preservation
            gpu_mem_pres = get_cuda_free_memory_gb(gpu) + 5
            move_model_to_device_with_memory_preservation(
                p.text_encoder, target_device=gpu, preserved_memory_gb=gpu_mem_pres
            )

        output_device = torch.device("cpu") if low_memory else noise.device
        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=output_device,
            dtype=noise.dtype,
        )

        local_attn_cfg = getattr(p.args.model_kwargs, "local_attn_size", -1)
        kv_cache_size = (local_attn_cfg * p.frame_seq_length) if local_attn_cfg != -1 else (num_output_frames * p.frame_seq_length)
        p._initialize_kv_cache(batch_size, dtype=noise.dtype, device=noise.device, kv_cache_size_override=kv_cache_size)
        p._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        p.prompt_cache = None  # Replaced iso-budget by EntityBank (K_entity^act)

        p.generator.model.local_attn_size = p.local_attn_size
        p._set_all_modules_max_attention_size(p.local_attn_size)

        # Register P1 (segment 0)
        self.bank.begin_segment(0, text_prompts_list[0][0], cond_list[0]["prompt_embeds"], valid_lens[0], tok_wrapper)

        current_start_frame = 0
        all_num_frames = [p.num_frame_per_block] * num_blocks
        segment_idx = 0
        next_switch_pos = switch_frame_indices[0] if switch_frame_indices else None

        for current_num_frames in all_num_frames:
            if next_switch_pos is not None and current_start_frame >= next_switch_pos:
                segment_idx += 1
                self.bank.begin_segment(
                    segment_idx,
                    text_prompts_list[segment_idx][0],
                    cond_list[segment_idx]["prompt_embeds"],
                    valid_lens[segment_idx],
                    tok_wrapper,
                )
                if self.cfg.disable_recache_after_switch:
                    for blk in p.crossattn_cache:
                        blk["k"].zero_()
                        blk["v"].zero_()
                        blk["is_init"] = False
                else:
                    p._recache_after_switch(output, current_start_frame, cond_list[segment_idx])

                next_switch_pos = switch_frame_indices[segment_idx] if segment_idx < len(switch_frame_indices) else None

            cond_in_use = cond_list[segment_idx]
            noisy_input = noise[:, current_start_frame : current_start_frame + current_num_frames]

            for step_idx, current_timestep in enumerate(p.denoising_step_list):
                timestep = torch.ones([batch_size, current_num_frames], device=noise.device, dtype=torch.int64) * current_timestep
                self.bank.probe_active = (step_idx == self.cfg.probe_step_idx)

                _, denoised_pred = p.generator(
                    noisy_image_or_video=noisy_input,
                    conditional_dict=cond_in_use,
                    timestep=timestep,
                    kv_cache=p.kv_cache1,
                    crossattn_cache=p.crossattn_cache,
                    current_start=current_start_frame * p.frame_seq_length,
                    rope_enhance=True,
                    prompt_cache=None,
                    new_prompt_chunk_flag=False,
                )
                if self.bank.probe_active:
                    self.bank.probe_active = False
                    self.bank.finalize_block_probe(current_num_frames, block_start_frame=current_start_frame)

                if step_idx < len(p.denoising_step_list) - 1:
                    next_timestep = p.denoising_step_list[step_idx + 1]
                    noisy_input = p.scheduler.add_noise(
                        denoised_pred.flatten(0, 1),
                        torch.randn_like(denoised_pred.flatten(0, 1)),
                        next_timestep * torch.ones([batch_size * current_num_frames], device=noise.device, dtype=torch.long),
                    ).unflatten(0, denoised_pred.shape[:2])

            output[:, current_start_frame : current_start_frame + current_num_frames] = denoised_pred.to(output.device)

            # 5th clean pass (context_timestep = 0): capture pre-RoPE entity K/V if latched
            context_timestep = torch.ones([batch_size, current_num_frames], device=noise.device, dtype=torch.int64) * p.args.context_noise
            self.bank.capture_clean_pass = True
            p.generator(
                noisy_image_or_video=denoised_pred,
                conditional_dict=cond_in_use,
                timestep=context_timestep,
                kv_cache=p.kv_cache1,
                crossattn_cache=p.crossattn_cache,
                current_start=current_start_frame * p.frame_seq_length,
                rope_enhance=True,
                prompt_cache=None,
                new_prompt_chunk_flag=False,
            )
            self.bank.capture_clean_pass = False
            self.bank.clear_pending_captures()

            current_start_frame += current_num_frames
            # Intra-segment activation: promote any candidate whose f* has left K_local
            local_span = max(1, self.cfg.local_attn_size - self.cfg.sink_frames)
            self.bank.maybe_activate_intra_segment(max(0, current_start_frame - local_span))

        if low_memory:
            # Release KV/cross-attn caches first so VAE decode fits easily inside 15 GB T4 VRAM
            p.kv_cache1 = None
            p.crossattn_cache = None
            if noise.device.type == "cuda":
                torch.cuda.empty_cache()

            offloaded_gen = False
            if noise.device.type == "cuda":
                try:
                    from utils.memory import get_cuda_free_memory_gb
                    if get_cuda_free_memory_gb(noise.device) < 6.0 and hasattr(p.generator, "to"):
                        p.generator.to("cpu")
                        torch.cuda.empty_cache()
                        offloaded_gen = True
                except Exception:
                    pass

            if hasattr(p.vae, "to"):
                p.vae.to(device=noise.device)

            vae_inner = getattr(p.vae, "model", None)
            if batch_size == 1 and vae_inner is not None and hasattr(vae_inner, "cached_decode"):
                if hasattr(vae_inner, "clear_cache"):
                    vae_inner.clear_cache()
                decoded_chunks = []
                vae_chunk_size = 15
                for start_f in range(0, num_output_frames, vae_chunk_size):
                    chunk = output[:, start_f : min(num_output_frames, start_f + vae_chunk_size)].to(noise.device)
                    dec = p.vae.decode_to_pixel(chunk, use_cache=True).cpu()
                    decoded_chunks.append(dec)
                if hasattr(vae_inner, "clear_cache"):
                    vae_inner.clear_cache()
                video = torch.cat(decoded_chunks, dim=1)
            else:
                video = p.vae.decode_to_pixel(output.to(noise.device), use_cache=False).cpu()

            if offloaded_gen:
                if hasattr(p.vae, "to"):
                    p.vae.to("cpu")
                if noise.device.type == "cuda":
                    torch.cuda.empty_cache()
                p.generator.to(device=noise.device)
        else:
            video = p.vae.decode_to_pixel(output.to(noise.device), use_cache=False)

        video = (video * 0.5 + 0.5).clamp(0, 1)
        if return_latents:
            return video, output, dict(self.bank.telemetry)
        return video, dict(self.bank.telemetry)
