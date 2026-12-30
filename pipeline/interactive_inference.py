"""Unified Interactive Multi-Prompt Pipeline for BOTH Self-Forcing and LongLive.

Replaces separate monkey-patched `ll_patch.py` and `sf_patch.py` runners with ONE clean
subclass of `CausalInferencePipeline` that natively attaches `EntityBank` onto
`CausalWanModel` (supporting `--arm stock | empty_bank | entity_sink | looped_readiness`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch

from entity_sink.config import EntitySinkConfig
from entity_sink.entity_bank import EntityBank
from entity_sink.region_guidance import (
    apply_switch_trust_region_projection,
    background_anchor_statistics,
    background_preservation_mask,
    stabilize_background_appearance,
)
from pipeline.causal_inference import (
    CausalInferencePipeline,
    build_block_schedule,
    flush_local_kv_cache,
)
from utils.checkpoint import unwrap_wan_model
from utils.memory import move_model_to_device_with_memory_preservation


class InteractiveCausalInferencePipeline(CausalInferencePipeline):
    """Unified multi-segment interactive pipeline for Self-Forcing & LongLive + Entity Sink."""

    def __init__(self, *args, entity_cfg: Optional[EntitySinkConfig] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.entity_cfg = entity_cfg
        self.last_telemetry: Optional[Dict[str, Any]] = None

    def _build_bank(self, entity_cfg: Optional[EntitySinkConfig]) -> Optional[EntityBank]:
        if entity_cfg is None:
            return None
        core = unwrap_wan_model(self.generator.model)
        return EntityBank(entity_cfg, num_blocks=len(core.blocks))

    def inference_interactive(
        self,
        noise: torch.Tensor,
        text_prompts_list: Sequence[List[str]],
        switch_frame_indices: Sequence[int],
        entity_cfg: Optional[EntitySinkConfig] = None,
        shot_plans: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
        stabilize_background: bool = False,
        return_latents: bool = False,
        low_memory: bool = False,
        generator: Optional[torch.Generator] = None,
    ):
        """Run multi-segment interactive generation on Self-Forcing or LongLive.

        When `entity_cfg is None` (and `self.entity_cfg is None`), runs unmodified stock
        Self-Forcing or LongLive interactive streaming cleanly through the same unified pipeline.
        """
        cfg = entity_cfg if entity_cfg is not None else self.entity_cfg
        bank = self._build_bank(cfg)
        core = unwrap_wan_model(self.generator.model)

        batch_size, num_output_frames, num_channels, height, width = noise.shape
        if len(text_prompts_list) < 1:
            raise ValueError("text_prompts_list must not be empty")
        if len(switch_frame_indices) != len(text_prompts_list) - 1:
            raise ValueError(
                f"Expected {len(text_prompts_list) - 1} switch indices, got {len(switch_frame_indices)}"
            )

        all_num_frames = build_block_schedule(
            num_frames=num_output_frames,
            num_frame_per_block=self.num_frame_per_block,
            independent_first_frame=self.independent_first_frame,
        )

        cond_list = [self.text_encoder(text_prompts=p) for p in text_prompts_list]
        if low_memory and not getattr(self.text_encoder, "_keep_on_cpu", False):
            move_model_to_device_with_memory_preservation(
                self.text_encoder, target_device=torch.device("cpu"), preserved_memory_gb=6
            )

        output_device = torch.device("cpu") if low_memory else noise.device
        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=output_device,
            dtype=noise.dtype,
        )

        kv_cache_size = (
            self.local_attn_size * self.frame_seq_length
            if self.local_attn_size != -1
            else num_output_frames * self.frame_seq_length
        )
        self._initialize_kv_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device, kv_cache_size_override=kv_cache_size
        )
        self._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        self._set_all_modules_max_attention_size(self.local_attn_size)

        if bank is not None:
            bank.reset()
            bank.telemetry["region_guidance"] = []
            bank.telemetry["background_anchor"] = []
            core.set_entity_bank(bank)
        else:
            core.set_entity_bank(None)

        context_noise = int(getattr(self.args, "context_noise", 0))
        segment_boundaries = [0] + list(switch_frame_indices) + [num_output_frames]
        current_start_frame = 0
        block_cursor = 0
        appearance_reference = None
        appearance_reference_start = 0
        appearance_reference_boxes: List[Any] = []

        try:
            for seg_idx in range(len(text_prompts_list)):
                seg_end_frame = segment_boundaries[seg_idx + 1]
                cond_dict = cond_list[seg_idx]
                prompt_embeds = cond_dict["prompt_embeds"]
                raw_prompt = text_prompts_list[seg_idx][0]
                shot_plan = shot_plans[seg_idx] if (shot_plans is not None and seg_idx < len(shot_plans)) else None

                if seg_idx > 0:
                    self._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)

                switch_mode = "continuous"
                if bank is not None:
                    tok_wrapper = getattr(self.text_encoder, "tokenizer", None)
                    if tok_wrapper is not None:
                        _, mask = tok_wrapper([raw_prompt], return_mask=True, add_special_tokens=True)
                        valid_len = int(mask[0].sum().item())
                    else:
                        valid_len = int(prompt_embeds.shape[1])

                    if seg_idx > 0:
                        bank.note_switch_frame(current_start_frame)
                    switch_mode = bank.begin_segment(
                        segment_idx=seg_idx,
                        raw_prompt=raw_prompt,
                        prompt_embeds=prompt_embeds,
                        valid_len=valid_len,
                        tokenizer_wrapper=tok_wrapper,
                        shot_plan=shot_plan,
                    )

                # Prompt-switch KV policy (unified for both Self-Forcing & LongLive)
                if seg_idx > 0:
                    if bank is not None and switch_mode == "camera_cut" and bank.cfg.enable_adaptive_switch:
                        blk_sink_frames = int(getattr(core.blocks[0].self_attn, "sink_size", bank.cfg.sink_frames))
                        keep_toks = (
                            0 if bank.cfg.flush_sink_on_camera_cut else (blk_sink_frames * self.frame_seq_length)
                        )
                        bridge_toks = int(bank.cfg.switch_bridge_frames) * self.frame_seq_length
                        flush_local_kv_cache(self.kv_cache1, keep_tokens=keep_toks, bridge_tokens=bridge_toks)
                        bank.telemetry["bridge_cut_flushes"] = (
                            int(bank.telemetry.get("bridge_cut_flushes", 0)) + 1
                        )
                    elif self.recache_after_switch and (bank is None or not bank.cfg.disable_recache_after_switch):
                        if (
                            int(self.kv_cache1[0]["local_end_index"].item())
                            >= min(self.local_attn_size, current_start_frame) * self.frame_seq_length
                        ):
                            bridge_snap = None
                            fs_tok = self.frame_seq_length
                            if (
                                bank is not None
                                and bank.cfg.preserve_bridge_on_recache
                                and switch_mode == "continuous"
                            ):
                                le_before = int(self.kv_cache1[0]["local_end_index"].item())
                                if le_before >= fs_tok:
                                    bridge_snap = [
                                        (
                                            c["k"][:, le_before - fs_tok : le_before].clone(),
                                            c["v"][:, le_before - fs_tok : le_before].clone(),
                                        )
                                        for c in self.kv_cache1
                                    ]
                            if bank is not None:
                                bank.probe_active = False
                                bank.capture_clean_pass = False
                                bank.in_recache_pass = True
                            try:
                                self._recache_after_switch(output, current_start_frame, cond_dict)
                            finally:
                                if bank is not None:
                                    bank.in_recache_pass = False
                            if bridge_snap is not None:
                                le_after = int(self.kv_cache1[0]["local_end_index"].item())
                                if le_after >= fs_tok:
                                    for c, (bk, bv) in zip(self.kv_cache1, bridge_snap):
                                        c["k"][:, le_after - fs_tok : le_after].copy_(bk)
                                        c["v"][:, le_after - fs_tok : le_after].copy_(bv)
                                    bank.telemetry["bridge_preserved_recaches"] = (
                                        int(bank.telemetry.get("bridge_preserved_recaches", 0)) + 1
                                    )

                # Optional training-free region guidance & shot background appearance stabilization
                edit_boxes = shot_plan.get("edit_boxes") if shot_plan else None
                reference_mask = None
                reference_frame = None
                if seg_idx > 0 and current_start_frame > 0 and switch_mode == "continuous" and edit_boxes:
                    reference_mask = background_preservation_mask(edit_boxes, height, width, noise.device)
                    reference_frame = output[:, current_start_frame - 1 : current_start_frame].to(noise.device)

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

                    # 4 denoising steps
                    for step_idx, current_timestep in enumerate(self.denoising_step_list):
                        if bank is not None:
                            bank.current_step_idx = step_idx
                            bank.probe_active = step_idx == bank.cfg.probe_step_idx
                            bank.capture_clean_pass = False

                        timestep = (
                            torch.ones([batch_size, cur_num_frames], device=noise.device, dtype=torch.int64)
                            * current_timestep
                        )
                        _, denoised_pred = self.generator(
                            noisy_image_or_video=noisy_input,
                            conditional_dict=cond_dict,
                            timestep=timestep,
                            kv_cache=self.kv_cache1,
                            crossattn_cache=self.crossattn_cache,
                            current_start=current_start_frame * self.frame_seq_length,
                        )
                        if bank is not None and bank.should_tap_reanchor_cross_attn():
                            bank.finalize_zero_lag_reanchor(cur_num_frames)
                        if bank is not None and bank.probe_active:
                            bank.finalize_block_probe(cur_num_frames, block_start_frame=current_start_frame)
                            bank.probe_active = False

                        if step_idx < len(self.denoising_step_list) - 1:
                            next_t = self.denoising_step_list[step_idx + 1]
                            if (
                                bank is not None
                                and bank.should_apply_switch_trust_region()
                                and current_start_frame >= 2
                            ):
                                tr_mask = bank.consume_switch_preservation_mask(
                                    cur_num_frames, height, width, noise.device
                                )
                                if tr_mask is not None:
                                    win_start = max(0, current_start_frame - 3)
                                    prev_win = output[:, win_start:current_start_frame].to(noise.device)
                                    ref_f = output[:, current_start_frame - 1 : current_start_frame].to(noise.device)
                                    denoised_pred, tr_stats = apply_switch_trust_region_projection(
                                        denoised_pred=denoised_pred,
                                        ref_frame=ref_f,
                                        prev_frames_window=prev_win,
                                        preservation_mask=tr_mask,
                                    )
                                    bank.telemetry["switch_trust_region_calls"] = (
                                        int(bank.telemetry.get("switch_trust_region_calls", 0)) + 1
                                    )
                                    bank.telemetry["switch_trust_region_events"].append(
                                        {
                                            "segment": seg_idx,
                                            "step_idx": int(step_idx),
                                            "timestep": int(current_timestep),
                                            "target_latent_frame": int(current_start_frame),
                                            **tr_stats,
                                        }
                                    )
                            if reference_mask is not None and reference_frame is not None:
                                denoised_pred = torch.lerp(
                                    denoised_pred.float(), reference_frame.float(), reference_mask
                                ).to(denoised_pred.dtype)
                                if bank is not None:
                                    bank.telemetry["region_guidance"].append(
                                        {
                                            "segment": seg_idx,
                                            "reference_latent_frame": current_start_frame - 1,
                                            "target_latent_frame": current_start_frame,
                                            "edit_boxes": edit_boxes,
                                            "mean_preservation_weight": float(reference_mask.mean().item()),
                                            "next_timestep": int(next_t),
                                        }
                                    )
                                reference_mask = None

                            pred_flat = denoised_pred.flatten(0, 1)
                            if generator is not None:
                                step_noise = torch.randn(
                                    pred_flat.shape, generator=generator, device="cpu", dtype=pred_flat.dtype
                                ).to(pred_flat.device)
                            else:
                                step_noise = torch.randn_like(pred_flat)
                            noisy_input = self.scheduler.add_noise(
                                pred_flat,
                                step_noise,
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
                            if bank is not None:
                                bank.telemetry["background_anchor"].append(
                                    {
                                        "segment": seg_idx,
                                        "reference_latent_frame": appearance_reference_start,
                                        "target_latent_frame": current_start_frame,
                                    }
                                )

                    output[:, current_start_frame : current_start_frame + cur_num_frames] = denoised_pred.to(
                        output.device
                    )

                    # 5th clean context pass (t = context_noise): capture pre-RoPE K/V & commit rolling KV cache
                    context_timestep = (
                        torch.ones([batch_size, cur_num_frames], device=noise.device, dtype=torch.int64) * context_noise
                    )
                    if bank is not None:
                        bank.probe_active = False
                        bank.capture_clean_pass = True
                    self.generator(
                        noisy_image_or_video=denoised_pred,
                        conditional_dict=cond_dict,
                        timestep=context_timestep,
                        kv_cache=self.kv_cache1,
                        crossattn_cache=self.crossattn_cache,
                        current_start=current_start_frame * self.frame_seq_length,
                    )
                    if bank is not None:
                        bank.capture_clean_pass = False
                        bank.clear_pending_captures()
                        bank.finish_block()

                    current_start_frame += cur_num_frames
                    if bank is not None:
                        local_span = max(1, bank.cfg.local_attn_size - bank.cfg.sink_frames)
                        bank.maybe_activate_intra_segment(max(0, current_start_frame - local_span))

            if bank is not None:
                self.last_telemetry = bank.telemetry
            else:
                self.last_telemetry = None
        finally:
            core.set_entity_bank(None)

        vae_chunk = int(getattr(self.args, "vae_chunk_size", 120))
        video = self.vae.decode_to_pixel(output.to(noise.device), use_cache=False, chunk_size=vae_chunk)
        video = (video * 0.5 + 0.5).clamp(0, 1)
        if return_latents:
            return video, output
        return video
