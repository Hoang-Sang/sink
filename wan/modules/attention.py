# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import math
import warnings

import torch
import torch.nn.functional as F

try:
    import flash_attn_interface

    def is_hopper_gpu():
        if not torch.cuda.is_available():
            return False
        device_name = torch.cuda.get_device_name(0).lower()
        return "h100" in device_name or "hopper" in device_name

    FLASH_ATTN_3_AVAILABLE = is_hopper_gpu() and hasattr(flash_attn_interface, "flash_attn_varlen_func")
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn

    FLASH_ATTN_2_AVAILABLE = hasattr(flash_attn, "flash_attn_varlen_func")
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

__all__ = [
    "flash_attention",
    "attention",
    "compute_head_logit_std",
    "split_lse_attention",
]


def _sdpa_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    dtype=None,
):
    """Dtype-safe PyTorch SDPA fallback (works cleanly on BF16, FP16/T4, and CPU FP32)."""
    if q_lens is not None or k_lens is not None:
        warnings.warn(
            "Padding mask is disabled when using scaled_dot_product_attention."
        )
    target_dtype = q.dtype if q.dtype in (torch.float16, torch.bfloat16, torch.float32) else (dtype or torch.float16)
    q_in = q.transpose(1, 2).to(target_dtype)
    k_in = k.transpose(1, 2).to(target_dtype)
    v_in = v.transpose(1, 2).to(target_dtype)
    if q_scale is not None:
        q_in = q_in * q_scale
    out = F.scaled_dot_product_attention(
        q_in,
        k_in,
        v_in,
        attn_mask=None,
        is_causal=causal,
        dropout_p=dropout_p,
        scale=softmax_scale,
    )
    return out.transpose(1, 2).contiguous().to(q.dtype)


def flash_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    """FlashAttention wrapper with automatic SDPA fallback when FlashAttention or CUDA is absent."""
    if q.device.type != "cuda" or not (FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE):
        return _sdpa_attention(
            q=q,
            k=k,
            v=v,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            dtype=dtype,
        )

    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes
    assert q.size(-1) <= 256

    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    if q_lens is None:
        q = half(q.flatten(0, 1))
        q_lens = torch.tensor([lq] * b, dtype=torch.int32, device=q.device)
    else:
        q = half(torch.cat([u[:v] for u, v in zip(q, q_lens)]))

    if k_lens is None:
        k = half(k.flatten(0, 1))
        v = half(v.flatten(0, 1))
        k_lens = torch.tensor([lk] * b, dtype=torch.int32, device=q.device)
    else:
        k = half(torch.cat([u[:v] for u, v in zip(k, k_lens)]))
        v = half(torch.cat([u[:v] for u, v in zip(v, k_lens)]))

    q = q.to(v.dtype)
    k = k.to(v.dtype)
    if q_scale is not None:
        q = q * q_scale

    if version is not None and version == 3 and not FLASH_ATTN_3_AVAILABLE:
        warnings.warn("Flash attention 3 is not available, falling back to Flash attention 2.")

    if (version is None or version == 3) and FLASH_ATTN_3_AVAILABLE:
        x = flash_attn_interface.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(0, dtype=torch.int32),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(0, dtype=torch.int32),
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic,
        )[0].unflatten(0, (b, lq))
    else:
        x = flash_attn.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(0, dtype=torch.int32),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(0, dtype=torch.int32),
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
        ).unflatten(0, (b, lq))

    return x.type(out_dtype)


def attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    fa_version=None,
):
    if q.device.type == "cuda" and (FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE):
        return flash_attention(
            q=q,
            k=k,
            v=v,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
            dtype=dtype,
            version=fa_version,
        )
    return _sdpa_attention(
        q=q,
        k=k,
        v=v,
        q_lens=q_lens,
        k_lens=k_lens,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        q_scale=q_scale,
        causal=causal,
        dtype=dtype,
    )


def compute_head_logit_std(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Exact algebraic per-head std of `Q K^T / sqrt(d)` in O((L_q + L_k) * d^2) without L_q x L_k materialization.

    Args:
        q: `[B, L_q, H, D]`
        k: `[B, L_k, H, D]`

    Returns:
        `sigma`: `[B, H, 1, 1]` float32 per-head standard deviation of pre-softmax attention logits.
    """
    b, l_q, h, d = q.shape
    l_k = k.shape[1]
    q_f = q.transpose(1, 2).float()  # [B, H, L_q, D]
    k_f = k.transpose(1, 2).float()  # [B, H, L_k, D]
    q_mean = q_f.mean(dim=2)         # [B, H, D]
    k_mean = k_f.mean(dim=2)         # [B, H, D]
    e_dot = (q_mean * k_mean).sum(dim=-1)  # [B, H]
    q_cov = torch.matmul(q_f.transpose(-2, -1), q_f) / float(max(1, l_q))  # [B, H, D, D]
    k_cov = torch.matmul(k_f.transpose(-2, -1), k_f) / float(max(1, l_k))  # [B, H, D, D]
    e_dot2 = (q_cov * k_cov).sum(dim=(-2, -1))  # [B, H]
    var = ((e_dot2 - e_dot.square()) / float(max(1, d))).clamp_min(1e-6)
    return var.sqrt().view(b, h, 1, 1)


def _base_attention_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run unmasked FlashAttention (or efficient/tiled fallback) returning `(out [B,H,L_q,D], lse [B,H,L_q])`."""
    b, l_q, h, d = q.shape
    half_dtypes = (torch.float16, torch.bfloat16)

    if q.device.type == "cuda" and q.dtype in half_dtypes:
        k_cast = k.to(q.dtype)
        v_cast = v.to(q.dtype)
        if FLASH_ATTN_3_AVAILABLE and hasattr(flash_attn_interface, "flash_attn_func"):
            res = flash_attn_interface.flash_attn_func(
                q.contiguous(), k_cast.contiguous(), v_cast.contiguous(), softmax_scale=softmax_scale, causal=False
            )
            out_fa, lse_fa = res[0], res[1]
            return out_fa.transpose(1, 2).float(), lse_fa.reshape(b, h, -1)[:, :, :l_q].float()
        if FLASH_ATTN_2_AVAILABLE and hasattr(flash_attn, "flash_attn_func"):
            out_fa, lse_fa, _ = flash_attn.flash_attn_func(
                q.contiguous(),
                k_cast.contiguous(),
                v_cast.contiguous(),
                dropout_p=0.0,
                softmax_scale=softmax_scale,
                causal=False,
                return_attn_probs=True,
            )
            return out_fa.transpose(1, 2).float(), lse_fa.reshape(b, h, -1)[:, :, :l_q].float()

        q_bhld = q.transpose(1, 2).contiguous()
        k_bhld = k_cast.transpose(1, 2).contiguous()
        v_bhld = v_cast.transpose(1, 2).contiguous()
        major_cap = torch.cuda.get_device_capability(q.device)[0]
        if major_cap >= 8 and d <= 256:
            res = torch.ops.aten._scaled_dot_product_flash_attention(
                q_bhld, k_bhld, v_bhld, 0.0, False, False, scale=softmax_scale
            )
            return res[0].float(), res[1][:, :, :l_q].float()
        res = torch.ops.aten._scaled_dot_product_efficient_attention(
            q_bhld, k_bhld, v_bhld, None, True, 0.0, False, scale=softmax_scale
        )
        return res[0].float(), res[1][:, :, :l_q].float()

    # Exact float32 tiled fallback (CPU unit tests or FP32 tensors)
    q_bhld = q.transpose(1, 2).float()
    k_bhld = k.transpose(1, 2).float()
    v_bhld = v.transpose(1, 2).float()
    scores = torch.matmul(q_bhld, k_bhld.transpose(-2, -1)) * softmax_scale
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, v_bhld)
    return out, lse


def split_lse_attention(
    q: torch.Tensor,
    k_base: torch.Tensor,
    v_base: torch.Tensor,
    k_ent: torch.Tensor,
    v_ent: torch.Tensor,
    ent_log_bias: torch.Tensor | None = None,
    tile_q: int = 1560,
) -> torch.Tensor:
    """Exact Online-Softmax (LSE) split attention: unmasked FlashAttn on `K_base` + contour-gated `K_ent`.

    Mathematically identical to full `SDPA(Q, [K_base; K_ent], [V_base; V_ent], [0; ent_log_bias])`
    while keeping `K_base` (`~97%` of KV) in pure FlashAttention-2 and tiling the tiny `K_ent` slice
    (`~3%` of KV) for minimal peak VRAM and zero NaNs even on fully masked (`-inf`) query rows.

    Args:
        q: `[B, L_q, H, D]`
        k_base, v_base: `[B, L_base, H, D]` (unmasked `K_sink + K_local`)
        k_ent, v_ent: `[B, L_ent, H, D]` (active entity bank `K_entity^act`)
        ent_log_bias: Optional `[1, 1, L_q, L_ent]` additive float bias (`log(w_e(p))` or `-inf`).
        tile_q: Query tile size (default `1560` = 1 latent frame).

    Returns:
        `out`: `[B, L_q, H, D]` in `q.dtype`.
    """
    if k_ent.shape[1] == 0:
        return attention(q, k_base, v_base)

    b, l_q, h, d = q.shape
    scale = 1.0 / math.sqrt(float(d))
    out_base, lse_base = _base_attention_with_lse(q, k_base, v_base, softmax_scale=scale)

    q_bhld = q.transpose(1, 2)
    ke_bhld = k_ent.transpose(1, 2).to(q.dtype)
    ve_bhld = v_ent.transpose(1, 2).to(q.dtype)
    out_merged = torch.empty((b, h, l_q, d), device=q.device, dtype=torch.float32)

    step_q = max(1, int(tile_q))
    for q0 in range(0, l_q, step_q):
        q1 = min(l_q, q0 + step_q)
        qt = q_bhld[:, :, q0:q1]
        # Matmul in model dtype (BF16/FP16 on CUDA) then promote logits to FP32 for exact LSE
        logits_e = torch.matmul(qt, ke_bhld.transpose(-2, -1)).float() * scale
        if ent_log_bias is not None:
            logits_e = logits_e + ent_log_bias[:, :, q0:q1, :].float()

        max_e = logits_e.amax(dim=-1)  # [B, H, tile]
        valid_row = torch.isfinite(max_e)
        safe_max = torch.where(valid_row, max_e, torch.zeros_like(max_e))
        exp_e = torch.where(
            valid_row.unsqueeze(-1),
            torch.exp((logits_e - safe_max.unsqueeze(-1)).clamp(max=0.0)),
            torch.zeros_like(logits_e),
        )
        sum_e = exp_e.sum(dim=-1)  # [B, H, tile]
        lse_e = torch.where(
            valid_row & (sum_e > 0.0),
            safe_max + torch.log(sum_e.clamp_min(1e-30)),
            torch.full_like(max_e, float("-inf")),
        )
        probs_e = exp_e / sum_e.clamp_min(1e-30).unsqueeze(-1)
        out_e = torch.matmul(probs_e.to(ve_bhld.dtype), ve_bhld).float()

        lse_b = lse_base[:, :, q0:q1]
        out_b = out_base[:, :, q0:q1]
        m = torch.maximum(lse_b, lse_e)
        w_b = torch.exp(lse_b - m)
        w_e = torch.where(torch.isfinite(lse_e), torch.exp(lse_e - m), torch.zeros_like(w_b))
        denom = (w_b + w_e).clamp_min(1e-30).unsqueeze(-1)
        out_merged[:, :, q0:q1] = (w_b.unsqueeze(-1) * out_b + w_e.unsqueeze(-1) * out_e) / denom

    return out_merged.transpose(1, 2).contiguous().to(q.dtype)
