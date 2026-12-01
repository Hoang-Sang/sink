"""Vectorized per-token 3D-RoPE for ragged entity tokens and trimmed rolling caches."""

import torch


def apply_ragged_3d_rope(
    x: torch.Tensor,
    temporal_indices: torch.Tensor,
    spatial_indices: torch.Tensor,
    freqs: torch.Tensor,
    grid_w: int = 52,
) -> torch.Tensor:
    """Apply Wan2.1 3D-RoPE per token without assuming frame-aligned contiguous reshaping.

    Matches `Anchor-Forcing/wan/modules/causal_model.py::causal_rope_apply` in float64
    complex arithmetic while allowing arbitrary ragged `(t, spatial_idx)` coordinates.

    Args:
        x: Tensor of shape `[B, L, num_heads, head_dim]`.
        temporal_indices: 1D LongTensor of shape `[L]` with temporal frame coordinates.
        spatial_indices: 1D LongTensor of shape `[L]` with spatial coordinates in `[0, H*W - 1]`.
        freqs: Complex RoPE frequency table of shape `[max_seq_len, head_dim // 2]`.
        grid_w: Spatial latent width (52 for 60x104 latents with 2x2 patchify).
    """
    b, seq_len, n_heads, head_dim = x.shape
    if seq_len == 0:
        return x

    c = head_dim // 2
    t_dim = c - 2 * (c // 3)
    h_dim = c // 3
    w_dim = c // 3
    freq_t, freq_h, freq_w = freqs.split([t_dim, h_dim, w_dim], dim=1)

    t_idx = temporal_indices.to(device=freqs.device, dtype=torch.long).clamp(0, freq_t.shape[0] - 1)
    s_idx = spatial_indices.to(device=freqs.device, dtype=torch.long)
    h_idx = (s_idx // grid_w).clamp(0, freq_h.shape[0] - 1)
    w_idx = (s_idx % grid_w).clamp(0, freq_w.shape[0] - 1)

    # Shape: [1, L, 1, c]
    freqs_tok = torch.cat(
        [freq_t[t_idx], freq_h[h_idx], freq_w[w_idx]],
        dim=-1,
    ).view(1, seq_len, 1, c)

    x_complex = torch.view_as_complex(
        x.to(torch.float64).reshape(b, seq_len, n_heads, c, 2)
    )
    rotated = torch.view_as_real(x_complex * freqs_tok).flatten(3)
    return rotated.type_as(x)


def make_contiguous_frame_rope_indices(
    num_frames: int,
    start_frame: int,
    frame_seqlen: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate `(temporal_indices, spatial_indices)` for full contiguous latent frames."""
    total = num_frames * frame_seqlen
    if total <= 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty
    lin = torch.arange(total, device=device, dtype=torch.long)
    return start_frame + (lin // frame_seqlen), lin % frame_seqlen


def make_trimmed_local_rope_indices(
    num_tokens: int,
    end_frame_exclusive: int,
    frame_seqlen: int,
    device: torch.device,
    min_temporal_frame: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate exact `(t, spatial)` RoPE coordinates for the newest `num_tokens` of `K_local`.

    Because `K_local` is trimmed from the oldest side to make room for `K_entity^act`,
    the remaining tokens always terminate cleanly at `end_frame_exclusive * frame_seqlen`.
    Even if a fractional oldest frame remains, every token gets its true `(t, h, w)`.
    """
    if num_tokens <= 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty
    end_pos = end_frame_exclusive * frame_seqlen
    start_pos = end_pos - num_tokens
    lin = torch.arange(start_pos, end_pos, device=device, dtype=torch.long)
    t_idx = (lin // frame_seqlen).clamp(min=min_temporal_frame)
    s_idx = lin % frame_seqlen
    return t_idx, s_idx
