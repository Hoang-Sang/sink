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


def compute_spatial_box(
    spatial_idx: torch.Tensor,
    grid_h: int = 30,
    grid_w: int = 52,
    trim_q: float = 0.0,
) -> tuple[int, int, int, int]:
    """Compute `(y1, x1, y2, x2)` patch-grid bounding box (inclusive) for `spatial_idx`.

    When `trim_q > 0` (e.g. `0.10` for auto-tracked boxes) and enough patches exist,
    trims outlier cross-attention patches using `[trim_q, 1 - trim_q]` quantiles.
    """
    if spatial_idx.numel() == 0:
        return (0, 0, grid_h - 1, grid_w - 1)
    s = spatial_idx.long()
    h = (s // grid_w).clamp(0, grid_h - 1)
    w = (s % grid_w).clamp(0, grid_w - 1)
    if trim_q > 0.0 and int(s.numel()) >= 10:
        q_lo = float(max(0.0, min(0.45, trim_q)))
        q_hi = 1.0 - q_lo
        hf = h.float()
        wf = w.float()
        y1 = int(round(float(torch.quantile(hf, q_lo).item())))
        y2 = int(round(float(torch.quantile(hf, q_hi).item())))
        x1 = int(round(float(torch.quantile(wf, q_lo).item())))
        x2 = int(round(float(torch.quantile(wf, q_hi).item())))
        y1 = max(0, min(grid_h - 1, y1))
        y2 = max(y1, min(grid_h - 1, y2))
        x1 = max(0, min(grid_w - 1, x1))
        x2 = max(x1, min(grid_w - 1, x2))
        return (y1, x1, y2, x2)
    return (
        int(h.min().item()),
        int(w.min().item()),
        int(h.max().item()),
        int(w.max().item()),
    )


def remap_spatial_indices(
    spatial_idx: torch.Tensor,
    src_box: tuple[int, int, int, int],
    tgt_box: tuple[int, int, int, int],
    grid_h: int = 30,
    grid_w: int = 52,
    mirror_x: bool = False,
) -> torch.Tensor:
    """Linearly remap 2D patch coordinates from `src_box` to `tgt_box` (with optional horizontal flip).

    Both `src_box` and `tgt_box` are `(y1, x1, y2, x2)` inclusive patch coordinates on `[0..grid_h-1] x [0..grid_w-1]`.
    """
    if spatial_idx.numel() == 0:
        return spatial_idx.long()

    sy1, sx1, sy2, sx2 = src_box
    ty1, tx1, ty2, tx2 = tgt_box

    ty1 = max(0, min(grid_h - 1, int(ty1)))
    ty2 = max(ty1, min(grid_h - 1, int(ty2)))
    tx1 = max(0, min(grid_w - 1, int(tx1)))
    tx2 = max(tx1, min(grid_w - 1, int(tx2)))

    s = spatial_idx.long()
    h = (s // grid_w).clamp(0, grid_h - 1).float()
    w = (s % grid_w).clamp(0, grid_w - 1).float()

    if mirror_x:
        w = float(sx1 + sx2) - w

    src_h_span = float(max(1, sy2 - sy1))
    src_w_span = float(max(1, sx2 - sx1))
    h_norm = ((h - float(sy1)) / src_h_span).clamp(0.0, 1.0)
    w_norm = ((w - float(sx1)) / src_w_span).clamp(0.0, 1.0)

    h_new = torch.round(float(ty1) + h_norm * float(ty2 - ty1)).long().clamp(0, grid_h - 1)
    w_new = torch.round(float(tx1) + w_norm * float(tx2 - tx1)).long().clamp(0, grid_w - 1)
    return h_new * grid_w + w_new


def translate_spatial_indices(
    spatial_idx: torch.Tensor,
    src_box: tuple[int, int, int, int],
    tgt_box: tuple[int, int, int, int],
    grid_h: int = 30,
    grid_w: int = 52,
    mirror_x: bool = False,
) -> torch.Tensor:
    """Aspect-preserving centroid translation from `src_box` to `tgt_box` (prevents face/body stretching)."""
    if spatial_idx.numel() == 0:
        return spatial_idx.long()

    sy1, sx1, sy2, sx2 = src_box
    ty1, tx1, ty2, tx2 = tgt_box
    dy = int(round(0.5 * (ty1 + ty2) - 0.5 * (sy1 + sy2)))
    dx = int(round(0.5 * (tx1 + tx2) - 0.5 * (sx1 + sx2)))

    s = spatial_idx.long()
    h = (s // grid_w).clamp(0, grid_h - 1)
    w = (s % grid_w).clamp(0, grid_w - 1)
    if mirror_x:
        w = (sx1 + sx2) - w
    h_new = (h + dy).clamp(0, grid_h - 1)
    w_new = (w + dx).clamp(0, grid_w - 1)
    return h_new * grid_w + w_new


def similarity_remap_spatial_indices(
    spatial_idx: torch.Tensor,
    src_box: tuple[int, int, int, int],
    tgt_box: tuple[int, int, int, int],
    grid_h: int = 30,
    grid_w: int = 52,
    mirror_x: bool = False,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
) -> torch.Tensor:
    """Aspect-preserving isotropic similarity transform `(cy, cx, s_iso)` from `src_box` to `tgt_box`.

    Uses a single uniform scalar scale `s_iso = sqrt(area(tgt_box) / area(src_box))` clamped to
    `[min_scale, max_scale]` so distant objects shrink naturally with perspective and close objects
    grow naturally while preserving 100% exact aspect ratio (zero face/body stretching).
    """
    if spatial_idx.numel() == 0:
        return spatial_idx.long()

    sy1, sx1, sy2, sx2 = src_box
    ty1, tx1, ty2, tx2 = tgt_box
    src_cy = 0.5 * float(sy1 + sy2)
    src_cx = 0.5 * float(sx1 + sx2)
    tgt_cy = 0.5 * float(ty1 + ty2)
    tgt_cx = 0.5 * float(tx1 + tx2)

    src_h = float(max(1, sy2 - sy1 + 1))
    src_w = float(max(1, sx2 - sx1 + 1))
    tgt_h = float(max(1, ty2 - ty1 + 1))
    tgt_w = float(max(1, tx2 - tx1 + 1))
    s_iso = ((tgt_h * tgt_w) / max(1.0, src_h * src_w)) ** 0.5
    s_iso = max(float(min_scale), min(float(max_scale), s_iso))

    s = spatial_idx.long()
    h = (s // grid_w).clamp(0, grid_h - 1).float()
    w = (s % grid_w).clamp(0, grid_w - 1).float()
    if mirror_x:
        w = float(sx1 + sx2) - w

    h_new = torch.round(tgt_cy + s_iso * (h - src_cy)).long().clamp(0, grid_h - 1)
    w_new = torch.round(tgt_cx + s_iso * (w - src_cx)).long().clamp(0, grid_w - 1)
    return h_new * grid_w + w_new


def build_region_gated_attn_mask(
    gen_frame: int,
    n_sink: int,
    n_ent: int,
    n_local: int,
    ent_slices: list[tuple[int, int, tuple[int, int, int, int] | None]],
    grid_h: int = 30,
    grid_w: int = 52,
    dilate: int = 2,
    mask_background_from_entities: bool = True,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build boolean SDPA mask `[1, 1, gen_frame * grid_h * grid_w, n_sink + n_ent + n_local]`.

    In PyTorch `scaled_dot_product_attention`, `True` means attend and `False` means mask out.
    - All queries attend to `K_sink` and `K_local` (`True`).
    - For each entity slice `(s0, s1, box)`:
      - If `box is None`: all queries may attend to `[n_sink + s0 : n_sink + s1]`.
      - If `box` is `(y1, x1, y2, x2)`: queries inside the dilated box attend to this entity's keys;
        queries outside are masked (`False`) when `mask_background_from_entities` is True or when
        they fall inside another entity's box.
    - Overlapping dilated boxes naturally allow queries in the overlap to attend to both entities.
    """
    fs = grid_h * grid_w
    l_q = gen_frame * fs
    l_k = n_sink + n_ent + n_local
    mask = torch.ones((1, 1, l_q, l_k), dtype=torch.bool, device=device)
    if n_ent <= 0 or not ent_slices:
        return mask

    # Precompute 2D grid coordinates for 1 frame: [fs]
    lin = torch.arange(fs, device=device, dtype=torch.long)
    qh = lin // grid_w
    qw = lin % grid_w

    # Track union of all boxed entity regions (for background masking)
    any_box = any(box is not None for _, _, box in ent_slices)
    if not any_box:
        return mask

    # Initially block entity columns for queries, then selectively open per entity
    ent_block_frame = torch.zeros((fs, n_ent), dtype=torch.bool, device=device)
    in_any_entity_box = torch.zeros((fs,), dtype=torch.bool, device=device)

    for s0, s1, box in ent_slices:
        if s1 <= s0:
            continue
        if box is None:
            ent_block_frame[:, s0:s1] = True
            continue
        y1, x1, y2, x2 = box
        dy1 = max(0, int(y1) - dilate)
        dx1 = max(0, int(x1) - dilate)
        dy2 = min(grid_h - 1, int(y2) + dilate)
        dx2 = min(grid_w - 1, int(x2) + dilate)
        inside = (qh >= dy1) & (qh <= dy2) & (qw >= dx1) & (qw <= dx2)
        in_any_entity_box |= inside
        ent_block_frame[inside, s0:s1] = True

    if not mask_background_from_entities:
        bg = ~in_any_entity_box
        ent_block_frame[bg, :] = True

    # Repeat across gen_frame frames in the block
    ent_block_full = ent_block_frame.unsqueeze(0).expand(gen_frame, fs, n_ent).reshape(l_q, n_ent)
    mask[0, 0, :, n_sink : n_sink + n_ent] = ent_block_full
    return mask


def build_soft_contour_ent_log_bias(
    gen_frame: int,
    n_ent: int,
    ent_contour_slices: list[
        tuple[int, int, torch.Tensor | None, tuple[int, int, int, int] | None]
    ],
    grid_h: int = 30,
    grid_w: int = 52,
    eps: float = 1e-4,
    peak_normalize: bool = False,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build parameter-free entity-only soft contour ownership log-bias `[1, 1, gen_frame * fs, n_ent]`.

    Each active entity slice `(s0, s1, contour_map, fallback_box)` contributes either a per-frame
    `[gen_frame, fs]` or single-frame `[fs]` continuous confidence map `c_e(f, p) in [0, 1]`
    (directly from zero-lag Looped-GRN cross-attention, or a box indicator when an explicit manual
    `shot_plan` box is supplied). Background residual is `c_bg(f, p) = max(0, 1 - max_e c_e(f, p))`,
    giving exclusive normalized ownership per frame:
        `w_e(f, p) = c_e(f, p) / (c_bg(f, p) + sum_{e'} c_{e'}(f, p) + 1e-6)`
    and additive log-weight `log(clamp(w_e(f, p), min=eps))`.
    Zero dilation knobs, zero bounding-box leak, and ~30x smaller than a full-KV attention mask.
    """
    fs = grid_h * grid_w
    l_q = gen_frame * fs
    if n_ent <= 0 or not ent_contour_slices:
        return torch.zeros((1, 1, l_q, n_ent), dtype=torch.float32, device=device)

    lin = torch.arange(fs, device=device, dtype=torch.long)
    qh = lin // grid_w
    qw = lin % grid_w

    ent_maps: list[tuple[int, int, torch.Tensor]] = []
    any_spatial = False
    for s0, s1, c_map, box in ent_contour_slices:
        if s1 <= s0:
            continue
        if c_map is not None and c_map.ndim == 2 and tuple(c_map.shape) == (gen_frame, fs):
            cm = c_map.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
            if peak_normalize:
                peak = cm.amax(dim=-1, keepdim=True)
                cm = torch.where(peak > 1e-6, cm / peak.clamp_min(1e-6), cm)
            any_spatial = True
        elif c_map is not None and int(c_map.numel()) == fs:
            cm = c_map.to(device=device, dtype=torch.float32).clamp(0.0, 1.0).reshape(1, fs).expand(gen_frame, fs)
            if peak_normalize:
                peak = cm.amax(dim=-1, keepdim=True)
                cm = torch.where(peak > 1e-6, cm / peak.clamp_min(1e-6), cm)
            any_spatial = True
        elif box is not None:
            y1, x1, y2, x2 = box
            inside = (qh >= int(y1)) & (qh <= int(y2)) & (qw >= int(x1)) & (qw <= int(x2))
            cm = inside.float().reshape(1, fs).expand(gen_frame, fs)
            any_spatial = True
        else:
            cm = torch.ones((gen_frame, fs), dtype=torch.float32, device=device)
        ent_maps.append((s0, s1, cm))

    if not any_spatial or not ent_maps:
        return torch.zeros((1, 1, l_q, n_ent), dtype=torch.float32, device=device)

    stacked = torch.stack([m for _, _, m in ent_maps], dim=0)  # [K, gen_frame, fs]
    max_ent = stacked.amax(dim=0)                              # [gen_frame, fs]
    c_bg = (1.0 - max_ent).clamp_min(0.0)                      # [gen_frame, fs]
    denom = (c_bg + stacked.sum(dim=0)).clamp_min(1e-6)        # [gen_frame, fs]

    log_bias_f = torch.zeros((gen_frame, fs, n_ent), dtype=torch.float32, device=device)
    for s0, s1, cm in ent_maps:
        w_e = (cm / denom).clamp(min=eps, max=1.0)
        log_bias_f[:, :, s0:s1] = torch.log(w_e).unsqueeze(-1)

    return log_bias_f.reshape(1, 1, l_q, n_ent).contiguous()
