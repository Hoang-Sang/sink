"""Training-free background reference and Switch Trust-Region Proximal Projection."""

import math
from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F


def background_preservation_mask(
    edit_boxes: Sequence[Sequence[float]], height: int, width: int, device: torch.device,
) -> torch.Tensor:
    """Rasterize normalized XYXY edit boxes and feather one latent cell outside them."""
    mask = torch.ones(1, 1, height, width, device=device, dtype=torch.float32)
    for box in edit_boxes:
        left, top, right, bottom = box
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError(f"Expected a normalized XYXY edit box, got {box}")
        x0, x1 = math.floor(left * width), math.ceil(right * width)
        y0, y1 = math.floor(top * height), math.ceil(bottom * height)
        mask[..., y0:y1, x0:x1] = 0
    # Keep the requested edit interior completely under the new prompt.
    feathered = mask * F.avg_pool2d(mask, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    return feathered.unsqueeze(1)


def compute_cross_attn_preservation_mask(
    ca_frames: torch.Tensor,
    w_shared_cur: torch.Tensor,
    grid_h: int,
    grid_w: int,
    target_h: int,
    target_w: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Zero-parameter Bayesian cross-attention ratio separating existing content from new prompt objects.

    Uses Pythagorean energy decomposition on each new-prompt token's similarity to the previous prompt:
      - e_exist_w = cos^2(theta_i), e_new_w = 1 - cos^2(theta_i) = sin^2(theta_i)
      - Quiet background patches (E_exist ~ 0, E_new ~ 0) smoothly fall back to the prompt's own
        global continuity prior p_exist = mean(cos^2(theta)):
            W_keep(h, w) = (E_exist(h, w) + p_exist * E_bar) / (E_exist(h, w) + E_new(h, w) + E_bar + eps)
    Returns a feathered `[1, F, 1, target_h, target_w]` tensor in `[0, 1]`.
    """
    ca = F.relu(ca_frames.float())  # [F, grid_h * grid_w, L_cur]
    n_f, fs, l_ca = ca.shape
    l_eff = min(l_ca, int(w_shared_cur.numel()))
    if l_eff <= 0 or fs != grid_h * grid_w:
        return torch.zeros(1, n_f, 1, target_h, target_w, device=ca.device, dtype=torch.float32)

    cos_cur = w_shared_cur[:l_eff].to(device=ca.device, dtype=torch.float32).clamp(0.0, 1.0)
    e_exist_w = cos_cur.square()
    e_new_w = (1.0 - e_exist_w).clamp(0.0, 1.0)
    p_exist = float(e_exist_w.mean().item())

    e_exist = torch.matmul(ca[:, :, :l_eff], e_exist_w)  # [F, fs]
    e_new = torch.matmul(ca[:, :, :l_eff], e_new_w)      # [F, fs]
    e_total = e_exist + e_new
    e_bar = e_total.mean(dim=-1, keepdim=True).clamp_min(eps)

    w_keep = (e_exist + p_exist * e_bar) / (e_total + e_bar + eps)
    w_keep = w_keep.clamp(0.0, 1.0).view(n_f, 1, grid_h, grid_w)
    # Single 3x3 feather on the patch grid for smooth object/background seams
    w_keep = F.avg_pool2d(w_keep, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    if (grid_h, grid_w) != (target_h, target_w):
        w_keep = F.interpolate(w_keep, size=(target_h, target_w), mode="bilinear", align_corners=False)
    return w_keep.clamp(0.0, 1.0).unsqueeze(0)


def apply_switch_trust_region_projection(
    denoised_pred: torch.Tensor,
    ref_frame: torch.Tensor,
    prev_frames_window: torch.Tensor,
    preservation_mask: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Closed-form proximal gradient pull-back onto the self-calibrated pre-switch motion trust region.

    Energy: E(x) = 0.5 * || sqrt(W_keep) * (x - x_ref) ||_2^2, exact gradient = W_keep * (x - x_ref).
    Allowed radius at post-switch frame offset j in {1..F}: r_j = j * delta_normal, where delta_normal
    is measured directly from `prev_frames_window` (`max(local_speed, global_mean_speed)` so naturally
    fast limbs are never frozen while sudden prompt-switch explosion spikes are pulled back smoothly).
    """
    pred_f = denoised_pred.float()  # [B, F, C, H, W]
    ref_f = ref_frame.float().to(device=pred_f.device)  # [B, 1, C, H, W]
    prev_f = prev_frames_window.float().to(device=pred_f.device)  # [B, K, C, H, W], K >= 2
    w_keep = preservation_mask.float().to(device=pred_f.device).clamp(0.0, 1.0)  # [1|B, F, 1, H, W]

    if prev_f.shape[1] >= 2:
        step_norms = (prev_f[:, 1:] - prev_f[:, :-1]).norm(dim=2, keepdim=True)  # [B, K-1, 1, H, W]
        local_speed = step_norms.mean(dim=1, keepdim=True)                       # [B, 1, 1, H, W]
        global_speed = step_norms.mean(dim=(1, 3, 4), keepdim=True)              # [B, 1, 1, 1, 1]
        delta_normal = torch.maximum(local_speed, global_speed).clamp_min(1e-4)
    else:
        delta_normal = torch.full((pred_f.shape[0], 1, 1, 1, 1), 1.0, device=pred_f.device, dtype=torch.float32)

    num_f = int(pred_f.shape[1])
    frame_scale = torch.arange(1, num_f + 1, device=pred_f.device, dtype=torch.float32).view(1, num_f, 1, 1, 1)
    radius = frame_scale * delta_normal  # [B, F, 1, H, W]

    diff = pred_f - ref_f
    delta_pred = diff.norm(dim=2, keepdim=True)  # [B, F, 1, H, W]
    excess_frac = (1.0 - radius / delta_pred.clamp_min(eps)).clamp(0.0, 1.0)
    alpha = w_keep * excess_frac
    projected = pred_f - alpha * diff

    stats = {
        "delta_normal_mean": round(float(delta_normal.mean().item()), 4),
        "mean_w_keep": round(float(w_keep.mean().item()), 4),
        "mean_alpha": round(float(alpha.mean().item()), 4),
        "clamped_frac": round(float((excess_frac > 0.0).float().mean().item()), 4),
        "max_excess_ratio": round(float((delta_pred / radius.clamp_min(eps)).max().item()), 4),
    }
    return projected.to(denoised_pred.dtype), stats


def _background_moments(latents: torch.Tensor, mask: torch.Tensor):
    mass = mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1)
    mean = (latents * mask).sum(dim=(-2, -1), keepdim=True) / mass
    variance = ((latents - mean).square() * mask).sum(dim=(-2, -1), keepdim=True) / mass
    return mean, variance.sqrt()


def background_anchor_statistics(reference: torch.Tensor, mask: torch.Tensor):
    """Measure the per-channel appearance range over the first clean block of a shot."""
    mean, std = _background_moments(reference.float(), mask)
    return mean.amin(dim=1, keepdim=True), mean.amax(dim=1, keepdim=True), std.amax(dim=1, keepdim=True)


def stabilize_background_appearance(prediction: torch.Tensor, mask: torch.Tensor, statistics) -> torch.Tensor:
    """Limit background latent drift with channelwise statistics from the shot anchor."""
    lower_mean, upper_mean, upper_std = statistics
    clean = prediction.float()
    mean, std = _background_moments(clean, mask)
    center = mean.clamp(min=lower_mean, max=upper_mean)
    epsilon = torch.finfo(clean.dtype).eps
    scale = (upper_std / std.clamp_min(epsilon)).clamp(max=1)
    scale = torch.where(std > epsilon, scale, 1.0)
    centered = (clean - mean) * scale + center
    corrected = torch.lerp(clean, centered, mask)
    return corrected.to(prediction.dtype)
