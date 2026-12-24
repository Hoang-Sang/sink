"""Training-free background reference for a continuous prompt switch."""

import math
from typing import Sequence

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
