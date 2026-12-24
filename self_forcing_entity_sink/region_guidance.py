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
