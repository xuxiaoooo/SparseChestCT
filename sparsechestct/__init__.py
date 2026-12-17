"""Spatial sampling for sparse inference in chest CT."""

from .chain import variances
from .inference import Estimate, crop_grid, estimate, mask_frames
from .sampling import (
    allocate,
    moments,
    neyman_coefficients,
    order_aware_coefficients,
    plan,
)
from .scoring import DSDLinear, embedding_stats, fused_probability, gate_loss

__all__ = [
    "DSDLinear", "Estimate", "allocate", "crop_grid", "embedding_stats", "estimate",
    "fused_probability", "gate_loss", "mask_frames", "moments", "neyman_coefficients",
    "order_aware_coefficients", "plan", "variances",
]
