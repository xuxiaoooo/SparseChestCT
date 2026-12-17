"""Crop selection before encoding, including selective frame access."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .sampling import _integer, plan
from .scoring import DSDLinear


@dataclass(frozen=True)
class Estimate:
    logit: float
    quotas: tuple[int, ...]
    frames_read: int

    @property
    def crops_scored(self) -> int:
        return sum(self.quotas)


def mask_frames(frames: np.ndarray) -> np.ndarray:
    """Apply the study mask to pre-windowed 384 × 384 grayscale arrays in [0,1]."""
    x = np.asarray(frames)
    if x.ndim != 3 or x.shape[1:] != (384, 384) or not len(x):
        raise ValueError("expected an array of shape (frames, 384, 384)")
    if x.dtype.kind not in "fiu" or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("expected grayscale intensities scaled to [0,1]")
    y, x_coord = np.ogrid[:384, :384]
    disk = (y - 191.5) ** 2 + (x_coord - 191.5) ** 2 <= 160**2
    return x.astype(np.float32, copy=False) * disk


def crop_grid(frames: np.ndarray) -> np.ndarray:
    """Return a view with shape (frames, 3, 3, crop height, crop width)."""
    x = np.asarray(frames)
    if x.ndim != 3 or not x.size or x.shape[1] % 3 or x.shape[2] % 3:
        raise ValueError("frame height and width must be positive multiples of three")
    t, h, w = x.shape
    return x.reshape(t, 3, h // 3, 3, w // 3).transpose(0, 1, 3, 2, 4)


def estimate(
    length: int,
    read_frames: Callable[[np.ndarray], np.ndarray],
    encode: Callable[[np.ndarray], np.ndarray],
    model: DSDLinear,
    coefficients: np.ndarray,
    rng: np.random.Generator,
    *,
    budget: int = 128,
    design: str = "systematic",
    batch_size: int = 128,
) -> Estimate:
    """Estimate the complete image logit from selected crops.

    read_frames receives sorted unique indices into the retained sequence.
    It must return preprocessed grayscale frames in the requested order.
    encode maps a batch of crops (N,H,W) to frozen embeddings (N,D).
    Preprocessing and scoring must be independent of other selected crops.
    """
    batch_size = _integer(batch_size, 1, "batch_size")
    quotas, frames, cells, weights = plan(length, budget, coefficients, rng, design=design)
    selected, inverse = np.unique(frames, return_inverse=True)
    grid = crop_grid(read_frames(selected))
    if len(grid) != len(selected):
        raise ValueError("reader must return one frame per requested index")
    values = np.empty(len(cells))
    for start in range(0, len(cells), batch_size):
        batch = slice(start, start + batch_size)
        crops = grid[inverse[batch], cells[batch] // 3, cells[batch] % 3]
        scores = model.crop_values(encode(crops))
        if scores.shape != (len(crops),):
            raise ValueError("encoder must return one feature row per crop")
        values[batch] = scores
    return Estimate(
        logit=model.intercept + float(weights @ values),
        quotas=tuple(int(q) for q in quotas),
        frames_read=len(selected),
    )
