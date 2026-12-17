"""DSD-Linear scoring on frozen crop embeddings and clinical logit fusion."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike


def _finite(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return array.astype(np.float64, copy=False)


def _matrix(values: ArrayLike, name: str) -> np.ndarray:
    array = _finite(values, name)
    if array.ndim != 2 or not array.size:
        raise ValueError(f"{name} must be a nonempty matrix")
    return array


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -x))


def embedding_stats(examinations: Iterable[ArrayLike]) -> tuple[np.ndarray, np.ndarray]:
    """Calculate one head's scaling constants from its training examinations.

    Each examination supplies a (crops, features) matrix and contributes one
    row, regardless of the number of crops. The feature scale is the
    sample standard deviation across these rows, floored at 1e-4.
    """
    rows = [_matrix(x, "features").mean(axis=0) for x in examinations]
    if len(rows) < 2:
        raise ValueError("at least two training examinations are required")
    means = np.stack(rows)
    scale = np.maximum(means.std(axis=0, ddof=1), 1e-4)
    return means.mean(axis=0), scale


class DSDLinear:
    """A fitted ensemble of independent gated crop scorers.

    The training mean, scale and both weights have shape (heads, features).
    Each bias and the intercepts have shape (heads,). A single head still
    requires a leading dimension of one. Inputs are raw frozen embeddings.
    """

    def __init__(
        self,
        mean: ArrayLike,
        scale: ArrayLike,
        gate_weight: ArrayLike,
        gate_bias: ArrayLike,
        response_weight: ArrayLike,
        response_bias: ArrayLike,
        intercepts: ArrayLike,
    ) -> None:
        center = _matrix(mean, "mean")
        n_heads, self.n_features = center.shape

        def parameter(values, name, shape):
            array = _finite(values, name)
            if array.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            return array

        sd = parameter(scale, "scale", center.shape)
        if np.any(sd <= 0):
            raise ValueError("scale must be positive")

        # Fold each head's standardization into its two affine projections.
        # This avoids a (crops, heads, features) temporary during inference.
        def projection(weight, bias, name):
            w = parameter(weight, name + "_weight", center.shape) / sd
            b = parameter(bias, name + "_bias", (n_heads,))
            return w.T, b - (w * center).sum(axis=1)

        self._gate_w, self._gate_b = projection(gate_weight, gate_bias, "gate")
        self._response_w, self._response_b = projection(
            response_weight, response_bias, "response"
        )
        self.intercept = float(parameter(intercepts, "intercepts", (n_heads,)).mean())

    def _features(self, features: ArrayLike) -> np.ndarray:
        x = _matrix(features, "features")
        if x.shape[1] != self.n_features:
            raise ValueError(f"expected {self.n_features} features per crop")
        return x

    def gate_logits(self, features: ArrayLike) -> np.ndarray:
        """Return pre-sigmoid gate logits of shape (crops, heads)."""
        return self._features(features) @ self._gate_w + self._gate_b

    def crop_values(self, features: ArrayLike) -> np.ndarray:
        """Return one value v_j per supplied crop, before division by N."""
        x = self._features(features)
        gate = _sigmoid(x @ self._gate_w + self._gate_b)
        signed = np.tanh(x @ self._response_w + self._response_b)
        responses = 2.0 * gate * signed
        # Each frame contributes the sum of the responses of its nine cells.
        return 9.0 * responses.mean(axis=1)

    def exhaustive_logit(self, features: ArrayLike) -> float:
        """Score one examination given all its crops, one per row."""
        return self.intercept + float(self.crop_values(features).mean())


def gate_loss(gate_logits: ArrayLike, marked: ArrayLike | None) -> np.ndarray:
    """Return the auxiliary loss per head for a single examination.

    Supply a (crops, heads) matrix of logits and a boolean mask of length
    crops for an annotated examination. Pass None when annotations are
    unavailable. Each nonempty group contributes its own mean loss.
    """
    logits = _matrix(gate_logits, "gate_logits")
    loss = np.zeros(logits.shape[1])
    if marked is None:
        return loss
    mask = np.asarray(marked)
    if mask.dtype != np.bool_ or mask.shape != (len(logits),):
        raise ValueError("marked must contain one boolean per crop")
    if mask.any():
        loss += 0.15 * np.logaddexp(0.0, -logits[mask]).mean(axis=0)
    if (~mask).any():
        loss += 0.05 * np.logaddexp(0.0, logits[~mask]).mean(axis=0)
    return loss


def fused_probability(
    clinical_logit: ArrayLike,
    image_logit: ArrayLike,
    *,
    image_mean: float,
    image_scale: float,
    beta: float,
    shift: float,
) -> float | np.ndarray:
    """Fuse paired clinical and image logits with fixed training parameters.

    Use the mean and standard deviation of out-of-fold training image
    logits for both exhaustive and sampled predictions. Either input
    logit can be scalar, otherwise the two arrays must have the same shape.
    """
    clinical = _finite(clinical_logit, "clinical_logit")
    image = _finite(image_logit, "image_logit")
    if clinical.ndim and image.ndim and clinical.shape != image.shape:
        raise ValueError("clinical and image logits must be paired")
    parameters = _finite([image_mean, image_scale, beta, shift], "fusion parameters")
    if parameters.shape != (4,) or image_scale <= 0:
        raise ValueError("expected scalar parameters with a positive image_scale")
    if not 0 <= beta <= 2 or abs(shift) > 0.5:
        raise ValueError("beta must be in [0, 2] and shift in [-0.5, 0.5]")
    z = (image - image_mean) / image_scale
    probability = _sigmoid(clinical + beta * z + shift)
    return float(probability) if probability.ndim == 0 else probability
