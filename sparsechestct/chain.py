"""Local sampling without repeats and exact sample-mean variances."""

import numpy as np

from .sampling import _finite_array, _integer, _systematic_variance


def _quota(length, quota):
    quota = _integer(quota, 1, "quota")
    if quota > length:
        raise ValueError("expected 1 <= quota <= length")
    return quota


def _slots(length, quota):
    """Yield the first index, marginal probabilities and transition parameters."""
    for j in range(quota):
        # In units of 1/quota, a slot spans length units and an item spans quota.
        left, right = j * length, (j + 1) * length
        lo, overlap = divmod(left, quota)
        indices = np.arange(lo, (right + quota - 1) // quota)
        widths = np.minimum(right, (indices + 1) * quota) - np.maximum(
            left, indices * quota
        )
        p = widths / length
        if overlap:
            # Only the first item can have been selected in the previous slot.
            alpha = overlap / length
            theta = p[0] / (1 - alpha)
            rest = p.copy()
            rest[0] = 0
            rest /= 1 - p[0]
        else:
            theta, rest = 0.0, p
        yield lo, p, theta, rest


def draw(length, quota, n, rng):
    """Draw n independent rows of quota increasing, zero-based indices.

    Each slot has the same distribution as in systematic sampling. A shared
    boundary item is eligible only if the previous slot skipped it. Each item
    therefore occurs with probability quota / length in a row. Pass a NumPy
    random Generator as rng.
    """
    length = _integer(length, 1, "length")
    quota = _quota(length, quota)
    n = _integer(n, 0, "n")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    result = np.empty((n, quota), dtype=np.intp)
    for j, (lo, _, theta, rest) in enumerate(_slots(length, quota)):
        u = rng.random(n)
        if theta:
            first = np.where(result[:, j - 1] == lo, 0.0, theta)
            z = (u - first) / (1 - first)
            cutoffs = np.cumsum(rest[1:])[:-1]
            other = lo + 1 + np.searchsorted(cutoffs, z, side="right")
            result[:, j] = np.where(u < first, lo, other)
        else:
            cutoffs = np.cumsum(rest)[:-1]
            result[:, j] = lo + np.searchsorted(cutoffs, u, side="right")
    return result


def variances(values, quota):
    """Return exact variances of the sample mean for one ordered sequence.

    All three designs draw once per equal-width fractional interval.
    'systematic' shares one start, 'chain' forbids repeats at boundaries,
    and 'independent' uses fresh starts that can select an item twice.
    """
    x = _finite_array(values, "values")
    if x.ndim != 1 or not len(x):
        raise ValueError("values must be a nonempty, one-dimensional sequence")
    quota = _quota(len(x), quota)
    if quota == len(x):
        return dict(systematic=0.0, chain=0.0, independent=0.0)

    x = x - x[0]
    # Track E[S] and E[S²] for the running sum S. last weights both moments
    # by the indicator that the last item of the previous slot was selected.
    total = np.zeros(2)
    last = np.zeros(2)
    independent = 0.0
    for lo, p, theta, rest in _slots(len(x), quota):
        y = x[lo : lo + len(p)]
        y = y - p @ y
        independent += p @ (y * y)
        # Distribute the previous moments among the eligible next items.
        boundary = theta * (total - last)
        before = rest[:, None] * (total - boundary)
        before[0] += boundary
        first = before[:, 0] + p * y
        second = before[:, 1] + y * (2 * before[:, 0] + p * y)
        total = np.array([first.sum(), second.sum()])
        last = np.array([first[-1], second[-1]])

    chain = max(0.0, total[1] - total[0] ** 2)
    return {
        "systematic": float(_systematic_variance(x, quota)),
        "chain": float(chain / quota**2),
        "independent": float(independent / quota**2),
    }
