"""Bounded allocation and random-start sampling at nine in-plane positions."""

import numpy as np


def _integer(value, minimum, name):
    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _finite_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return array.astype(float, copy=False)


def _table(values):
    table = _finite_array(values, "table")
    if table.ndim != 2 or table.shape[1] != 9 or len(table) == 0:
        raise ValueError("expected a nonempty table of shape (length, 9)")
    return table


def _bounds(length, count):
    base, remainder = divmod(count, 9)
    return max(1, base - 4), min(length, base + bool(remainder) + 4)


def allocate(length, budget, coefficients, rng):
    """Minimize sum(coefficients / quotas) under the bounded integer design.

    Supply nine nonnegative variance coefficients and a NumPy Generator.
    Equal coefficients give a balanced allocation with a random remainder.
    """
    length = _integer(length, 1, "length")
    budget = _integer(budget, 9, "budget")
    costs = _finite_array(coefficients, "coefficients")
    if costs.shape != (9,) or (costs < 0).any():
        raise ValueError("expected nine nonnegative coefficients")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator")
    if budget >= 9 * length:
        return np.full(9, length, dtype=int)

    lower, upper = _bounds(length, budget)
    slots = budget - 9 * lower
    if not slots:
        return np.full(9, lower, dtype=int)

    # The gain from adding a draw decreases with the current quota.
    levels = np.arange(lower, upper, dtype=float)[:, None]
    gains = costs / (levels * (levels + 1))
    cutoff = np.partition(gains.ravel(), -slots)[-slots]
    quotas = lower + (gains > cutoff).sum(axis=0)
    remaining = budget - quotas.sum()
    ties = (gains == cutoff).sum(axis=0)
    # A zero coefficient can give multiple tied increments at one position.
    while remaining:
        positions = np.flatnonzero(ties)
        if remaining < len(positions):
            positions = rng.choice(positions, remaining, replace=False)
        quotas[positions] += 1
        ties[positions] -= 1
        remaining -= len(positions)
    return quotas


def plan(length, budget, coefficients, rng, *, design="systematic"):
    """Return quotas, zero-based frames, zero-based positions and mean weights.

    For a full table of scores, the estimate is weights @ table[frames, positions].
    The same quotas and weights apply to the systematic and chain designs.
    """
    if design not in ("systematic", "chain"):
        raise ValueError("design must be 'systematic' or 'chain'")
    quotas = allocate(length, budget, coefficients, rng)
    length = int(length)
    positions = np.repeat(np.arange(9), quotas)
    if design == "systematic":
        offsets = np.repeat(np.cumsum(quotas) - quotas, quotas)
        ranks = np.arange(len(positions)) - offsets
        # Each of the length equally likely start bins gives one fixed sample.
        starts = rng.integers(length, size=9)
        frames = (ranks * length + starts[positions]) // quotas[positions]
    else:
        from .chain import draw

        frames = np.concatenate([draw(length, int(q), 1, rng)[0] for q in quotas])
    weights = 1.0 / (9 * quotas[positions])
    return quotas, frames, positions, weights


def _systematic_variance(values, quota):
    """Population variance of each column's sample mean over all start bins."""
    length = len(values)
    if quota == length:
        return np.zeros_like(values[0], dtype=float)
    starts = np.arange(length)[:, None]
    indices = (np.arange(quota) * length + starts) // quota
    centered = values - values[0]
    return centered[indices].mean(axis=1).var(axis=0)


def moments(table, quotas):
    """Return the full mean and exact systematic variance given fixed quotas."""
    values = _table(table)
    quotas = np.asarray(quotas)
    if (quotas.shape != (9,) or quotas.dtype.kind not in "iu"
            or (quotas < 1).any() or (quotas > len(values)).any()):
        raise ValueError("expected nine integer quotas between 1 and length")
    # Independent starts make the cross-position covariances zero.
    variance = sum(_systematic_variance(values[:, c], int(q))
                   for c, q in enumerate(quotas))
    return float(values.mean()), float(variance / 81)


def neyman_coefficients(tables):
    """Average per-position sample variances over training tables with >= 2 rows."""
    variances = []
    for values in map(_table, tables):
        if len(values) > 1:
            variances.append((values - values[0]).var(axis=0, ddof=1))
    if not variances:
        raise ValueError("need at least one table with two or more frames")
    return np.mean(variances, axis=0)


def order_aware_coefficients(tables, budgets=(64, 128, 256)):
    """Average normalized systematic variances over quotas, budgets and tables.

    Each level gets equal weight within its parent. Full-coverage budgets and
    quotas are omitted, as are tables with no eligible budget.
    """
    budgets = tuple(_integer(b, 9, "budget") for b in budgets)
    by_table = []
    for values in map(_table, tables):
        length = len(values)
        by_budget = []
        for budget in budgets:
            if budget >= 9 * length:
                continue
            lower, upper = _bounds(length, budget)
            # Convert mean variance to total variance, then divide by T(T-q)/q.
            costs = [
                _systematic_variance(values, q) * (length * q / (length - q))
                for q in range(lower, min(upper + 1, length))
            ]
            by_budget.append(np.mean(costs, axis=0))
        if by_budget:
            by_table.append(np.mean(by_budget, axis=0))
    if not by_table:
        raise ValueError("need at least one table with an incomplete budget")
    return np.mean(by_table, axis=0)
