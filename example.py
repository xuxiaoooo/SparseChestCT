"""End-to-end illustration on synthetic smooth sequences and arbitrary weights."""

import numpy as np

from sparsechestct import (
    DSDLinear, crop_grid, estimate, moments, neyman_coefficients, variances,
)


def sequence(rng, length):
    # A slowly varying signal in each cell plus independent pixel noise.
    t = np.linspace(0.0, 4.0, length)[:, None, None]
    signal = np.sin(t + rng.uniform(0, 6, (3, 3))) * rng.uniform(0.1, 0.4, (3, 3))
    pixels = np.repeat(np.repeat(signal, 8, axis=1), 8, axis=2)
    return np.clip(0.5 + pixels + rng.normal(0, 0.03, pixels.shape), 0, 1)


def encode(crops):
    return np.column_stack((crops.mean(axis=(1, 2)), crops.std(axis=(1, 2))))


def main():
    rng = np.random.default_rng(27)
    model = DSDLinear(
        mean=[[0.5, 0.03]], scale=[[0.2, 0.01]],
        gate_weight=[[0.2, 0.1]], gate_bias=[0.0],
        response_weight=[[0.5, -0.1]], response_bias=[0.0], intercepts=[0.1],
    )

    def scores(x):
        crops = crop_grid(x).reshape(-1, 8, 8)
        return model.crop_values(encode(crops)).reshape(len(x), 9)

    training = [scores(sequence(rng, length)) for length in (57, 73, 106)]
    costs = neyman_coefficients(training)
    scan = sequence(rng, 160)
    result = estimate(len(scan), lambda ids: scan[ids], encode, model, costs, rng)
    print(f"Encoded {result.crops_scored} crops from {result.frames_read} frames.")
    print(f"Sampled logit: {result.logit:.5f}")

    # The remainder is retrospective evaluation. It needs the full table.
    table = scores(scan)
    mean, variance = moments(table, result.quotas)
    print(f"Full logit:    {model.intercept + mean:.5f}")
    print("Conditional RMSE at the same quotas:")
    by_cell = [variances(table[:, c], q) for c, q in enumerate(result.quotas)]
    for name in ("systematic", "chain", "independent"):
        rmse = np.sqrt(sum(row[name] for row in by_cell)) / 9
        if name == "systematic":
            np.testing.assert_allclose(rmse**2, variance)
        print(f"  {name:<12} {rmse:.5f}")


if __name__ == "__main__":
    main()
