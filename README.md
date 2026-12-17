# SparseChestCT

Core implementation for *Spatial sampling for sparse inference in chest CT*.

The sampler estimates the logit a frozen predictor would return if it scored every crop in an ordered examination. It selects crop indices **before encoding**. The implementation includes the DSD-Linear scorer, bounded spatial allocation, a matched sampling control and exact conditional variance calculations.

## Quick start

Use Python 3.10 or later. The example and the core inference routines need only NumPy.

```sh
python -m pip install .
python example.py
python -m unittest discover -s tests -v
```

The example generates arrays in memory and uses a two-feature encoder with arbitrary weights. It fits allocation coefficients on separate synthetic sequences, estimates a held-out logit, then computes the exhaustive score for comparison. It prints a single sampled logit and the conditional errors over all random starts. The ranking of the sampling designs depends on the sequence. The example illustrates the calculations without reproducing cohort-level results.

For training and the optional ResNet-50 adapter, install the vision dependencies and run the tests again.

```sh
python -m pip install ".[torch]"
python -m unittest discover -s tests -v
```

Tests use synthetic inputs. The encoder test initializes a model without downloading weights.

## Sampling a score table

Each row is one retained frame. The nine columns are the non-overlapping grid positions in row-major order. The values are signed crop scores before division by the total crop count. The intercept is added once.

```python
import numpy as np
from sparsechestct import moments, neyman_coefficients, plan

rng = np.random.default_rng(7)
training = [rng.normal(size=(t, 9)) for t in (36, 60, 88)]
a = neyman_coefficients(training)
values = rng.normal(size=(80, 9))
q, frame, cell, w = plan(len(values), 128, a, rng)
sampled_mean = w @ values[frame, cell]
full_mean, variance = moments(values, q)
print(sampled_mean, full_mean, np.sqrt(variance))
```

For a quota of `q[c]` among `T` frames, each crop at position `c` has inclusion probability `q[c] / T`. Each selected value has weight `1 / (9 * q[c])` in the estimated mean. Budgets start at nine. When the budget covers the complete examination, every crop is evaluated once.

| Choice | Implementation |
|---|---|
| Balanced quotas | Supply `np.ones(9)` to `plan`. |
| Neyman allocation | `neyman_coefficients` averages the within-position sample variances over training examinations. |
| Order-aware allocation | `order_aware_coefficients` uses the variance over systematic starts at feasible quotas. |
| Regular spacing | `design="systematic"` links the draws at each position through a random start. Starts are independent across positions. |
| Matched comparison | `design="chain"` preserves each draw's marginal distribution and disallows repeated crops. |
| Retrospective comparison | `variances(values[:, c], q[c])` returns exact variances of the position mean under systematic, chain and independent starts. |

The bounded integer allocator minimizes the fitted sum of coefficient-to-quota ratios. The true systematic variance can be nonmonotone. The full table is needed for exact variance evaluation. A single sparse pass supplies an estimate of the score.

## Inference from frames

`estimate` calls the reader once with the sorted, distinct frame indices it needs. The reader supplies already ordered, windowed grayscale arrays. For the study geometry, resize frames to 384 × 384, scale to [0, 1] and apply `mask_frames`. This gives nine 128 × 128 crops per frame.

```python
from sparsechestct import estimate, mask_frames

def predict(frames, encode, model, coefficients, rng):
    return estimate(
        len(frames), lambda indices: mask_frames(frames[indices]),
        encode, model, coefficients, rng, budget=128,
    )
```

The encoder takes a batch of grayscale crops and returns one feature vector per crop. Use the same fixed preprocessing, encoder and scoring parameters for full and sparse inference. An encoder with interactions between sampled crops changes the target. The unbiasedness argument applies to the logit, before the logistic transformation.

## Fitting the local model

- `sparsechestct.encoder.frozen_encoder` wraps a supplied torchvision ResNet-50. It freezes the trunk, replicates the grayscale channel, applies ImageNet normalization and returns pooled features at the precision used in the study.
- `sparsechestct.torch_model.fit_head(bags, labels, marked, seed=0)` trains a DSD-Linear head on frozen embeddings. Each bag has shape `(9*T, D)`. Supply a binary label per bag and, optionally, a boolean mask per annotated bag. Use `None` for missing annotations.
- `export_heads(heads)` converts the trained heads into one NumPy scorer. Its `crop_values` method returns signed values. Its `exhaustive_logit` method returns their mean plus the mean intercept.
- For cross-fitting, fit heads on the training folds only. Compute held-out crop tables from the heads that excluded each examination. Use those tables to fit allocation coefficients before evaluating a new sequence. The scorer used for evaluation can combine all fitted heads.
- `fused_probability` combines a supplied clinical logit with the standardized image score. Keep the training mean, scale and fusion coefficients fixed across sampling designs.

This repository contains research code, synthetic examples and tests. Clinical records, images, fitted weights and site-specific processing pipelines are excluded. The example does not produce a validated clinical prediction.
