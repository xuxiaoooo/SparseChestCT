"""Synthetic checks for crop scoring, auxiliary supervision and fusion."""

import unittest

import numpy as np

from sparsechestct.scoring import (
    DSDLinear,
    embedding_stats,
    fused_probability,
    gate_loss,
)


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.parameters = dict(
            mean=np.array([[1.0, -1.0], [2.0, 0.0]]),
            scale=np.array([[2.0, 1.0], [0.5, 3.0]]),
            gate_weight=np.array([[0.1, 0.3], [-0.2, 0.1]]),
            gate_bias=np.array([0.1, -0.2]),
            response_weight=np.array([[-0.3, 0.2], [0.5, -0.1]]),
            response_bias=np.array([-0.1, 0.3]),
            intercepts=np.array([-0.4, 0.6]),
        )
        self.model = DSDLinear(**self.parameters)
        self.x = np.random.default_rng(7).normal(size=(18, 2))

    def test_equal_weight_per_examination(self):
        short = [[-2, 4], [2, 4]]
        long = [[6, 4]] * 10
        mean, scale = embedding_stats([short, long])
        np.testing.assert_allclose(mean, [3, 4])
        np.testing.assert_allclose(scale, [np.sqrt(18), 1e-4])
        with self.assertRaises(ValueError):
            embedding_stats([short])

    def test_against_explicit_per_head_and_per_frame_calculation(self):
        p = self.parameters
        logits, responses, scores = [], [], []
        for k, intercept in enumerate(p["intercepts"]):
            z = (self.x - p["mean"][k]) / p["scale"][k]
            logits.append(z @ p["gate_weight"][k] + p["gate_bias"][k])
            gate = 1.0 / (1.0 + np.exp(-logits[-1]))
            signed = np.tanh(z @ p["response_weight"][k] + p["response_bias"][k])
            responses.append(2 * gate * signed)
            scores.append(intercept + responses[-1].reshape(-1, 9).sum(axis=1).mean())
        np.testing.assert_allclose(
            self.model.gate_logits(self.x), np.stack(logits, axis=1)
        )
        values = self.model.crop_values(self.x)
        np.testing.assert_allclose(values, 9 * np.mean(responses, axis=0))
        self.assertAlmostEqual(self.model.intercept, 0.1)
        self.assertAlmostEqual(self.model.exhaustive_logit(self.x), np.mean(scores))

    def test_subset_preserves_local_values(self):
        indices = [15, 0, 10, 2]
        np.testing.assert_allclose(
            self.model.crop_values(self.x[indices]),
            self.model.crop_values(self.x)[indices],
        )

    def test_single_head_saturates_at_signed_bound(self):
        model = DSDLinear([[0]], [[1]], [[0]], [1000], [[1]], [0], [0])
        np.testing.assert_allclose(model.crop_values([[-1000], [1000]]), [-18, 18])

    def test_reject_invalid_parameters_and_inputs(self):
        for field, bad in [
            ("scale", [[1, 0], [1, 1]]),
            ("gate_weight", [[1, 2]]),
            ("response_bias", [0, np.nan]),
            ("intercepts", [0]),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                DSDLinear(**{**self.parameters, field: bad})
        for x in (np.empty((0, 2)), [[1]], [[1, np.inf]], [[1, 2j]]):
            with self.assertRaises(ValueError):
                self.model.exhaustive_logit(x)


class GateLossTests(unittest.TestCase):
    def test_separate_group_means(self):
        p = np.array([[0.25, 0.8], [0.5, 0.2], [0.4, 0.4]])
        logits = np.log(p / (1 - p))
        expected = -0.15 * np.log(p[0]) - 0.05 * np.log(1 - p[1:]).mean(axis=0)
        np.testing.assert_allclose(gate_loss(logits, [True, False, False]), expected)

    def test_unannotated_and_empty_groups(self):
        logits = [[-1000, 1000]]
        np.testing.assert_array_equal(gate_loss(logits, None), [0, 0])
        np.testing.assert_allclose(gate_loss(logits, [True]), [150, 0])
        np.testing.assert_allclose(gate_loss(logits, [False]), [0, 50])
        with self.assertRaises(ValueError):
            gate_loss(logits, [True, False])


class FusionTests(unittest.TestCase):
    def test_standardize_only_the_image_logit(self):
        actual = fused_probability(
            [0.5, -0.5], [1, 7], image_mean=3, image_scale=2, beta=0.5, shift=0.1
        )
        np.testing.assert_allclose(actual, 1 / (1 + np.exp(-np.array([0.1, 0.6]))))

    def test_zero_beta_preserves_intercept_adjustment(self):
        p = fused_probability(0.2, 5, image_mean=0, image_scale=1, beta=0, shift=-0.2)
        self.assertEqual(p, 0.5)

    def test_reject_invalid_fusion_parameters(self):
        for scale, beta, shift in [(0, 1, 0), (1, -1, 0), (1, 3, 0), (1, 1, -0.6)]:
            with self.assertRaises(ValueError):
                fused_probability(
                    0, 0, image_mean=0, image_scale=scale, beta=beta, shift=shift
                )
        with self.assertRaises(ValueError):
            fused_probability(
                [1, 2], [[3], [4]], image_mean=0, image_scale=1, beta=1, shift=0
            )


if __name__ == "__main__":
    unittest.main()
