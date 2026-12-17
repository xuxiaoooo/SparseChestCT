"""Small-population checks for the matched sampling designs."""

import unittest

import numpy as np

from sparsechestct.chain import draw, variances


def _starts(length, quota):
    """List every equally likely systematic sample and its slot marginals."""
    rows = np.array([
        [(j * length + start) // quota for j in range(quota)]
        for start in range(length)
    ])
    marginals = np.array([
        np.bincount(slot, minlength=length) / length for slot in rows.T
    ])
    return rows, marginals


def _enumerate(marginals, forbid_repeats):
    """Expand all paths explicitly, using the full transition distribution."""
    paths = {(): 1.0}
    for j, p in enumerate(marginals):
        lo = np.flatnonzero(p)[0]
        next_paths = {}
        for path, mass in paths.items():
            prob = p.copy()
            if forbid_repeats and j and marginals[j - 1, lo] > 0:
                first = 0 if path[-1] == lo else p[lo] / (1 - marginals[j - 1, lo])
                prob[lo] = 0
                prob *= (1 - first) / prob.sum()
                prob[lo] = first
            for k in np.flatnonzero(prob):
                next_paths[path + (k,)] = mass * prob[k]
        paths = next_paths
    return paths


class ChainTests(unittest.TestCase):
    def test_variances_match_all_paths(self):
        x = np.array([2.0, -1.5, 4.0, 1.0, 3.5, -3.0, 0.0, 2.5])
        for quota in range(1, len(x) + 1):
            with self.subTest(quota=quota):
                rows, p = _starts(len(x), quota)
                actual = variances(x, quota)
                self.assertAlmostEqual(actual["systematic"], x[rows].mean(1).var())
                for design in ("chain", "independent"):
                    paths = _enumerate(p, design == "chain")
                    self.assertAlmostEqual(sum(paths.values()), 1.0)
                    means = x[np.array(list(paths))].mean(1)
                    weights = np.array(list(paths.values()))
                    self.assertAlmostEqual(weights @ means, x.mean())
                    expected = weights @ ((means - x.mean()) ** 2)
                    self.assertAlmostEqual(actual[design], expected)

    def test_integer_intervals(self):
        x = np.arange(12.0) ** 2
        quota = 4
        expected = x.reshape(quota, -1).var(axis=1).sum() / quota**2
        result = variances(x, quota)
        self.assertAlmostEqual(result["chain"], expected)
        self.assertAlmostEqual(result["independent"], expected)

    def test_draw_preserves_slot_marginals_without_repeats(self):
        length, quota, n = 7, 5, 40000
        rows = draw(length, quota, n, np.random.default_rng(42))
        self.assertEqual(rows.shape, (n, quota))
        self.assertTrue(np.all(np.diff(rows, axis=1) > 0))
        _, p = _starts(length, quota)
        for slot, expected in zip(rows.T, p):
            observed = np.bincount(slot, minlength=length) / n
            np.testing.assert_allclose(observed, expected, atol=0.012)

    def test_full_and_empty_draws(self):
        rng = np.random.default_rng(5)
        np.testing.assert_array_equal(draw(3, 3, 2, rng), [[0, 1, 2], [0, 1, 2]])
        self.assertEqual(draw(4, 2, 0, rng).shape, (0, 2))
        self.assertEqual(variances([1], 1), dict(systematic=0, chain=0, independent=0))

    def test_invalid_arguments(self):
        rng = np.random.default_rng(5)
        for args in [(0, 1, 1), (4, 0, 1), (4, 5, 1), (3, 2, -1)]:
            with self.assertRaises(ValueError):
                draw(*args, rng)
        with self.assertRaises(ValueError):
            draw(5, 2.5, 1, rng)
        with self.assertRaises(TypeError):
            draw(5, 2, 1, None)
        for values in ([], [[1]], [np.nan], [1, np.inf], [1j]):
            with self.assertRaises(ValueError):
                variances(values, 1)
        with self.assertRaises(ValueError):
            variances([1, 2], 3)


if __name__ == "__main__":
    unittest.main()
