"""Design checks using only generated score tables."""

import itertools
import unittest

import numpy as np

from sparsechestct.sampling import (
    allocate,
    moments,
    neyman_coefficients,
    order_aware_coefficients,
    plan,
)


def start_means(table, q):
    """Evaluate the continuous-start formula at the midpoint of every bin."""
    length = len(table)
    return np.array([
        np.mean([table[int((a + u) * length / q)] for a in range(q)], axis=0)
        for u in (np.arange(length) + 0.5) / length
    ])


class AllocationTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_objective_matches_exhaustive_search(self):
        options = np.array(list(itertools.product(range(1, 4), repeat=9)))
        costs = np.array([0, 0, 2, 1, 7, 5, 0, 0, 1])
        for budget in range(9, 28):
            feasible = options[options.sum(axis=1) == budget]
            best = (costs / feasible).sum(axis=1).min()
            q = allocate(3, budget, costs, self.rng)
            self.assertAlmostEqual((costs / q).sum(), best)
            self.assertEqual(q.sum(), budget)
            self.assertTrue(((q >= 1) & (q <= 3)).all())

    def test_balanced_and_zero_gain_ties(self):
        expected = np.full(9, 14)
        expected[np.random.default_rng(12).choice(9, 2, replace=False)] += 1
        for coefficients in (np.ones(9), np.zeros(9)):
            q = allocate(30, 128, coefficients, np.random.default_rng(12))
            np.testing.assert_array_equal(q, expected)
        costs = np.zeros(9)
        costs[0] = 1
        q = allocate(30, 128, costs, self.rng)
        self.assertEqual(q[0], 19)
        self.assertEqual(q.sum(), 128)
        self.assertLessEqual(np.ptp(q[1:]), 1)

    def test_invalid_inputs(self):
        for length, budget in ((0, 9), (1, 8), (True, 9), (2.5, 10), (2, 9.1)):
            with self.assertRaises(ValueError):
                allocate(length, budget, np.ones(9), self.rng)
        for bad in (np.ones(8), -np.ones(9), [np.nan] * 9, [np.inf] * 9):
            with self.assertRaises(ValueError):
                allocate(1, 9, bad, self.rng)
        with self.assertRaises(TypeError):
            allocate(5, 16, np.ones(9), None)
        with self.assertRaises(ValueError):
            plan(5, 16, np.ones(9), self.rng, design="unknown")


class SamplingTests(unittest.TestCase):
    def test_plan_size_bounds_weights_and_census(self):
        rng = np.random.default_rng(123)
        costs = np.geomspace(0.01, 10, 9)
        for design in ("systematic", "chain"):
            for length in (1, 8, 17, 60):
                table = rng.normal(size=(length, 9))
                for budget in (9, 64, 128, 256, 9 * length):
                    q, t, c, w = plan(length, budget, costs, rng, design=design)
                    n = min(budget, 9 * length)
                    self.assertEqual(len(t), n)
                    self.assertEqual(len(np.unique(9 * t + c)), n)
                    self.assertTrue(((0 <= t) & (t < length)).all())
                    self.assertTrue((q >= max(1, n // 9 - 4)).all())
                    self.assertTrue((q <= min(length, (n + 8) // 9 + 4)).all())
                    np.testing.assert_array_equal(np.bincount(c), q)
                    np.testing.assert_allclose(np.bincount(c, w), np.full(9, 1 / 9))
                    if n == 9 * length:
                        self.assertAlmostEqual(w @ table[t, c], table.mean())
                        self.assertEqual(moments(table, q)[1], 0)

    def test_independent_systematic_starts(self):
        length = 17
        q, t, c, _ = plan(length, 54, np.ones(9), np.random.default_rng(23))
        starts = np.random.default_rng(23).integers(length, size=9)
        for pos, start in enumerate(starts):
            u = (start + 0.5) / length
            expected = np.floor((np.arange(q[pos]) + u) * length / q[pos])
            np.testing.assert_array_equal(t[c == pos], expected)

    def test_exact_moments_against_joint_start_enumeration(self):
        table = np.random.default_rng(5).normal(size=(5, 9))
        quotas = [1, 2, 4] + [5] * 6
        means = [start_means(table[:, c], quotas[c]) for c in range(3)]
        estimates = (np.sum(list(itertools.product(*means)), axis=1)
                     + table[:, 3:].mean(axis=0).sum()) / 9
        expected = estimates.mean(), estimates.var()
        for values in (table, table[::-1]):
            np.testing.assert_allclose(moments(values, quotas), expected)

    def test_invalid_quotas_and_tables(self):
        for q in ([1] * 8, [0] * 9, [3] * 9, [1.5] * 9):
            with self.assertRaises(ValueError):
                moments(np.ones((2, 9)), q)
        for bad in (np.ones((2, 8)), np.empty((0, 9)), np.full((2, 9), np.nan)):
            with self.assertRaises(ValueError):
                moments(bad, [1] * 9)


class CoefficientTests(unittest.TestCase):
    def test_neyman_equal_table_weights_and_constant_columns(self):
        scale = np.arange(9)
        short = np.outer([1, 3], scale)
        long = np.outer([1, 2, 3], scale)
        result = neyman_coefficients(iter([short[:1], short, long]))
        np.testing.assert_allclose(result, 1.5 * scale**2)
        constant = np.full((12, 9), 0.1)
        for fit in (neyman_coefficients, order_aware_coefficients):
            np.testing.assert_array_equal(fit([constant]), np.zeros(9))

    def test_order_aware_equal_weights_at_each_level(self):
        rng = np.random.default_rng(9)
        short, long = rng.normal(size=(4, 9)), rng.normal(size=(8, 9))

        def average(table, quotas):
            length = len(table)
            costs = []
            for q in quotas:
                totals = length * start_means(table, q)
                variance = ((totals - table.sum(axis=0)) ** 2).mean(axis=0)
                costs.append(variance / (length * (length - q) / q))
            return np.mean(costs, axis=0)

        short_cost = average(short, range(1, 4))
        long_cost = (average(long, range(1, 7)) + average(long, range(3, 8))) / 2
        result = order_aware_coefficients([short[:2], short, long], (18, 63, 81))
        np.testing.assert_allclose(result, (short_cost + long_cost) / 2)

    def test_no_eligible_training_tables(self):
        with self.assertRaises(ValueError):
            neyman_coefficients([np.ones((1, 9))])
        with self.assertRaises(ValueError):
            order_aware_coefficients([np.ones((7, 9))])
        with self.assertRaises(ValueError):
            order_aware_coefficients([np.ones((10, 9))], budgets=(8,))
