import unittest
from itertools import combinations

import numpy as np

from twsim import detection as d
from twsim import detection_stats as stats
from twsim import receiver as r


class DetectionTests(unittest.TestCase):
    def test_exact_size_and_ties(self):
        # Conditional size counted over all assignments, with no equal subset sums.
        x = 2.0 ** np.arange(10)
        ids = stats.ASSIGNMENTS.astype(bool)
        rows = np.array([np.r_[x[~mask], x[mask]] for mask in ids])
        hit = stats.detect(rows[:, :5], rows[:, 5:])
        self.assertEqual(int(hit.sum()), 5)
        self.assertFalse(stats.detect(np.ones((2, 5)), np.ones((2, 5))).any())
        self.assertTrue(stats.detect(np.zeros((3, 5)), np.ones((3, 5))).all())

    def test_distinct_draws_and_brute_force(self):
        ix = stats.samples(60, 1)
        self.assertTrue(np.all(np.diff(np.sort(ix, axis=1), axis=1) > 0))
        powers = np.random.default_rng(78).gamma(2, 1, (60, 1, 2))
        powers[:, :, 1] *= 2
        ids = ix[:50]
        vs = stats.curves(powers, ids)
        for j in range(2):
            success = 0
            for row in ids:
                x = np.r_[powers[row[:5], 0, 0], powers[row[5:], 0, j]]
                gap = x[5:].mean() - x[:5].mean()
                diffs = []
                for pick in combinations(range(10), 5):
                    keep = np.isin(np.arange(10), pick)
                    diffs.append(x[keep].mean() - x[~keep].mean())
                success += np.sum(np.asarray(diffs) >= gap - 1e-13) <= 5
            self.assertEqual(vs[0, j], success / len(ids))

    def test_band_and_power_scale(self):
        t = np.arange(r.FRAMES) / r.PRF
        x = np.ones((2, 16, 1), complex) * np.exp(
            2j * np.pi * np.array([16, 54])[:, None, None] * t
        )
        scores = d.score(x)
        self.assertAlmostEqual(scores[0, 1], 1.0)
        self.assertGreater(scores[1, 0], 0.99)
        self.assertLess(scores[1, 1], 1.0e-20)

    def test_no_silent_extrapolation(self):
        x = np.array([[0.1, 0.7, 0.79], [0.1, 0.8, 0.71]])
        np.testing.assert_equal(stats.crossing(x, [0, 10, 20]), [3, 1])
