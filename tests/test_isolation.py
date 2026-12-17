"""Controls for subspace rejection, cross-talk, shared RF and finite test size."""

import unittest
from itertools import combinations

import numpy as np

from twsim import isolation as s
from twsim import receiver as r
from twsim.detection_stats import detect_six, ordered_ids


class IsolationTests(unittest.TestCase):
    def test_nulls_four_known_modes_preserves_unrelated_echo_and_gate(self):
        rng = np.random.default_rng(7)
        # The calibrated waveform lives in four dense directions of eight gated samples.
        q = np.linalg.qr(rng.normal(size=(8, 8)))[0]
        records = np.zeros((256, 100, 10))
        records[:, :, 1:-1] = np.dot(rng.normal(size=(256, 100, 4)), q[:, :4].T)
        f = np.zeros((256, 10, 32))
        f[:, 1:-1, :] = rng.normal(size=(256, 8, 32))
        result = s.reject(f.reshape(-1, 32), records, 4, 1).reshape(256, 10, 32)
        expected = np.einsum("ij,cjk->cik", np.dot(q[:, 4:], q[:, 4:].T), f[:, 1:-1])
        np.testing.assert_allclose(result[:, 1:-1], expected, atol=1e-11)
        np.testing.assert_equal(result[:, [0, -1]], 0.0)

    def test_inverse_separates_correlated_templates(self):
        rng = np.random.default_rng(8)
        a = rng.normal(size=(80, 32))
        a[:, 5] += 3 * a[:, 1]
        matched = np.dot(a.T, a)
        ridge = np.dot(a.T, s.unmix(a, 0.1))
        self.assertLess(abs(ridge[1, 5] / ridge[5, 5]), abs(matched[1, 5] / matched[5, 5]))
        exact = np.dot(a.T, s.unmix(a, 0))
        np.testing.assert_allclose(exact, np.diag(matched.diagonal()), atol=1e-10)

    def test_analog_transfer_and_simultaneous_quadrature_packing(self):
        rng = np.random.default_rng(9)
        filters = [rng.normal(size=(120, 8)) for _ in range(4)]
        y = rng.normal(size=(11, 120))
        groups = r.iq(np.dot(y, s.pack(filters))).reshape(4, 4, 11)
        for i, f in enumerate(filters):
            ref = np.dot(y, f[:, :4] + 1j * f[:, 4:]).T
            np.testing.assert_allclose(groups[i], ref, atol=1e-12)
        self.assertFalse((r.ACTIVE & s.NEAR).any())
        np.testing.assert_equal(s.NEAR.sum(), 4)
        ideal = np.eye(32)[:, s.CENTRAL]
        np.testing.assert_equal(s.transfer(np.eye(32), [ideal]), [[8, 0, 0, 8]])

    def test_six_second_size_ties_and_pairing(self):
        draws = ordered_ids(6)
        self.assertTrue((np.diff(np.sort(draws, axis=1), axis=1) > 0).all())
        x = 2.0 ** np.arange(12)
        rows = []
        for choice in combinations(range(12), 6):
            hit = np.isin(np.arange(12), choice)
            rows.append(np.r_[x[~hit], x[hit]])
        v = np.asarray(rows)
        self.assertEqual(int(detect_six(v[:, :6], v[:, 6:]).sum()), 21)
        self.assertFalse(detect_six(v[:3, :6] * 0, v[:3, 6:] * 0).any())
