"""Physical controls for the plate experiment, independent of any trial outcomes."""

import unittest

import numpy as np

from twsim import shear as m


class PlateChecks(unittest.TestCase):
    def test_normal_incidence(self):
        for h in (0.0015, 0.004):
            fl, el = [m.scatter(2e6, 0.0, h, cs) for cs in (0.0, m.CS)]
            np.testing.assert_allclose(fl, el, atol=1e-12)

    def test_energy_and_passivity(self):
        s = np.linspace(0.0, 0.96, 503)
        for cs in (0.0, m.CS):
            for h in (0.0015, 0.004):
                ref, tx = m.scatter(2e6, s, h, cs, gamma=0)
                np.testing.assert_allclose(abs(ref) ** 2 + abs(tx) ** 2, 1.0, atol=1e-11, rtol=0)
                ref, tx = m.scatter(2e6, s, h, cs)
                self.assertLess(np.max(abs(ref) ** 2 + abs(tx) ** 2), 1.0)

    def test_no_plate_green_function(self):
        # Compare the Weyl implementation to a separate real-space integral
        # across the 2 mm receiver, including its absolute pressure scale.
        ap = m.Aperture(m.Sampling())
        echo, _, point = ap.fields(2e6, 0.0, 0.0)
        self.assertLess(np.max(abs(echo)), 1e-12)
        x, w = np.polynomial.legendre.leggauss(20)
        u = x * m.SIDE / 2
        elements = m.physics.element_centers_m()
        for target, site, e in ((0, 5, 119), (1, 15, 71), (0, 0, 255)):
            offset = elements[e] - m.CENTERS[target] - m.r.YZ[site] * 0.0015
            z = np.sqrt(m.DEPTH**2 + (u[:, None] + offset[0]) ** 2 + (u + offset[1]) ** 2)
            green = np.exp((2j * np.pi * 2e6 / m.r.C - 6.8032 * 2**1.3) * z) / z
            reference = w @ green @ w / 4
            self.assertLess(abs(point[target, site, e] - reference) / abs(reference), 0.02)
