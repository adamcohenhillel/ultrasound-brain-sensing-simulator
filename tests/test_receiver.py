import unittest

import numpy as np

from twsim import receiver as r


class ReceiverTests(unittest.TestCase):
    def test_quantizer_and_projector(self):
        np.testing.assert_equal(
            r.quantize(np.array([-20.0, -1.4, 0.6, 8.0]), 8.0, 4), [-8.0, -1.0, 1.0, 7.0]
        )
        t = np.arange(r.FRAMES) / r.PRF
        signals = np.exp(2j * np.pi * t[None, :] * np.array([2, 20])[:, None])
        fixed, rank = r.project(signals, False)
        self.assertEqual(rank, 11)
        np.testing.assert_allclose(fixed(signals), [np.zeros(r.FRAMES), signals[1]], atol=1e-12)

    def test_channel_pair(self):
        # A 256-channel, two-sample fixture checks shared RF, independent of the CT archive.
        rng = np.random.default_rng(100)
        s = r.Shot(
            0,
            rng.normal(size=(32, 512)),
            rng.normal(size=(512, 32)),
            np.zeros((256, 100)),
            np.full(256, 42),
            2,
            100.0,
            [0, 0, 0],
            0.0,
        )
        d, t, b = r.dynamics("H1", 123, 0.3, 1)
        self.assertAlmostEqual(
            np.mean((np.diff(d, axis=0) * r.PRF * r.C * 1.0e3 / (2 * r.FS)) ** 2) ** 0.5, 0.3
        )
        t = t[:4] * 0
        b = b[:4]
        d = d[:4]
        off, *_ = r.rf_replay(s, d, t, b, 41, 0)
        np.testing.assert_array_equal(off[0], off[1])
        result, *_ = r.rf_replay(s, d, t, b, 41, 0.10)
        inc = r.channels(b[:, r.ACTIVE] * (np.sqrt(1.1) - 1))
        delta = np.einsum(
            "ij,jk,kl->il", inc, s.response[np.tile(r.ACTIVE, 2)], s.demod, optimize=False
        )
        np.testing.assert_allclose(result[1, 0] - result[0, 0], r.iq(delta), atol=1e-11)
        np.testing.assert_array_equal(off[0], result[0])

    def test_delay_and_absolute_scale(self):
        # A periodic tone, including fractional shifts straddling every phase boundary.
        k = np.arange(400)
        signal = np.cos(2 * np.pi * k * r.F0 / r.FS)
        phase = np.linspace(100, 101, 2049) * r.UP
        actual = r.shifted(
            r.phase_bank(signal[None]), phase.astype("i"), (phase % 1).astype("f"), 1
        ).ravel()
        reference = np.cos(2 * np.pi * phase / r.UP * r.F0 / r.FS)
        self.assertLess(abs(actual - reference).max(), 1.0 / (2**15 * np.sqrt(12) * 10))
        # Matched demodulation of a unit peak carrier must recover RMS, not peak.
        dt = np.arange(-35, 36) / r.FS
        p = np.exp(-0.5 * (dt / r.SIGMA) ** 2 + 2j * np.pi * r.F0 * dt)
        gain = np.sqrt(2) * np.dot(p.conj(), p.real) / np.sum(abs(p) ** 2)
        self.assertAlmostEqual(abs(gain), 1 / np.sqrt(2), places=4)

    def test_adc_step_and_compounding(self):
        data = np.random.default_rng(187).uniform(-0.95, 0.95, (5, 32000))
        rms = []
        for bits in [14, 16]:
            err = r.quantize(data, 1.0, bits) - data
            rms.append(err.std())
            self.assertAlmostEqual(err.std() * np.sqrt(12) * 2 ** (bits - 1), 1.0, delta=0.005)
            self.assertAlmostEqual(
                np.mean(err.mean(axis=0) ** 2) / np.mean(err**2), 0.2, delta=0.01
            )
        self.assertAlmostEqual(rms[0] / rms[1], 4.0, delta=0.025)
        weak = data / 4
        np.testing.assert_array_equal(r.quantize(weak, 0.25, 14), r.quantize(weak, 1.0, 16))
