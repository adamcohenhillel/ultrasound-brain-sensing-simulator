"""Five-second receiver sensitivity. Keep the RF quantizer ahead of beamforming."""

import numpy as np
from scipy.signal.windows import blackmanharris

from . import receiver as r

DOSES = (0, 10, 15, 25, 30, 50, 100, 200, 400)
METHODS = ("taper", "band", "adaptive")
WINDOW = blackmanharris(r.FRAMES, sym=False)
WINDOW /= np.sqrt(np.mean(WINDOW**2))
FREQ = abs(np.fft.fftfreq(r.FRAMES, 1 / r.PRF))
PASS = FREQ >= 2 * 0.004 * r.F0 / r.C
BAND = PASS & (FREQ <= 24)


def sweep(
    shot, delay, tissue, blood, seed, doses=DOSES, *, sites=None, capture=None, capture_analog=None
):
    """Reuse the same analog background, then requantize every dose.

    The incoming pressure matrix and the extra scattering response use the
    same single-precision matrix products. Add skull, thermal and baseline in double
    precision as in receiver.rf_replay. Refuse saturation instead of silently
    linearizing a clipped signal. Return reconstructed IQ for every dose.
    Optional sites specify a four-site mask per dose. For calibration only,
    capture receives a transient view of the first digitized arm per block.
    For diagnostics, capture_analog sees that same arm immediately before
    rounding, including its thermal noise. Neither callback may change its input.
    """
    rng = np.random.default_rng(seed)
    sigma = np.float32(r.physics.noise_rms_pa(r.AREA, r.FS / 2))
    field = r.channels(tissue + blood)
    amps = np.sqrt(1 + np.asarray(doses) / 100.0) - 1
    masks = [r.ACTIVE] * len(doses) if sites is None else sites
    if len(masks) != len(doses) or any(
        m.shape != (16,) or m.dtype != bool or m.sum() != 4 for m in masks
    ):
        raise ValueError("specify four sites per dose")
    increments = np.stack([r.channels(blood[:, m] * a) for m, a in zip(masks, amps)])
    unique = {m.tobytes(): m for m in masks}
    mapping = {k: shot.response[np.tile(m, 2)] for k, m in unique.items()}
    starts = (shot.start[None, :] - delay) * r.UP
    base = np.floor(starts).astype("i")
    if base.min() < 2 or base.max() + shot.width * r.UP + 3 >= shot.skull.shape[1] * r.UP:
        raise ValueError("motion outside captured samples")
    loc = base + np.arange(256, dtype="i") * shot.skull.shape[1] * r.UP
    frac = (starts - base).astype("f")
    demod = shot.demod.astype(float)
    output = np.empty((len(doses), 16, len(delay)), complex)
    peak, step = 0.0, shot.rail / (1 << 15)
    for i in range(0, len(delay), 25):
        sub = slice(i, i + 25)
        rf = np.dot(field[sub], shot.response).astype(float)
        rf += r.shifted(shot.bank, loc[sub], frac[sub], shot.width).reshape(rf.shape)
        rf += rng.standard_normal(rf.shape, dtype="f") * sigma
        # Bounded saturation check covers every shifted pressure, including
        # maximum positive rounding. Do not mix independently drawn noises.
        a = np.empty_like(rf)
        for j, inc in enumerate(increments):
            if doses[j]:
                np.add(rf, np.dot(inc[sub], mapping[masks[j].tobytes()]), out=a)
            else:
                np.copyto(a, rf)
            peak = max(peak, abs(a.min()), abs(a.max()))
            if capture_analog is not None and j == 0:
                view = a.view()
                view.setflags(write=False)
                capture_analog(view)
            np.divide(a, step, out=a)
            np.rint(a, out=a)
            a *= step
            if capture is not None and j == 0:
                capture(a)
            output[j, :, sub] = r.iq(np.dot(a, demod))
    if peak >= shot.rail - step or not np.isfinite(output).all():
        raise ValueError("near saturation or invalid samples, rerun with explicit clipping")
    return output, float(peak / shot.rail)


def score(iq):
    """Compute four-site mean squared amplitude after each frozen method."""
    z = np.fft.fft(iq[:, r.ACTIVE] * WINDOW, axis=-1) / r.FRAMES
    spectrum = (abs(z) ** 2).mean(axis=1)
    adaptive = [r.power(r.project(m, True)[0](m)) for m in iq]
    return np.stack([spectrum[:, PASS].sum(1), spectrum[:, BAND].sum(1), adaptive])
