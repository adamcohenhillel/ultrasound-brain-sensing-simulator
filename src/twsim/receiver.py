"""Channel-level simulation of a small volume behind the temporal bone.

Use full-wave skull returns, local synthetic scatterers and approximate receive rays.
All analog sources meet at each element before quantization.
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal

from . import physics

F0, FS, PRF, C = 2e6, 40e6, 500, 1540.0
FRAMES = 250
UP = 8
GRID = np.arange(-1.5, 2.0, 1.0)
YZ = np.array(np.meshgrid(GRID, GRID)).reshape(2, -1).T
ACTIVE = np.max(abs(YZ), axis=1) < 1
BITS = ("float", "14", "16")
SIGMA = 0.70 / F0
AREA = 4.0e-6


def site(data, target_mm):
    """Choose the closest intracranial tile within 6 mm per axis, without using echo strength."""
    target = np.asarray(target_mm, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("Expected three finite target coordinates in millimetres")
    x, u = data["xo"].astype(float), data["uo"].astype(float)
    tissue = data["cls_0p5mm"]
    grids = []
    for axis, v, margin in zip((x, u, u), target, (0, 5, 5)):
        index = np.searchsorted(axis, v * 1e-3)
        grids.append(np.arange(max(margin, index - 12), min(len(axis) - margin, index + 13)))
    if any(not len(values) for values in grids):
        raise ValueError("Target falls outside the stored grid")
    i, j, k = np.meshgrid(*grids, indexing="ij")
    valid = np.ones_like(i, dtype=bool)
    offsets = (3 * YZ + 0.5).astype(int)
    for a, b in offsets:
        valid &= tissue[i, j + a, k + b] == 3
    delta = (
        (x[i] * 1e3 - target[0]) ** 2
        + (u[j] * 1e3 + 0.25 - target[1]) ** 2
        + (u[k] * 1e3 + 0.25 - target[2]) ** 2
    )
    if not valid.any():
        raise ValueError("No intracranial tile near the requested target")
    n = np.argmin(np.where(valid, delta, np.inf))
    idx = (np.full(16, i.flat[n]), j.flat[n] + offsets[:, 0], k.flat[n] + offsets[:, 1])
    pts = np.column_stack((x[idx[0]], u[idx[1]], u[idx[2]]))
    elem = data["elem_centers_m"].astype(float)
    tau = physics.compute_ct_eikonal_delays(pts, elem, data["c_0p5mm"], x, u, n_steps=64)
    return pts, idx, elem, tau


def perturbation(seed):
    """One fixed unknown, smooth delay screen per anatomy, 80 ns RMS."""
    rng = np.random.default_rng(seed)
    s = signal.convolve2d(rng.normal(size=(16, 16)), np.ones((3, 3)), mode="same")
    return ((s - s.mean()) / s.std() * 80e-9).ravel()


@dataclass
class Shot:
    angle: int
    response: np.ndarray
    demod: np.ndarray
    skull: np.ndarray
    start: np.ndarray
    width: int
    rail: float
    center_mm: list
    outside: float
    bank: np.ndarray | None = None


def prepare(
    head_field, water_field, target_mm, *, head_index=1, pressure=697500.0, rail=None, mismatch=True
):
    """Reduce 2 MHz broadside head and backed-water fields to a reusable channel model.

    Pass two NPZ paths and a target in probe coordinates (depth, anterior, superior).
    Pressure and the positive digitizer rail are in Pa. The head index selects a
    deterministic delay screen. Reconstruction never receives that screen.
    """
    if not np.isfinite(pressure) or pressure <= 0:
        raise ValueError("Expected a positive pressure")
    with (
        np.load(head_field, allow_pickle=False) as dh,
        np.load(water_field, allow_pickle=False) as dw,
    ):
        for key in ("t", "elem_centers_m", "xo", "uo", "amp_unit"):
            if not np.array_equal(dh[key], dw[key]):
                raise ValueError(f"Head and water fields differ in {key}")
        time = dh["t"]
        if (
            time.ndim != 1
            or len(time) < 2
            or not np.allclose(time, np.arange(len(time)) / 150e6, rtol=1.0e-6, atol=1.0e-12)
        ):
            raise ValueError("Expected a 150 MHz recording starting at zero")
        if not np.allclose(dh["elem_centers_m"], physics.element_centers_m(), atol=1.0e-9):
            raise ValueError("Incompatible aperture or channel order")
        pts, idx, elem, tau = site(dh, target_mm)
        rev = (dh["p_elem"] - dw["p_elem"]) * np.float32(pressure / float(dh["amp_unit"]))
        if rev.shape != (256, len(time)) or not np.isfinite(rev).all():
            raise ValueError("Invalid channel data")
        if rail is None:
            in_gate = (time >= 18.0e-6) & (time <= 52.0e-6)
            rail = round(2 * float(np.max(np.abs(rev[:, in_gate]))) / 1000, 2) * 1000
        if not np.isfinite(rail) or rail <= 0:
            raise ValueError("Expected a positive digitizer rail")
        amplitude = dh["tx_amp_0p5mm"][idx].astype(float)
        tx = pressure * amplitude
        trans = amplitude / np.maximum(dw["tx_amp_0p5mm"][idx].astype(float), 1.0e-4)
    skull = signal.resample_poly(rev, 4, 15, axis=1).astype(np.float32)
    tx_time = pts[:, 0] / C
    times = (3 / F0 + tx_time[:, None] + tau) * FS
    # Allocate only samples in the union of the matched filter windows.
    start = np.floor(times.min(axis=0)).astype(int) - 36
    width = int(np.ceil((times - start).max())) + 37
    samples = start[:, None] + np.arange(width)
    gate = (samples >= int(18e-6 * FS)) & (samples < int(52e-6 * FS))
    direct = physics.element_directivity_weights(pts, elem, F0, signed=True)
    r = np.sqrt(pts[:, :1] ** 2 + ((pts[:, None, 1:] - elem[None, :, :]) ** 2).sum(axis=2))
    scale = tx[:, None] * np.minimum(1.5, trans[:, None]) * direct / r
    scale *= np.sqrt(0.0015**2 * 0.001375 * 0.04 * physics.rbc_bsc(F0, hct=0.35))
    bias = perturbation(7300 + head_index) if mismatch else np.zeros(len(elem))

    def pulse(dt):
        return np.exp(-0.5 * (dt / SIGMA) ** 2 + 2j * np.pi * F0 * dt)

    dt = (samples[None, :, :] - times[:, :, None]) / FS
    # k-Wave archives store half peak-to-peak pressure. Circular phasors have
    # unit E|z|², so the real carrier contributes the required 1/2 in power.
    rf = pulse(dt - bias[None, :, None]) * scale[:, :, None]
    window = pulse(dt).conj() * (np.abs(dt) <= 2.5 * SIGMA)
    energy = (np.abs(window) ** 2).sum(axis=2)
    weights = direct / np.abs(direct).sum(axis=1, keepdims=True)
    demod = window * (np.sqrt(2) * weights / energy)[:, :, None]
    outside = 1 - (np.abs(demod) * gate).sum() / np.abs(demod).sum()
    if outside >= 1 or not np.isfinite(outside):
        raise ValueError("The tile lies outside the receive gate")
    demod *= gate
    # Each shared sample is digitized once even when multiple beams use it.
    response = np.concatenate((rf.real, -rf.imag)).reshape(32, -1).astype("f")
    filters = np.concatenate((demod.real, demod.imag)).reshape(32, -1).T.copy().astype("f")
    return Shot(
        0,
        response,
        filters,
        skull,
        start,
        width,
        rail,
        (pts.mean(axis=0) * 1e3).round(4).tolist(),
        float(outside),
        phase_bank(skull),
    )


def dynamics(head, seed, speed, nshots, *, blood_max_m_s=0.008):
    """Continuous subpulse times with independent half-second motion realizations."""
    rng = np.random.default_rng(seed)
    fps = PRF * nshots
    t = np.arange(FRAMES * nshots) / fps

    def move(band):
        freqs = np.array([0.25, 1.12, 1.8, band])
        m = np.dot(
            np.sin(2 * np.pi * t[:, None] * freqs + rng.uniform(0, 2 * np.pi, len(freqs))),
            [0.5, 0.4, 0.25, 0.15],
        )
        return m - m.mean()

    def normalize(m):
        return m * (speed / np.sqrt(np.mean((np.diff(m, axis=0) * fps) ** 2)))

    el = physics.element_centers_m() / 0.017
    a = np.array([move(2.5) for _ in range(4)]).T
    disp = normalize(
        np.dot(a, np.stack([np.ones(256), 0.35 * el[:, 0], 0.35 * el[:, 1], 0.2 * el[:, 0] ** 2]))
    )
    delay = disp * (2e-3 * FS / C)
    brain = normalize(move(3.0)[:, None] + move(2.0)[:, None] * (0.3 * YZ[:, 0] + 0.2 * YZ[:, 1]))
    tissue_rng = np.random.default_rng(41000 + int(head[1:]))
    tissue = (tissue_rng.normal(size=16) + 1j * tissue_rng.normal(size=16)) / np.sqrt(2)
    tissue = tissue[None, :] * np.exp(4j * np.pi * F0 * brain * 1e-3 / C)
    tissue *= np.sqrt(physics.brain_bsc(F0) / (0.04 * physics.rbc_bsc(F0, hct=0.35)))
    # Random phasors at symmetric projected velocities. Retain natural power fluctuations.
    hz = rng.uniform(-1, 1, (16, 48)) * 2 * F0 * blood_max_m_s / C
    phase = rng.uniform(0, 2 * np.pi, hz.shape)
    blood = np.exp(1j * (phase + 2 * np.pi * t[:, None, None] * hz)).sum(axis=2) / np.sqrt(
        hz.shape[1]
    )
    return delay, tissue, blood


def iq(x):
    return (x[:, :16].astype(float) + 1j * x[:, 16:]).T


def channels(z):
    return np.hstack((z.real, z.imag)).astype("f")


def quantize(a, rail, bits):
    step = rail / (1 << (bits - 1))
    q = np.rint(a / step)
    np.clip(q, -(1 << (bits - 1)), (1 << (bits - 1)) - 1, out=q)
    q *= step
    return q


def phase_bank(skull):
    """Bandlimited interpolation at 8 subphases with contiguous fast time per phase."""
    n = skull.shape[1]
    # Channel batches avoid a whole-bank complex Fourier workspace.
    out = np.empty((UP, len(skull), n), np.float32)
    for i in range(0, len(skull), 8):
        q = signal.resample(skull[i : i + 8].astype(float), UP * n, axis=1)
        out[:, i : i + 8] = q.reshape(len(q), n, UP).transpose(2, 0, 1)
    return out


def shifted(bank, loc, frac, width):
    """Six-point Lagrange shift on the oversampled clock, vectorized over channels."""
    phases, n, length = bank.shape
    flat = bank.ravel()
    time = np.arange(width, dtype="i")
    out = np.zeros((*loc.shape, width), dtype=bank.dtype)
    for k in range(-2, 4):
        weight = np.ones_like(frac)
        for j in range(-2, 4):
            if k != j:
                weight *= (frac - j) / (k - j)
        index = ((loc + k) % phases) * (length * n) + (loc + k) // phases
        out += weight[..., None] * flat[index[..., None] + time]
    return out


def rf_replay(shot, delay, tissue, blood, seed, delta=0.10):
    """Matched noise across digitizers and across the paired on/off perturbation."""
    rng = np.random.default_rng(seed)
    sigma = physics.noise_rms_pa(AREA, FS / 2)
    field = channels(tissue + blood)
    increment = channels(blood[:, ACTIVE] * (np.sqrt(1 + delta) - 1))
    active_response = shot.response[np.tile(ACTIVE, 2)]
    bank = shot.bank if shot.bank is not None else phase_bank(shot.skull)
    starts = (shot.start[None, :] - delay) * UP
    base = np.floor(starts).astype("i")
    frac = (starts - base).astype("f")
    if base.min() < 2 or base.max() + shot.width * UP + 3 >= shot.skull.shape[1] * UP:
        raise ValueError("motion outside captured RF")
    loc = base + np.arange(256, dtype="i") * shot.skull.shape[1] * UP
    demod = shot.demod.astype(float)
    output = np.empty((2, 3, 16, len(delay)), complex)
    electronics = np.empty((16, len(delay)), complex)
    peak, clips = 0.0, 0
    for i in range(0, len(delay), 25):
        sub = slice(i, i + 25)
        rf = np.dot(field[sub], shot.response).astype(float)
        extra = np.dot(increment[sub], active_response)
        p = shifted(bank, loc[sub], frac[sub], shot.width)
        rf += p.reshape(len(p), -1)
        thermal = rng.standard_normal(rf.shape, dtype="f") * np.float32(sigma)
        electronics[:, sub] = iq(np.dot(thermal.astype(float), demod))
        rf += thermal
        for state in range(2):
            if state:
                rf += extra
            peak = max(peak, abs(rf.min()), abs(rf.max()))
            clips += np.count_nonzero(abs(rf) >= shot.rail)
            output[state, 0, :, sub] = iq(np.dot(rf, demod))
            for j, bits in enumerate((14, 16), 1):
                output[state, j, :, sub] = iq(np.dot(quantize(rf, shot.rail, bits), demod))
    linear = np.dot(shot.response.astype(float), demod)
    b = iq(np.dot(channels(blood), linear))
    tissue_iq = iq(np.dot(channels(tissue), linear))
    if not (np.isfinite(output).all() and np.isfinite(b).all() and np.isfinite(tissue_iq).all()):
        raise FloatingPointError("Non-finite beamformed samples")
    return (
        output,
        b,
        tissue_iq,
        electronics,
        float(peak / shot.rail),
        float(clips / (2 * len(delay) * shot.width * 256)),
    )


def project(m, adaptive):
    """Temporal projection fitted independently on the input. Return projector and rank."""
    freq = np.fft.fftfreq(FRAMES, 1 / PRF)
    low = np.abs(freq) < (2 * 0.004 * F0 / C)
    if adaptive:
        _, _, vectors = np.linalg.svd(m, full_matrices=False)
        power = abs(np.fft.fft(vectors * np.hanning(FRAMES), axis=1)) ** 2
        stop = np.flatnonzero(power[:, low].sum(axis=1) < 0.5 * power.sum(axis=1))
        rank = min(int(stop[0]) if len(stop) else len(m), len(m) - 2, FRAMES // 4)
        basis = vectors[:rank]
    else:
        basis = np.exp(2j * np.pi * freq[low, None] * np.arange(FRAMES) / PRF) / np.sqrt(FRAMES)
        rank = len(basis)

    def remove(x):
        return x - np.dot(np.dot(x, basis.conj().T), basis)

    return remove, rank


def power(m):
    return float(np.mean(np.abs(m[ACTIVE]) ** 2))


def assess(pulses, seed):
    """Measure total PD, linear components under the fitted projector, and ADC covariance."""
    full, blood, tissue, thermal, peaks, clips = zip(*pulses)
    x = np.mean(full, axis=0)
    b = np.mean(blood, axis=0)
    tissue = np.mean(tissue, axis=0)
    clutter = x[0, 0] - b - np.mean(thermal, axis=0)
    # Generous shortcut: supply the actual beamformed AC error scale per pixel.
    # Share the synthetic noise across OFF and ON, as in the historical model.
    rng = np.random.default_rng(seed + 27)
    z = (rng.normal(size=b.shape) + 1j * rng.normal(size=b.shape)) / np.sqrt(2)
    arms = [(bits, x[:, j]) for j, bits in enumerate(BITS)]
    for j in [1, 2]:
        rms = np.std(x[0, j] - x[0, 0], axis=1, keepdims=True)
        arms.append((BITS[j] + "g", x[:, 0] + z * rms))
    out = {}
    for bits, frames in arms:
        j = BITS.index(bits.rstrip("g"))
        error = np.array([u[0, j] - u[0, 0] for u in full])
        denom = np.mean(abs(error) ** 2)
        err_ratio = float(np.mean(abs(error.mean(axis=0)) ** 2) / denom) if denom > 0 else None
        for method in ("adaptive", "fixed"):
            off, on = frames
            f0, r0 = project(off, method == "adaptive")
            f1, r1 = project(on, method == "adaptive")
            p0, p1 = f0(off), f1(on)
            out[bits + "_" + method] = dict(
                off=power(p0),
                on=power(p1),
                rank=r0,
                rank_on=r1,
                frozen_on=power(f0(on)),
                cell_power=(abs(p0[ACTIVE]) ** 2).mean(axis=1).tolist(),
                blood=power(f0(b)),
                blood_in=power(b),
                tissue=power(f0(tissue)),
                clutter=power(f0(clutter)),
                background=power(f0(x[0, 0] - b)),
                adc_error=power(f0(off - x[0, 0])),
                raw_error=power(off - x[0, 0]),
                compound_error_ratio=err_ratio,
            )
    return dict(peak_ratio=max(peaks), clipping=float(np.mean(clips)), arms=out)


def save(shot, path):
    """Save only the numerical model. Rebuild the interpolation bank on load."""
    keys = ("response", "demod", "skull", "start", "width", "rail", "center_mm", "outside")
    np.savez_compressed(path, **{k: getattr(shot, k) for k in keys})


def load(path):
    """Load a broadside shot from an NPZ file containing numeric arrays."""
    with np.load(path, allow_pickle=False) as a:
        shot = Shot(
            0,
            a["response"],
            a["demod"],
            a["skull"],
            a["start"],
            int(a["width"]),
            float(a["rail"]),
            a["center_mm"].tolist(),
            float(a["outside"]),
        )
    if (
        shot.width < 1
        or shot.response.shape != (32, 256 * shot.width)
        or shot.demod.shape != shot.response.T.shape
        or shot.start.shape != (256,)
        or shot.skull.ndim != 2
        or shot.skull.shape[0] != 256
        or not np.isfinite(shot.rail)
        or shot.rail <= 0
    ):
        raise ValueError("Invalid channel model")
    shot.bank = phase_bank(shot.skull)
    return shot
