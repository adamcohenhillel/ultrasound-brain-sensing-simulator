"""Plane-wave scattering and finite-aperture pulse echoes through a parallel plate.

Bone uses velocity damping. All inputs are in SI units unless specified.
The plate is laterally infinite. The surrounding medium is uniform on both sides.
"""

from dataclasses import dataclass

import numpy as np
from scipy import fft

from . import physics
from . import receiver as r

CP = 2800.0
CS = 0.55 * CP
RHO = 1900.0
RHO_F = 1000.0
GAMMA = 2 * CP * (26.6 * 100 * np.log(10) / 20)
PRESSURE = 697500.0
DEPTH = 0.030
GAP = 0.008
BACK = 0.60
PITCH = 0.00225
SIDE = 0.002
STEP = 0.0001875
CENTERS = ((0.0, 0.0), (0.006, 0.00375))


def scatter(f, s, h, cs, gamma=GAMMA):
    """Pressure reflection and transmission, exp(-i omega t), s = sin(incidence).

    Match normal displacement, normal traction and (in the solid) zero surface
    shear traction. Units of wavenumber and density are k_fluid and rho_fluid.
    The two backward potentials are referenced to the exit face.
    """
    s = np.asarray(s, float)
    w = 2 * np.pi * f
    damp = 1 + 1j * gamma / w
    rho = RHO / RHO_F * damp
    m = RHO / RHO_F * (cs / r.C) ** 2
    a = np.sqrt(1 - s * s)
    p = np.sqrt((r.C / CP) ** 2 * damp - s * s)
    ep = np.exp(1j * p * w * h / r.C)
    n = 6 if cs else 4
    matrix = np.zeros((*s.shape, n, n), dtype=complex)
    rhs = np.zeros((*s.shape, n, 1), dtype=complex)
    # Entrance and exit displacement equations divided by i.
    matrix[..., 0, 0], rhs[..., 0, 0] = a, a
    matrix[..., 0, 1], matrix[..., 0, 2] = p, -p * ep
    matrix[..., 2, 1], matrix[..., 2, 2], matrix[..., 2, -1] = p * ep, -p, -a
    normal = -rho + 2 * m * s**2
    matrix[..., 1, 0], rhs[..., 1, 0] = 1, -1
    matrix[..., 1, 1], matrix[..., 1, 2] = normal, normal * ep
    matrix[..., 3, 1], matrix[..., 3, 2], matrix[..., 3, -1] = normal * ep, normal, 1
    if cs:
        q = np.sqrt((r.C / cs) ** 2 * damp - s * s)
        eq = np.exp(1j * q * w * h / r.C)
        for row, left, right in ((0, 1, eq), (2, eq, 1)):
            matrix[..., row, 3], matrix[..., row, 4] = s * left, s * right
            matrix[..., row + 1, 3] = -2 * m * s * q * left
            matrix[..., row + 1, 4] = 2 * m * s * q * right
        for row, left, right, u, v in ((4, 1, ep, 1, eq), (5, ep, 1, eq, 1)):
            matrix[..., row, 1], matrix[..., row, 2] = -2 * s * p * left, 2 * s * p * right
            matrix[..., row, 3], matrix[..., row, 4] = (q * q - s * s) * u, (q * q - s * s) * v
    sol = np.linalg.solve(matrix, rhs)[..., 0]
    return sol[..., 0], sol[..., -1]


@dataclass(frozen=True)
class Sampling:
    half_grid: int = 384
    samples: int = 3840
    angles: int = 1024
    stop: float = 0.96


def _roll(x):
    return 0.5 + 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0))


def _index(points):
    idx = np.rint(np.abs(points) / STEP).astype(int)
    np.testing.assert_allclose(idx * STEP, abs(points), atol=1e-12)
    return tuple(np.moveaxis(idx, -1, 0))


class Aperture:
    """Sample the even angular spectra by 2D cosine transforms on a quadrant."""

    def __init__(self, grid):
        self.grid = grid
        self.period = 2 * grid.half_grid * STEP
        freq = np.arange(grid.half_grid + 1) / self.period
        self.kt = 2 * np.pi * np.hypot(freq[:, None], freq)
        element = np.sinc(SIDE * freq)
        # Uniform prescribed outgoing face pressure. Average the return over
        # each square element. Separate factor for each transverse direction.
        centers = (np.arange(16) - 7.5) * PITCH
        source = SIDE * element * np.cos(2 * np.pi * freq[:, None] * centers).sum(axis=1)
        self.tx = np.outer(source, source)
        self.rx = np.outer(element, element)
        self.face = _index(physics.element_centers_m())
        sites = np.array(CENTERS)[:, None, :] + r.YZ[None, :, :] * 0.0015
        self.sites = _index(sites)
        self.offsets = _index(sites[:, :, None] - physics.element_centers_m())

    def fields(self, f, h, cs, gap=GAP, back=BACK):
        """Single-frequency incident skull echo, target pressure and reciprocal Green function."""
        k = 2 * np.pi * f / r.C
        stop = self.grid.stop
        s = np.linspace(0.0, stop, self.grid.angles + 1)
        refl, trans = scatter(f, s, h, cs)
        cz = np.sqrt(1 - s**2)
        # Soft-tissue amplitude loss along the ray. Keep the same path law in both arms.
        alpha = 6.8032 * (f / 1e6) ** 1.3
        phase = 1j * k * cz - alpha / cz
        loop = refl * np.exp(2 * gap * phase)
        feedback = 1 / (1 - back * loop)
        taper = _roll((s - (stop - 0.12)) / 0.12)
        forward = taper * trans * np.exp((DEPTH - h) * phase) * feedback
        echo = taper * loop * feedback
        # Weyl expansion of exp(ikr)/r for a point source, averaged on reception.
        point = forward * (2j * np.pi / (k * cz))
        n = min(int(np.ceil(f * self.period / r.C * stop)) + 1, len(self.kt))
        cut = np.s_[:n, :n]
        radial = self.kt[cut] / k
        buf = np.zeros_like(self.kt, dtype=complex)

        def sample(kernel, aperture, where):
            buf[cut] = aperture * np.interp(radial, s, kernel, right=0.0)
            return fft.dctn(buf, type=1, workers=1)[where] / self.period**2

        return (
            sample(echo, self.tx[cut] * self.rx[cut], self.face),
            sample(forward, self.tx[cut], self.sites),
            sample(point, self.rx[cut], self.offsets),
        )


def spectra(h, cs, grid=Sampling(), gap=GAP, back=BACK):
    """One pulse across the aperture, one Born scatter per site and a separate return."""
    ap = Aperture(grid)
    f = np.fft.rfftfreq(grid.samples, 1 / r.FS)
    bins = np.flatnonzero((f >= 0.05e6) & (f < 4.2e6))
    freq = f[bins]
    if grid.stop * freq.max() / r.C >= 0.5 / STEP:
        raise ValueError("spatial sampling too coarse for pulse")
    # Positive part of a Gaussian analytic pulse. Taper the small band edges.
    window = _roll((0.3e6 - freq) / 0.25e6) * _roll((freq - 3.8e6) / 0.4e6)
    pulse = PRESSURE * r.SIGMA * np.sqrt(2 * np.pi) * r.FS * window
    pulse *= np.exp(-0.5 * (2 * np.pi * r.SIGMA * (freq - r.F0)) ** 2)
    pulse = pulse * np.exp(-2j * np.pi * freq * 3 / r.F0)
    echo = np.zeros((256, grid.samples), complex)
    pair = np.empty((len(CENTERS), 16, 256, len(bins)), complex)
    for i, j in enumerate(bins):
        sk, tx, rx = ap.fields(f[j], h, cs, gap, back)
        # Conjugate to the positive-time convention of NumPy's inverse transform.
        echo[:, j] = pulse[i] * sk.conj()
        pair[:, :, :, i] = pulse[i] * (tx[:, :, None] * rx).conj()
    return fft.ifft(echo, axis=1).real.copy(), pair, bins


def make_shot(echo, pair, bins, h, target, *, rail=200000.0, mismatch=True):
    """Build a twsim Shot with nominal, shear-blind longitudinal receive times."""
    center = np.array(CENTERS[target])
    points = np.column_stack((np.full(16, DEPTH), center + 0.0015 * r.YZ))
    elem = physics.element_centers_m()
    distance = np.linalg.norm(points[:, None, 1:] - elem, axis=2)
    direct = physics.element_directivity_weights(points, elem, r.F0, signed=True)
    # Straight-ray time integrated over the fixed fluid and bone fractions.
    t0 = (DEPTH - h) / r.C + h / CP
    times = (3 / r.F0 + t0 * (1 + np.hypot(1, distance / DEPTH))) * r.FS
    start = np.floor(times.min(axis=0)).astype(int) - 36
    width = int(np.ceil((times - start).max())) + 37
    samples = start[:, None] + np.arange(width)
    if samples.min() < 18e-6 * r.FS or samples.max() >= 52e-6 * r.FS:
        raise ValueError("matched window outside receive gate")
    dt = (samples[None] - times[:, :, None]) / r.FS
    template = np.exp(-0.5 * (dt / r.SIGMA) ** 2 - 2j * np.pi * r.F0 * dt) * (
        abs(dt) <= 2.5 * r.SIGMA
    )
    weights = direct / np.abs(direct).sum(axis=1, keepdims=True)
    demod = template * (np.sqrt(2) * weights / (abs(template) ** 2).sum(axis=2))[:, :, None]
    filters = np.concatenate((demod.real, demod.imag)).reshape(32, -1).T.copy().astype("f")
    # Apply the same unobserved delay error in both arms. Build one site at
    # a time to keep the inverse transform workspace small.
    nt = echo.shape[1]
    bias = r.perturbation(7301) if mismatch else np.zeros(256)
    delay = np.exp(-2j * np.pi * bias[:, None] * bins * r.FS / nt)
    gain = np.sqrt(0.0015**2 * 0.001375 * 0.04 * physics.rbc_bsc(r.F0, hct=0.35))
    spec = np.zeros((256, nt), complex)
    rf = np.empty((16, 256, width), complex)
    for i, source in enumerate(pair[target]):
        spec[:, bins] = source * delay
        rf[i] = np.take_along_axis(fft.ifft(spec, axis=1), samples, axis=1) * gain
    response = np.concatenate((rf.real, -rf.imag)).reshape(32, -1).astype("f")
    skull = echo.astype("f")
    return r.Shot(
        0,
        response,
        filters,
        skull,
        start,
        width,
        rail,
        (points.mean(axis=0) * 1000).tolist(),
        0.0,
        r.phase_bank(skull),
    )
