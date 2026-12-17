"""Receive-only spatial unmixing and per-element calibration on digitized data."""

from dataclasses import replace

import numpy as np

from . import detection as d
from . import receiver as r

METHODS = ("band", "spatial", "calibrated", "both")
SPEEDS = (0.3, 0.45, 1.0)
DOSES = (0, 10, 100, 400, 100)
# A rotation-symmetric four-site ring immediately outside the target.
NEAR = np.isin(np.arange(16), [1, 7, 8, 14])
PATCHES = [r.ACTIVE] * 4 + [NEAR]
CENTRAL = np.tile(r.ACTIVE, 2)


def calibration(shot, head, seed):
    """Acquire two independent 0.5 s records. Average 10 ms blocks before fitting."""
    samples = shot.start[:, None] + np.arange(shot.width)
    gate = (samples >= int(18e-6 * r.FS)) & (samples < int(52e-6 * r.FS))
    records = []

    def collect(block):
        records.append(block.reshape(-1, 5, 256, shot.width).mean(axis=1) * gate)

    for j, speed in enumerate((0.3, 1.0)):
        s = seed + 100 * j
        d.sweep(shot, *r.dynamics(head, s, speed, 1), s + 1, doses=(0,), capture=collect)
    return np.concatenate(records).transpose(1, 0, 2)


def reject(templates, records, rank, side):
    """Fit the first fast-time right singular vectors in square groups of elements."""
    out = templates.copy().reshape(256, -1, 32)
    if records.shape != (256, 100, out.shape[1]):
        raise ValueError("need two full calibration clips")
    groups = np.arange(256).reshape(16 // side, side, 16 // side, side).transpose(0, 2, 1, 3)
    for group in groups.reshape(-1, side * side):
        x = out[group].reshape(-1, 32)
        block = records[group].transpose(1, 0, 2).reshape(100, -1)
        # Short Gram matrix. Restrict to numerically resolved modes.
        e, u = np.linalg.eigh(np.dot(block, block.T))
        if e[-rank] <= e[-1] * 1.0e-12:
            raise ValueError("calibration rank unresolved")
        basis = np.dot(u[:, -rank:].T, block) / np.sqrt(e[-rank:, None])
        x -= np.dot(basis.T, np.dot(basis, x))
        out[group] = x.reshape(len(group), -1, 32)
    return out.reshape(templates.shape)


def unmix(templates, ridge):
    """Regularized inverse on unit columns. Return each to its original scale."""
    norms = np.linalg.norm(templates, axis=0)
    design = templates / norms
    gram = np.dot(design.T, design)
    return np.linalg.solve(gram + ridge * np.eye(32), design.T).T * norms


def design(demod, records, rank=4, ridge=0.1, side=1):
    """Only nominal receive templates and calibration data enter the weights."""
    base = demod.astype(float)
    clean = reject(base, records, rank, side)
    return [
        base[:, CENTRAL],
        unmix(base, ridge)[:, CENTRAL],
        clean[:, CENTRAL],
        unmix(clean, ridge)[:, CENTRAL],
    ]


def pack(filters):
    # The receiver's 16 complex outputs now hold four sites for each of four methods.
    return np.concatenate(
        [f[:, part] for part in (slice(4), slice(4, None)) for f in filters], axis=1
    )


def transfer(response, filters):
    """Squared transfer diagnostics only. Never use the hidden response to fit."""
    values = []
    for f in filters:
        energy = np.sum(np.dot(response.astype(float), f) ** 2, axis=1)
        values.append(
            [
                energy[CENTRAL].sum(),
                energy[~CENTRAL].sum(),
                energy[np.tile(NEAR, 2)].sum(),
                np.sum(f**2),
            ]
        )
    return np.array(values)


def replay(shot, weights, dynamics, seed):
    iq, peak = d.sweep(replace(shot, demod=weights), *dynamics, seed, doses=DOSES, sites=PATCHES)
    z = np.fft.fft(iq * d.WINDOW, axis=-1) / r.FRAMES
    ps = (abs(z[:, :, d.BAND]) ** 2).sum(axis=2)
    scores = ps.reshape(len(DOSES), 4, 4).mean(axis=2).T
    return scores, peak, iq
