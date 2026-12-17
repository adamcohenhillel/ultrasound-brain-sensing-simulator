"""Recompute the H1 data underlying the filter and detection plots."""

import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from twsim import detection as d
from twsim import detection_stats as stats
from twsim import receiver as r

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE.parent / "results" / name).open() as file:
        return [row for row in csv.DictReader(file) if row["head"] == "H1"]


def compare_filters(shot):
    """Use 32 matched pairs per motion level for the 16-bit comparison."""
    for row in rows("revision/repeat_filter.csv"):
        speed = float(row["speed_mm_s"])
        scores = np.empty((32, 2, 2))
        for index in range(len(scores)):
            seed = 3_010_000 + 100 * index
            draws = r.dynamics("H1", seed, speed, 1)
            frames = r.rf_replay(shot, *draws, seed + 1)[0][:, 2]
            fixed, _ = r.project(frames[0], False)
            for state, iq in enumerate(frames):
                adaptive, _ = r.project(iq, True)
                scores[index, :, state] = r.power(fixed(iq * d.WINDOW)), r.power(adaptive(iq))
        baseline = scores[:, :, 0]
        effect = (scores[:, :, 1] - baseline).mean(axis=0) / baseline.std(axis=0, ddof=1)
        print(
            f"{speed:.2f} mm/s   tapered d = {effect[0]:.6f}   adaptive d = {effect[1]:.6f}",
            flush=True,
        )
        expected = [float(row[key]) for key in ("taper_d", "adaptive_d")]
        np.testing.assert_allclose(effect, expected, rtol=1.0e-4, atol=1.0e-6)


def filtered_power(iq):
    """Apply the same tapered high-pass score to each set of four time series."""
    z = np.fft.fft(iq * d.WINDOW, axis=-1) / r.FRAMES
    return (abs(z[..., d.PASS]) ** 2).sum(axis=-1).mean(axis=-1)


def detection_stages(shot):
    """Hold clip assignments fixed while adding spatial mixing and receiver noise."""
    linear = np.dot(shot.response.astype(float), shot.demod.astype(float))
    targets = np.tile(r.ACTIVE, 2)
    gain = 1 + np.asarray(d.DOSES) / 100
    values = np.empty((60, 4, len(gain)))
    for index in range(len(values)):
        seed = 7_010_000 + 100 * index
        draws = r.dynamics("H1", seed, 0.30, 1)
        blood = draws[2]
        direct = blood.T[r.ACTIVE]
        values[index, 0] = (abs(direct) ** 2).mean() * gain
        values[index, 1] = filtered_power(direct) * gain
        field = r.channels(blood)
        rest = r.iq(np.dot(field[:, ~targets], linear[~targets]))[r.ACTIVE]
        part = r.iq(np.dot(field[:, targets], linear[targets]))[r.ACTIVE]
        values[index, 2] = filtered_power(rest + np.sqrt(gain[:, None, None]) * part)
        iq, _ = d.sweep(shot, *draws, seed + 1)
        values[index, 3] = filtered_power(iq[:, r.ACTIVE])

    rates = stats.curves(values, stats.samples(len(values), 1))
    table = {int(row["dose_pct"]): row for row in rows("detection/blood_reference.csv")}
    print("Power change      direct   tapered    mixed   receiver")
    keys = ("direct", "direct_taper", "mixed_taper", "receiver_taper")
    for dose, rate in zip(d.DOSES, rates.T, strict=True):
        print(f"{dose:>11}%   " + " ".join(f"{v:>8.2%}" for v in rate))
        expected = [float(table[dose][key]) for key in keys]
        np.testing.assert_allclose(rate, expected, atol=1 / stats.TRIALS, rtol=0)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        shot = r.load(HERE / "h1_receiver.npz")
        compare_filters(shot)
        detection_stages(shot)
    print("H1 filter responses and detection rates verified.")
