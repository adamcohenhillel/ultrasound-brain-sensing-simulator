"""Recalculate the plate study from saved clips or regenerate paired waveforms."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import t
from threadpoolctl import threadpool_limits

from twsim import detection as d
from twsim import detection_stats as stats
from twsim import isolation as iso
from twsim import receiver as r
from twsim import shear

TABLE = Path(__file__).resolve().parents[1] / "results/shear/clips.csv"
CONDITIONS = ("steady", "doubling", "motion")
MODELS = ("fluid", "elastic")


def load():
    blocks = {}
    with TABLE.open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["series"], float(row["plate_mm"]), row["target"]
            group = blocks.setdefault(key, {})
            block = int(row["block"])
            if block not in group:
                group[block] = np.full((2, 16, 3, 4), np.nan)
            slot = group[block][
                MODELS.index(row["model"]), int(row["clip"]), CONDITIONS.index(row["condition"])
            ]
            if not np.isnan(slot).all():
                raise ValueError("duplicate measurement")
            slot[:] = [float(row[c]) for c in ("baseline", "spatial", "calibrated", "combined")]
    if any(not np.isfinite(x).all() for group in blocks.values() for x in group.values()):
        raise ValueError("incomplete clip data")
    return blocks


def comparison(block, clips, off, on):
    """Keep the ten distinct clip IDs in their slots when swapping speeds."""
    ids = stats.samples(16, 1, split=block + 30)
    values = np.empty((2, 4))
    for arm, data in enumerate(clips):
        for m in range(4):
            left = data[ids[:, :5], off, m]
            right = data[ids[:, 5:], on, m]
            values[arm, m] = stats.detect(left, right).mean()
    return values * 100


def rates(block, clips):
    return np.stack([comparison(block, clips, 0, c) for c in range(3)], axis=1)


def summarize(group, condition="motion"):
    off, on = (2, 0) if condition == "reverse" else (0, CONDITIONS.index(condition))
    a = np.stack([comparison(b, clips, off, on) for b, clips in sorted(group.items())])
    # Benefit is a reduction in false calls or an increase in true calls.
    benefit = (a[:, :, 0] - a[:, :, 2]) * (-1 if condition == "doubling" else 1)
    paired = benefit[:, 1] - benefit[:, 0]
    radius = t.ppf(0.975, len(paired) - 1) * paired.std(ddof=1) / np.sqrt(len(paired))
    mean = paired.mean()
    return a.mean(axis=0)[:, ::2], np.array([mean, mean - radius, mean + radius])


def regenerate(key, block):
    """Synthesize the same virtual plate on each side of a paired comparison."""
    series, mm, target = key
    sampling = shear.Sampling(576, 5120, 4096) if series == "fine" else shear.Sampling()
    gap = 0.010 if series == "gap" else shear.GAP
    seed = 61_200_000 + 10_000 * block
    clips = np.empty((2, 16, 3, 4))
    for arm, cs in enumerate((0.0, shear.CS)):
        fields = shear.spectra(mm / 1000, cs, sampling, gap)
        shot = shear.make_shot(*fields, h=mm / 1000, target=int(target == "offset"))
        del fields
        # H1 specifies the seed of the tissue pattern. No anatomical data are loaded.
        records = iso.calibration(shot, "H1", seed)
        configured = replace(shot, demod=iso.pack(iso.design(shot.demod, records)))
        for j in range(16):
            first = seed + 1000 + 10 * j
            for speed, doses, ix in ((0.30, (0, 100), slice(0, 2)), (0.45, (0,), slice(2, 3))):
                iq, _ = d.sweep(
                    configured, *r.dynamics("H1", first, speed, 1), first + 1, doses=doses
                )
                z = np.fft.fft(iq * d.WINDOW, axis=-1) / r.FRAMES
                power = (abs(z[:, :, d.BAND]) ** 2).sum(axis=2)
                clips[arm, j, ix] = power.reshape(len(doses), 4, 4).mean(axis=2)
    return clips


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--condition", choices=(*CONDITIONS, "reverse"), default="motion")
    cli.add_argument(
        "--replay",
        choices=("one", "all"),
        help="Recompute paired RF waveforms for one block or the entire study",
    )
    args = cli.parse_args()
    blocks = load()
    if args.replay:
        for key, group in sorted(blocks.items()):
            for b, clips in sorted(group.items()):
                if args.replay == "one" and (key, b) != (("primary", 1.5, "center"), 0):
                    continue
                fresh = regenerate(key, b)
                error = np.max(abs(rates(b, fresh) - rates(b, clips)))
                print(key, b, "maximum difference in percentage points", error, flush=True)
                np.testing.assert_allclose(
                    rates(b, fresh), rates(b, clips), atol=100 / stats.TRIALS, rtol=0
                )
    print(
        "Rates (%) before and after calibration. Shift in benefit (percentage points, 95% interval)."
    )
    print("Series    Plate  Target       Fluid          Elastic          Shift")
    for key, group in sorted(blocks.items()):
        means, shift = summarize(group, args.condition)
        a, b, c, e = means.ravel()
        print(
            f"{key[0]:9} {key[1]:.1f}   {key[2]:6}   {a:5.2f} → {b:5.2f}   "
            f"{c:5.2f} → {e:5.2f}   {shift[0]:+6.2f} [{shift[1]:+.2f}, {shift[2]:+.2f}]"
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
