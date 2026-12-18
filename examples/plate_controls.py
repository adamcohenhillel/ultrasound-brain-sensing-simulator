"""Check target loss and the effect of test-sample rounding in the selected repeat."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import shear_check as study
from threadpoolctl import threadpool_limits

from twsim import detection as d
from twsim import isolation as iso
from twsim import receiver as r
from twsim import shear

DIRECTORY = study.TABLE.parent
REPEAT = ("fine", 4.0, "offset")


def power(iq):
    z = np.fft.fft(iq * d.WINDOW, axis=-1) / r.FRAMES
    return (abs(z[:, d.BAND]) ** 2).sum(axis=1).reshape(4, 4).mean(axis=1)


def generate(destination, group):
    """Freeze weights fitted at 16 bits. Tap identical test samples before rounding."""
    grid = shear.Sampling(576, 5120, 4096)
    with destination.open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            ["block", "model", "clip", "condition", "baseline", "spatial", "calibrated", "combined"]
        )
        for arm, cs in enumerate((0.0, shear.CS)):
            fields = shear.spectra(0.004, cs, grid)
            shot = shear.make_shot(*fields, h=0.004, target=1)
            del fields
            for block, reference in sorted(group.items()):
                seed = 61_200_000 + 10_000 * block
                records = iso.calibration(shot, "H1", seed)
                weights = iso.design(shot.demod, records)
                configured = replace(shot, demod=iso.pack(weights))
                for j in range(16):
                    first = seed + 1000 + 10 * j
                    for speed, condition in ((0.30, 0), (0.45, 2)):
                        raw = []

                        def observe(a, result=raw, demod=configured.demod):
                            result.append(r.iq(np.dot(a, demod)))

                        iq, _ = d.sweep(
                            configured,
                            *r.dynamics("H1", first, speed, 1),
                            first + 1,
                            doses=(0,),
                            capture_analog=observe,
                        )
                        np.testing.assert_allclose(
                            power(iq[0]), reference[arm, j, condition], rtol=1e-5, atol=1e-12
                        )
                        row = power(np.concatenate(raw, axis=1))
                        out.writerow(
                            [block, study.MODELS[arm], j, study.CONDITIONS[condition], *row]
                        )
                print(study.MODELS[arm], block, "checked", flush=True)
                f.flush()


def unrounded(path, group):
    # Only unchanged-blood clips exist in this control. Keep the unmeasured
    # doubling condition missing so it cannot silently enter a comparison.
    out = {b: np.full_like(x, np.nan) for b, x in group.items()}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            b, arm, j = int(row["block"]), study.MODELS.index(row["model"]), int(row["clip"])
            c = study.CONDITIONS.index(row["condition"])
            slot = out[b][arm, j, c]
            if c == 1 or not np.isnan(slot).all():
                raise ValueError("unexpected or duplicate unrounded score")
            slot[:] = [float(row[k]) for k in ("baseline", "spatial", "calibrated", "combined")]
    if not all(np.isfinite(x[:, :, ::2]).all() for x in out.values()):
        raise ValueError("missing unrounded score")
    return out


def retention(groups):
    records = {}
    with (DIRECTORY / "transfer.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["series"], float(row["plate_mm"]), row["target"]
            index = key, int(row["block"]), row["model"], row["method"]
            records[index] = float(row["target_gain"]), float(row["noise_gain"])
    print("After calibration (% of original gain). Each pair gives fluid then elastic.")
    for key, group in sorted(groups.items()):
        ratios = []
        for b in group:
            pair = []
            for model in study.MODELS:
                a, n = records[key, b, model, "baseline"]
                c, m = records[key, b, model, "calibrated"]
                pair.append([c / a, (c / m) / (a / n)])
            ratios.append(pair)
        gain, normalized = 100 * np.mean(ratios, axis=0).T
        print(
            *key, "target", gain.round(2), "target per unit white-noise gain", normalized.round(2)
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--regenerate",
        type=Path,
        metavar="NEW_CSV",
        help="Rebuild 12 paired blocks and write unrounded scores to a new file",
    )
    args = cli.parse_args()
    groups = study.load()
    retention(groups)
    group = groups[REPEAT]
    if args.regenerate:
        generate(args.regenerate, group)
    analog = unrounded(args.regenerate or DIRECTORY / "unrounded.csv", group)
    print("4 mm offset repeat. Each row gives baseline and calibrated false calls (%) in each arm.")
    for name, data in (("16-bit", group), ("before rounding", analog)):
        for direction in ("motion", "reverse"):
            means, shift = study.summarize(data, direction)
            print(
                name,
                direction,
                means.ravel().round(2),
                "change in benefit and interval",
                shift.round(2),
            )
        power_by_speed = np.stack(list(data.values())).mean(axis=(0, 2))
        print(
            "Calibrated fast / slow mean power",
            (power_by_speed[:, 2, 2] / power_by_speed[:, 0, 2]).round(4),
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
