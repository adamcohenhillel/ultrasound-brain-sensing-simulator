"""Recompute the paper's H1 five-second comparisons from a saved 2 MHz shot."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from twsim import detection_stats as stats
from twsim import isolation as iso
from twsim import receiver as r

HERE = Path(__file__).resolve().parent
SEED = 13010000
CASES = ("null", "target10", "target100", "target400", "neighbor100")
CONDITIONS = {
    "low": (0, 0),
    "mid": (1, 1),
    "high": (2, 2),
    "up": (0, 1),
    "down": (1, 0),
    "surge": (0, 2),
    "fall": (2, 0),
}


def simulate(count):
    shot = r.load(HERE / "h1_receiver.npz")
    records = iso.calibration(shot, "H1", SEED + 8000)
    weights = iso.pack(iso.design(shot.demod, records))
    values = np.empty((count, 3, 4, 5))
    for j in range(count):
        seed = SEED + 100 * j
        for k, speed in enumerate(iso.SPEEDS):
            draws = r.dynamics("H1", seed, speed, 1)
            values[j, k], _, _ = iso.replay(shot, weights, draws, seed + 1)
        if (j + 1) % 5 == 0:
            print(f"{j + 1}/{count} draws at each motion level", flush=True)
    return values


def compare(values):
    ids = stats.samples(len(values), 1)
    return {
        key: stats.curves(values[:, task], ids, values[:, rest])
        for key, (rest, task) in CONDITIONS.items()
    }


def verify(rates):
    table = HERE.parent / "results/isolation/rates.csv"
    with table.open() as f:
        reference = {
            (v["condition"], v["method"], v["case"]): float(v["rate"])
            for v in csv.DictReader(f)
            if v["head"] == "H1" and v["condition"] in CONDITIONS
        }
    diffs = [
        abs(arr[i, j] - reference[case, method, dose])
        for case, arr in rates.items()
        for i, method in enumerate(iso.METHODS)
        for j, dose in enumerate(CASES)
    ]
    print(f"{len(diffs)} rates checked. Largest absolute discrepancy {max(diffs):.8f}")
    # Different floating-point libraries can move a few samples across ADC thresholds.
    if max(diffs) > 1 / stats.TRIALS:
        raise ValueError("Difference exceeds one resampled grouping. Check versions and platform.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="one draw at each speed, no rates")
    args = parser.parse_args()
    start = time.monotonic()
    with threadpool_limits(limits=1):
        values = simulate(1 if args.pilot else 30)
    if not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError("invalid powers")
    if not args.pilot:
        with threadpool_limits(limits=1):
            rates = compare(values)
        print("H1 only. Entries are fractions of positive trials.")
        print("Condition         " + " ".join(f"{m:>11}" for m in iso.METHODS))
        for name, k, j in [
            ("No change", "low", 0),
            ("Motion rises", "up", 0),
            ("Target +10%", "low", 1),
            ("Target +100%", "mid", 2),
        ]:
            print(f"{name:17} " + " ".join(f"{v:11.5f}" for v in rates[k][:, j]))
        verify(rates)
    print(f"Elapsed {time.monotonic() - start:.2f} s")
