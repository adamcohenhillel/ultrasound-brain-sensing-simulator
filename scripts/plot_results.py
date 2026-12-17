"""Rebuild Figures 3–5 from the published, per-head simulation results."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper" / "figures"
HEADS = tuple(f"H{i}" for i in range(1, 21))
INK, TEAL, ORANGE, BLUE, GRAY = "#122F44", "#00776B", "#B65124", "#405D9B", "#405568"


def read_table(name):
    with (ROOT / "results" / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, name, padding=0.04):
    fig.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight",
        pad_inches=padding,
        metadata={"CreationDate": None, "Creator": "twsim", "Producer": None},
    )
    plt.close(fig)


def repeat_filter():
    """Figure 3. Subtract adaptive response from tapered response within each head."""
    delta = {
        (row["head"], float(row["speed_mm_s"])): float(row["taper_d"]) - float(row["adaptive_d"])
        for row in read_table("revision/repeat_filter.csv")
    }
    x = np.arange(1, len(HEADS) + 1)
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 3.15), sharex=True, layout="constrained")
    for ax, speed, label in zip(axes, (0.30, 1.00), "AB"):
        values = [delta[head, speed] for head in HEADS]
        ax.axhline(0, color=INK, lw=0.9)
        ax.bar(x, values, color=[TEAL if v >= 0 else ORANGE for v in values], width=0.65)
        ax.set_xticks(x)
        ax.set_title(f"{label}    Motion at {speed:.2f} mm/s RMS", loc="left")
        ax.set_ylabel("Change in d")
        ax.margins(x=0.025, y=0.18)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.45, color="#DDE4E7")
    axes[1].set_xlabel("Simulated head")
    save(fig, "repeat_filter", padding=0.05)


def blood_reference():
    """Figure 4. Average detection rates over the same 20 heads at every stage."""
    rows = read_table("detection/blood_reference.csv")
    rates = {(row["head"], int(row["dose_pct"])): row for row in rows}
    doses = sorted({dose for head, dose in rates})
    curves = [
        ("direct", "Four blood sites", INK, "o"),
        ("direct_taper", "After filtering", ORANGE, "^"),
        ("mixed_taper", "After spatial mixing and filtering", BLUE, "s"),
        ("receiver_taper", "Complete receiver", TEAL, "D"),
    ]
    fig, ax = plt.subplots(figsize=(7.1, 3.05), layout="constrained")
    ax.set_xscale("symlog", linthresh=10, linscale=0.26)
    ticks = [0, 10, 25, 50, 100, 200, 400]
    ax.set_xticks(ticks, labels=[str(i) for i in ticks])
    ax.minorticks_off()
    ax.set_ylim(-3, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.axhline(80, color=GRAY, ls="--", lw=0.8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDE4E7", lw=0.4)
    ax.set_xlabel("Imposed power increase (%)")
    for column, label, color, marker in curves:
        means = [np.mean([float(rates[h, dose][column]) for h in HEADS]) for dose in doses]
        ax.plot(
            doses,
            np.asarray(means) * 100,
            label=label,
            color=color,
            marker=marker,
            lw=1.45,
            ms=4,
            mfc="white",
            mew=1.15,
        )
    ax.legend(frameon=False, loc="upper left", fontsize=8.4, bbox_to_anchor=(1.01, 1))
    ax.set_ylabel("Detection probability (%)")
    save(fig, "blood_reference")


def decisions():
    """Figure 5. Keep the four methods paired within each simulated head."""
    data = {
        (row["head"], row["condition"], row["case"], row["method"]): 100 * float(row["rate"])
        for row in read_table("isolation/rates.csv")
    }
    methods = ("band", "spatial", "calibrated", "both")
    panels = [
        ("up", "null", "A   Motion increase only", "False alarms (%)"),
        ("mid", "target100", "B   Target doubles at steady motion", "Detections (%)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.25, 3.18))
    fig.subplots_adjust(wspace=0.23)
    for ax, (condition, case, title, ylabel) in zip(axes, panels):
        rates = np.array([[data[h, condition, case, m] for m in methods] for h in HEADS])
        mean = rates.mean(axis=0)
        ax.set(ylim=(-3, 111), xlim=(-0.4, 3.4), yticks=np.arange(0, 101, 25))
        ax.set_xticks(np.arange(4), ["Original", "Spatial", "Calibrated", "Both"])
        ax.grid(axis="y", color="#cbd8e2", lw=0.55, zorder=0)
        ax.plot(rates.T, color="#8ba0b2", alpha=0.55, lw=0.85, marker="o", ms=2.2, zorder=2)
        ax.plot(mean, color="#007870", lw=2.2, marker="o", ms=6, zorder=3)
        for j, value in enumerate(mean):
            ax.text(
                j, 104, f"{value:.2f}%", fontsize=9, ha="center", color="#007870", weight="bold"
            )
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10.7, color="#15344b", pad=11)
        ax.set_ylabel(ylabel)
    save(fig, "decisions")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.size": 9.5,
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#9BAAB6",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.titleweight": "bold",
            "axes.titlesize": 10.5,
        }
    )
    repeat_filter()
    blood_reference()
    mpl.rcParams.update(
        {
            "axes.edgecolor": "#93aaba",
            "axes.labelcolor": "#15344b",
            "text.color": "#15344b",
            "xtick.color": "#455f75",
            "ytick.color": "#455f75",
            "axes.linewidth": 0.65,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
        }
    )
    decisions()
