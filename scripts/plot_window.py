"""Rebuild Figures 1 and 2 with the supplied numerical H1 example."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "paper/figures"
SLICE = ROOT / "examples/h1_section.npz"
INK, TEAL, ORANGE, GRID = "#15344b", "#007870", "#b8430d", "#cbd8e2"
mpl.rcParams.update(
    {
        "font.size": 9.5,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#93aaba",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": "#455f75",
        "ytick.color": "#455f75",
        "axes.linewidth": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
    }
)


def save(fig, name):
    fig.savefig(
        DEST / f"{name}.pdf",
        dpi=260,
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"CreationDate": None, "Creator": "twsim"},
    )
    plt.close(fig)


def field():
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.0))
    fig.subplots_adjust(wspace=0.34, bottom=0.24, top=0.87)
    with np.load(SLICE, allow_pickle=False) as a:
        assert a["tissue"].shape == a["amplitude"].shape == (121, 89)
        np.testing.assert_allclose(a["x"] * 1000, np.arange(121) * 0.5, atol=0.0001)
        np.testing.assert_allclose(a["y"] * 1000, np.arange(-44, 45) * 0.5, atol=0.0001)
        layers = a["tissue"].T
        tx = 20 * np.log10(a["amplitude"].T.astype(float))
    with np.load(ROOT / "examples/h1_receiver.npz", allow_pickle=False) as a:
        x, y, z = a["center_mm"]
        rf = a["skull"][:, 720:2080].astype(float)
    opts = dict(
        origin="lower", aspect="auto", extent=(-0.25, 60.25, -22.25, 22.25), interpolation="nearest"
    )
    colors = ["#d7eff2", "#e9b885", "#c67b61", "#345978", "#fff9dc"]
    axes[0].imshow(layers, cmap=ListedColormap(colors), vmin=0, vmax=4, **opts)
    pressure = axes[1].imshow(tx, cmap="magma", vmin=-36, vmax=6, **opts)
    for ax in axes[:2]:
        ax.set(xticks=[0, 15, 30, 45, 60], xlabel="Depth (mm)", yticks=[-20, 0, 20])
        ax.plot([0, 0], [-18, 18], lw=3.4, color=TEAL, clip_on=False)
        ax.scatter(x, y, s=82, facecolors="none", edgecolors="white", linewidths=1.3)
    axes[0].set_ylabel("Lateral position (mm)")
    axes[0].text(x + 3.5, y + 1.6, "Target", color="white", fontsize=9)
    axes[0].text(39, -12, "Brain", color="white")
    axes[0].annotate(
        "Bone",
        xy=(np.where(layers[23] == 4)[0].mean() * 0.5, -10.5),
        xytext=(21, -5),
        color="white",
        arrowprops=dict(arrowstyle="-", color="white"),
    )
    # Each row is one head-minus-water element trace, ordered as in the archive.
    db = 20 * np.log10(np.maximum(np.abs(rf) / np.abs(rf).max(), 1e-5))
    echo = axes[2].imshow(
        db,
        cmap="viridis",
        vmin=-50,
        vmax=0,
        origin="lower",
        aspect="auto",
        extent=(18, 52, 0.5, 256.5),
        interpolation="nearest",
    )
    axes[2].set(
        xlabel="Time after transmit (µs)",
        xticks=[18, 28, 38, 48],
        yticks=[1, 128, 256],
        ylabel="Element",
    )
    for ax, label in zip(
        axes, ["A   Right temple", "B   Transmit magnitude", "C   Background echoes"]
    ):
        ax.set_title(label, loc="left", fontsize=10.6, fontweight="bold", color=INK, pad=8)
    for ax, artist, label, ticks in [
        (axes[1], pressure, "dB re nominal source", [-36, -22, -8, 6]),
        (axes[2], echo, "dB re peak in gate", [-50, -25, 0]),
    ]:
        cbar = fig.colorbar(
            artist,
            cax=ax.inset_axes([0.04, -0.48, 0.92, 0.055]),
            orientation="horizontal",
            ticks=ticks,
        )
        cbar.ax.tick_params(labelsize=8.5, pad=2)
        cbar.set_label(label, fontsize=9, labelpad=1.5)
    for i, (color, label) in enumerate(
        [(TEAL, "Array"), (colors[0], "Water"), (colors[1], "Fat"), (colors[2], "Muscle")]
    ):
        xx = 0.03 + 0.48 * (i % 2)
        yy = -0.48 - 0.17 * (i // 2)
        axes[0].scatter(
            [xx], [yy], color=color, s=65, marker="s", transform=axes[0].transAxes, clip_on=False
        )
        axes[0].text(xx + 0.07, yy, label, va="center", fontsize=9, transform=axes[0].transAxes)
    save(fig, "window")


def tile():
    """Compare imposed masks to H1's modeled blood contributions after fixing the receiver."""
    from twsim import isolation, receiver

    with np.load(ROOT / "examples/h1_receiver.npz", allow_pickle=False) as a:
        response = a["response"].astype(float)
        base = a["demod"].astype(float)
    columns = isolation.CENTRAL
    filters = [base[:, columns], isolation.unmix(base, 0.1)[:, columns]]
    energy = np.array(
        [(np.dot(response, w) ** 2).sum(axis=1).reshape(2, 16).sum(axis=0) for w in filters]
    )
    shares = energy / energy.sum(axis=1, keepdims=True)
    gain = energy[:, receiver.ACTIVE].sum(axis=1) / [(w * w).sum() for w in filters]
    with (ROOT / "results/isolation/transfer.csv").open() as table:
        reference = {row["method"]: row for row in csv.DictReader(table) if row["head"] == "H1"}
    for field, values in [
        ("target_fraction", shares[:, receiver.ACTIVE].sum(axis=1)),
        ("target_per_noise", gain / gain[0]),
    ]:
        np.testing.assert_allclose(
            values, [float(reference[key][field]) for key in ["band", "spatial"]], rtol=1e-8
        )
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 1.7))
    for i, (ax, name) in enumerate(
        zip(
            axes,
            [
                "A   Target change",
                "B   Neighbor control",
                "C   Original receiver",
                "D   Spatial inverse",
            ],
        )
    ):
        ax.set_title(name, fontsize=10.4, color=INK, weight="bold", pad=7)
        if i < 2:
            mask = (receiver.ACTIVE if i == 0 else isolation.NEAR).reshape(4, 4)
            ax.imshow(mask, cmap=ListedColormap(["#e4edf1", TEAL if i == 0 else ORANGE]))
        else:
            vals = shares[i - 2].reshape(4, 4) * 100
            ax.imshow(vals, cmap="Blues", vmin=0, vmax=32)
            for (j, k), v in np.ndenumerate(vals):
                ax.text(
                    k,
                    j,
                    f"{v:.1f}",
                    color="white" if v >= 18 else INK,
                    fontsize=8.7,
                    ha="center",
                    va="center",
                )
        ax.set_xticks(np.arange(-0.5, 4), minor=True)
        ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.grid(which="minor", color="white", lw=1)
        ax.tick_params(which="both", bottom=False, labelbottom=False, left=False, labelleft=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.add_patch(mpl.patches.Rectangle((0.5, 0.5), 2, 2, ec=INK, lw=1.25, fc="none", zorder=4))
    save(fig, "tile")


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    field()
    tile()
