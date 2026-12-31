"""Regenerate the two figures in the experiment history."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt

root = Path(__file__).resolve().parents[1]
ink, teal, rust = "#15354a", "#00776c", "#b74721"


def read(name):
    with (root / "results" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def chart(title, ylabel):
    fig, ax = plt.subplots(figsize=(9, 3.5))
    fig.subplots_adjust(left=.10, right=.95, top=.71, bottom=.15)
    fig.text(.04, .88, title, color=ink, fontsize=16, weight="bold")
    fig.text(.04, .78, ylabel, color=ink, fontsize=11)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=ink, length=0, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce6ea", linewidth=.8)
    return fig, ax


def camera_transfer():
    data = [r for r in read("history/ssdlite.csv") if r["run"] == "V0"]
    epochs = [int(r["epoch"]) for r in data]
    fig, ax = chart("Detection improved on familiar cameras and fell on camera 13",
                    "SSDLite V0   /   AP50 (%) on two separate samples of 100 frames")
    for key, color, label, marker in [
        ("other_frames_AP50", teal, "Training cameras", "o"),
        ("AP50", rust, "Camera 13", "s"),
    ]:
        y = [100 * float(r[key]) for r in data]
        ax.plot(epochs, y, color=color, linewidth=2.6, marker=marker, markersize=6)
        ax.text(5.18, y[-1], f"{label}   {y[-1]:.2f}%", color=color,
                weight="bold", va="center", size=10)
        ax.text(0, y[0]+3.5, f"{y[0]:.2f}%", color=color, ha="center", size=10)
    ax.set(xlim=(-.2, 7.65), ylim=(0, 47), yticks=range(0, 41, 10))
    ax.set_xticks(epochs, ["Before training"] + [f"Epoch {n}" for n in epochs[1:]])
    fig.savefig(root / "docs/history/transfer.png", dpi=160)
    plt.close(fig)


def mask_effects():
    data = read("test_precision.csv")
    fig, ax = chart("One gap pattern lost precision on both cameras",
                    "One-second gaps   /   Precision gain over the time-matched reference (percentage points)")
    for scene, color, offset in [("04", teal, -.17), ("09", rust, .17)]:
        rows = {r["mask"]: float(r["delta_pp"]) for r in data if r["scene"] == "MOT17-"+scene}
        x = [i + offset for i in range(4)]
        y = [rows[k] for k in ("447", "448", "449", "pooled")]
        ax.bar(x, y, .30, color=color, label="Camera "+scene)
        for pos, value in zip(x, y):
            ax.text(pos, value + (.065 if value >= 0 else -.065),
                    f"{value:+.2f}" if value else "0.00", color=color, ha="center",
                    va="bottom" if value >= 0 else "top", weight="bold", size=10)
    ax.axhline(0, color=ink, linewidth=1)
    ax.axvline(2.5, ymax=.76, color="#c2d2d7", linestyle="--")
    ax.set(ylim=(-.59, 1.95), yticks=[-.5, 0, .5, 1, 1.5])
    ax.set_xticks(range(4), ["Pattern 447", "Pattern 448", "Pattern 449", "Pooled"])
    ax.legend(loc="upper right", ncol=2, frameon=False, labelcolor=ink)
    fig.savefig(root / "docs/history/patterns.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    camera_transfer()
    mask_effects()
