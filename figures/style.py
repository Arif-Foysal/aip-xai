"""IEEE-Access figure style + save helper for the reproducible package.

Every fig*.py imports setup()/save() from here. PDF/PNG land in the
manuscript's figs/ directory so `tectonic` picks them up unchanged.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parents[2] / "manuscript" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLUMN_WIDTH = 3.5
DOUBLE_COLUMN = 7.16

PALETTE = {
    "streaming_grad": "#1f77b4",
    "integrated_grad": "#ff7f0e",
    "smoothgrad": "#9467bd",
    "kernel_shap": "#d62728",
    "lime": "#8c564b",
    "exact": "#2ca02c",
    "muted": "#7f7f7f",
    "aip": "#2ca02c",
    "radius": "#d62728",
}


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "Liberation Serif"],
        "mathtext.fontset": "cm",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.2,
        "savefig.dpi": 300,
        "figure.dpi": 100,
    })


def save(fig, name, dpi=300):
    fig.savefig(FIG_DIR / f"{name}.pdf", dpi=dpi, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved -> manuscript/figs/{name}.pdf/.png")


def load_results(name):
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "results" / name
    with p.open() as f:
        return json.load(f)