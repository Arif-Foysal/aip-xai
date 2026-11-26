#!/usr/bin/env python
"""Figure 13 — distribution of the AIP escape radius across datasets, in
units of the mean per-feature standard deviation sigma-bar (scaled space).

Data: results/e3_replication_{adult,compas,german,diabetes}.json
      (radius_full/ratio_full).
The histograms back the claim that the AIP is a local neighborhood
(medians ~0.005-0.14 sigma-bar; >=99% of test inputs below one sigma-bar).
Diabetes enters only to measure neighborhood scale (§Dataset).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
from style import DOUBLE_COLUMN, PALETTE, setup, save, load_results

DATASETS = [("adult", "Adult"), ("compas", "COMPAS"),
            ("german", "German Credit"), ("diabetes", "Diabetes\n(scale only)")]


def main():
    setup()
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_COLUMN, 2.2), sharey=True)
    bins = np.logspace(-3, 0.4, 40)
    for ax, (ds, label) in zip(axes, DATASETS):
        d = load_results(f"e3_replication_{ds}.json")
        ratios = np.array(d["ratio_full"], dtype=np.float64)
        ratios = ratios[ratios > 0]
        ax.hist(ratios, bins=bins, color=PALETTE["streaming_grad"],
                edgecolor="white", alpha=0.85)
        med = float(np.median(ratios))
        ax.axvline(med, color="#d62728", lw=0.9, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([0.01, 0.05, 0.1, 0.5, 1.0])
        ax.set_xticklabels([".01", ".05", ".1", ".5", "1"], fontsize=7)
        ax.set_xlabel(r"$r(x_0)/\bar{\sigma}$")
        ax.set_title(label, fontsize=8)
        frac = float(np.mean(ratios < 1.0))
        ax.annotate(f"med {med:.3f}\n{frac*100:.1f}%$<1\\sigma$",
                    xy=(0.96, 0.96), xycoords="axes fraction",
                    ha="right", va="top", fontsize=7, color="#d62728")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("test inputs")
    fig.tight_layout(pad=0.5)
    save(fig, "fig13_aip_histograms")


if __name__ == "__main__":
    main()