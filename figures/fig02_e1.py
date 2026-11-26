#!/usr/bin/env python
"""Figure 2 — streaming escape radius vs random-direction numerical oracle.

Two panels: (a) r_streaming vs 512-direction r_bruteforce (identity + 5% band),
(b) distribution of relative error with the 5% threshold marked.
Data: results/e1_synthetic_radius.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
from style import DOUBLE_COLUMN, setup, save

data = json.loads((ROOT / "results" / "e1_synthetic_radius.json").read_text())
tests = data["per_test"]
r_s = np.array([t["r_streaming"] for t in tests])
r_b = np.array([t["r_bruteforce"] for t in tests])
rel = np.abs(r_s - r_b) / r_s


def main():
    setup()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN, 2.4))

    axa.scatter(r_b, r_s, s=22, facecolor="none", edgecolor="#1f77b4",
                linewidths=0.8, zorder=3)
    lim = (0, max(r_s.max(), r_b.max()) * 1.08)
    axa.plot(lim, lim, "k-", lw=0.8)
    axa.plot(lim, np.array(lim) * 1.05, "k--", lw=0.6, alpha=0.6)
    axa.plot(lim, np.array(lim) * 0.95, "k--", lw=0.6, alpha=0.6)
    for x, y in zip(r_b, r_s):
        axa.plot([x, x], [y, x], color="0.7", lw=0.4, zorder=1)
    axa.set_xlabel(r"numerical oracle $r_{\mathrm{num}}(x_0)$")
    axa.set_ylabel(r"streaming radius $r(x_0)$")
    axa.set_xlim(*[v * 1.02 for v in (0, max(r_s.max(), r_b.max()) * 1.08)])
    axa.set_ylim(*[v * 1.02 for v in (0, max(r_s.max(), r_b.max()) * 1.08)])
    axa.set_title("(a)", loc="left")
    axa.annotate("identity, \u00b15%", xy=(0.55, 0.32), xycoords="axes fraction",
                 fontsize=7, color="0.35")

    axb.hist(rel * 100, bins=np.linspace(0, 25, 26), color="#2ca02c",
             edgecolor="white", alpha=0.85)
    axb.axvline(5, color="#d62728", lw=0.9, ls="--")
    axb.set_xlabel(r"relative error $|r-r_{\mathrm{num}}|/r$ (\%)")
    axb.set_ylabel("cases")
    axb.set_title("(b)", loc="left")
    frac = data["tight_within_5pct_fraction"]
    # Annotate the max explicitly so the "max 19.6%" text claim cannot be
    # misread against the last histogram bin edge (25%).
    axb.text(0.97, 0.95,
             f"{frac*100:.0f}% below 5%\nmax |rel err|: {np.max(rel)*100:.1f}%",
             transform=axb.transAxes, ha="right", va="top", fontsize=7)

    fig.tight_layout(pad=0.4)
    save(fig, "fig02_e1_streaming_vs_bruteforce")


if __name__ == "__main__":
    main()