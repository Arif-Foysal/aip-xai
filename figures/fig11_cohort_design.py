#!/usr/bin/env python
"""Figure 11 — two-cohort experimental design (self-contained schematic).

Standard cohort (left): explainer samples are drawn from a region that spills
outside the AIP; in-polytope cohort (right): every explainer-dependent sample
is confined to the AIP-contained sampling ball B(x0, 0.95 r(x0)) inside P(x0).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
from style import DOUBLE_COLUMN, PALETTE, setup, save

RNG = np.random.default_rng(3)

poly_pts = np.array([[0.5, 1.1], [1.7, 0.6], [2.3, 1.35], [1.9, 2.0], [0.8, 2.2]])


def draw_chamber(ax, x0, inaip, r):
    ax.add_patch(Polygon(poly_pts, closed=True, facecolor="#2ca02c", alpha=0.12,
                         edgecolor="#2ca02c", linewidth=1.6, linestyle="--",
                         label="AIP $\\mathcal{P}(x_0)$"))
    if inaip:
        R_samp = 0.62 * r
        samples = x0 + RNG.normal(0, 1, (160, 2))
        samples = x0 + (samples - x0) / np.linalg.norm(samples - x0, axis=1, keepdims=True) \
            * (R_samp * RNG.random(160) ** 0.5)[:, None]
        inside = ~(samples[:, 1] > 1.9 * ((samples[:, 0] - 0.5) * 0.0 + 1.62))
        ax.scatter(*samples[inside].T, s=2.5, color="#8c564b", alpha=0.8, zorder=3)
        circ = Circle(x0, R_samp, fill=True, facecolor="#d62728", alpha=0.15,
                      edgecolor="#d62728", linewidth=1.6, ls=":",
                      label=r"$\mathcal{B}(x_0,0.95\,r)$")
        ax.add_patch(circ)
        ax.text(0.9, 1.25, "AIP-contained\nsampling ball", fontsize=6.5,
                ha="center", color="#d62728")
    else:
        samples = RNG.normal(0, 1.25, (220, 2)) * 0.8 + x0
        samples = samples[np.linalg.norm(samples - x0, axis=1) < 1.6]
        inside = np.all([(poly[:, 0], poly[:, 1]) for poly in [poly_pts]], axis=0) if False \
            else np.array([point_in_poly(s, poly_pts) for s in samples])
        ax.scatter(*samples[~inside].T, s=2.5, color="#7f7f7f", alpha=0.55, zorder=3,
                   label="samples outside $\\mathcal{P}(x_0)$")
        ax.scatter(*samples[inside].T, s=2.5, color="#8c564b", alpha=0.55, zorder=3,
                   label="samples inside $\\mathcal{P}(x_0)$")
    ax.plot(*x0, "o", color="black", markersize=7, zorder=10)
    ax.text(x0[0] + 0.08, x0[1] + 0.34, r"$x_0$", fontsize=8, fontweight="bold")
    ax.set_xlim(0.1, 2.6)
    ax.set_ylim(0.2, 2.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def point_in_poly(pt, poly):
    ys = poly[:, 1]
    x, y = pt
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1):
            inside = not inside
    return inside


def main():
    setup()
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN, 2.5))
    x0l = np.array([1.25, 1.15])
    draw_chamber(axl, x0l, inaip=False, r=0.9)
    axl.set_title("standard cohort", fontsize=9)
    axl.text(0.03, 0.96, "samples spill outside $\\mathcal{P}(x_0)$",
             transform=axl.transAxes, fontsize=7, color="#7f7f7f")
    axl.text(0.03, 0.80, "KernelSHAP: $\\times$ unstable\nLIME: $\\times$ unstable",
             transform=axl.transAxes, fontsize=7, color="#d62728")
    draw_chamber(axr, x0l.copy(), inaip=True, r=0.9)
    axr.set_title("in-polytope cohort", fontsize=9)
    axr.text(0.03, 0.93, "samples confined to $\\mathcal{B}(x_0,0.95\\,r)$",
             transform=axr.transAxes, fontsize=7, color="#d62728")
    axr.text(0.03, 0.80, "KernelSHAP: $\\times$ unstable\nLIME: $\\checkmark$ improved agreement",
             transform=axr.transAxes, fontsize=7, color="#2ca02c")
    fig.legend(loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, -0.00),
               frameon=False)
    fig.tight_layout(pad=0.3)
    save(fig, "fig11_cohort_design")


if __name__ == "__main__":
    main()