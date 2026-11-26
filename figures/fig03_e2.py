#!/usr/bin/env python
"""Figure 3 — (a) mean Jaccard@3 vs eta (Adult, E2), (b) KernelSHAP budget
control vs exact Shapley (relative error as a function of coalition budget).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
from style import DOUBLE_COLUMN, PALETTE, setup, save, load_results

e2 = load_results("e2_adult_stability.json")
misc = load_results("misc_metrics.json")

ETAS = [0.1, 0.5, 0.9, 2.0, 5.0]
METHODS = [("streaming", r"\nabla F (streaming)", "streaming_grad"),
           ("ig", "IG", "integrated_grad"), ("sg", "SmoothGrad", "smoothgrad"),
           ("ks", "KernelSHAP", "kernel_shap"), ("lime", "LIME", "lime")]


def main():
    setup()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN, 2.4))
    axa.axvspan(0, 0.9, color="#2ca02c", alpha=0.07)
    axa.axvline(0.9, color="#2ca02c", lw=0.7, ls=":")
    for jkey, label, pkey in METHODS:
        vals = [e2["jaccard"][jkey][str(ef)] for ef in ETAS]
        axa.plot(ETAS, vals, "o-", ms=3.5, color=PALETTE[pkey],
                 label=label, lw=1.1)
    axa.set_xlabel(r"normalized perturbation radius $\eta$")
    axa.set_ylabel("mean Jaccard@3")
    axa.set_ylim(0.2, 1.03)
    axa.set_xticks(ETAS)
    axa.legend(loc="lower left", ncol=1, frameon=True)
    axa.set_title("(a)", loc="left")
    axa.text(0.5, 0.03, "AIP: $\\eta \\leq 1$", transform=axa.transAxes,
             color="#2ca02c", fontsize=7)

    budgets = misc["budget_list"]
    med = [misc["budget_medians"][str(b)] for b in budgets]
    axb.plot(budgets, med, "s-", color=PALETTE["kernel_shap"], ms=3.5)
    axb.set_xscale("log")
    axb.set_xticks(budgets)
    axb.set_xticklabels([f"{b:,}" for b in budgets])
    axb.set_ylim(0, 1.3)
    axb.set_xlabel(r"KernelSHAP coalition budget $N_s$")
    axb.set_ylabel(r"median rel.\ error vs exact Shapley")
    axb.set_title("(b)", loc="left")
    axb.grid(alpha=0.3, which="both")

    fig.tight_layout(pad=0.4)
    save(fig, "fig03_e2_posthoc_instability")


if __name__ == "__main__":
    main()