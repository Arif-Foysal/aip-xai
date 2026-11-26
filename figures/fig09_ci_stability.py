#!/usr/bin/env python
"""Figure 9 — bootstrap 95% CIs of mean Jaccard@3 vs eta (Adult, main E2 cohort).

Single overlay panel across all five methods. CIs are re-derived from the
archived main-cohort `records` (100 points x 5 directions), so the figure
agrees with Fig. 6(a), Table 5, and the §V-B means by construction.
The streaming-gradient CI is a degenerate point at 1.0, and the five CIs are
pairwise separated at every normalized perturbation level.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
from style import COLUMN_WIDTH, PALETTE, setup, save, load_results

e2 = load_results("e2_adult_stability.json")
ETAS = [0.1, 0.5, 0.9]
METHODS = [("streaming", "streaming gradient", PALETTE["streaming_grad"], "o"),
           ("ig", "Integrated Gradients", PALETTE["integrated_grad"], "^"),
           ("sg", "SmoothGrad", PALETTE["smoothgrad"], "v"),
           ("lime", "LIME", PALETTE["lime"], "s"),
           ("ks", "KernelSHAP", PALETTE["kernel_shap"], "D")]


def bootstrap_ci(point_means, n_bootstrap=1000, seed=542):
    """Percentile bootstrap 95% CI on the mean of per-point means."""
    rng = np.random.default_rng(seed)
    vals = np.asarray(point_means, dtype=np.float64)
    boots = np.array([np.mean(rng.choice(vals, len(vals), replace=True))
                      for _ in range(n_bootstrap)])
    return (float(np.mean(vals)),
            float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)))


def ci_curve(e2_records, method, ef):
    by_point = {}
    for r in e2_records:
        if r["method"] == method and r["eps_frac"] == ef:
            by_point.setdefault(r["point_idx"], []).append(r["top3_jaccard"])
    means = np.array([np.mean(v) for v in by_point.values()])
    return bootstrap_ci(means)


def main():
    setup()
    recs = e2["records"]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 3.0))
    for m, label, color, marker in METHODS:
        raw = [ci_curve(recs, m, ef) for ef in ETAS]
        means, los, his = (np.array([x[i] for x in raw]) for i in (0, 1, 2))
        ax.errorbar(ETAS, means, yerr=[means - los, his - means],
                    fmt=f"{marker}-", color=color, ms=4, capsize=3, lw=1.1,
                    label=label)
    ax.set_xticks(ETAS)
    ax.set_xlabel(r"normalized perturbation radius $\eta$")
    ax.set_ylabel("mean Jaccard@3 (95% CI)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="upper left", frameon=True, ncol=1)
    ax.grid(alpha=0.3)
    fig.tight_layout(pad=0.4)
    save(fig, "fig09_ci_stability")


if __name__ == "__main__":
    main()