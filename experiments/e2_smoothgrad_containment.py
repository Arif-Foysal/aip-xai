#!/usr/bin/env python
"""
Diagnostic: SmoothGrad noise-draw containment in the AIP (Adult, E2 subset).

Manuscript: Sec. V-B (SmoothGrad interpreted separately; its internal noise
draws are not AIP-confined). This experiment quantifies the boundary crossing:
for each audited point x0 (the E2 100-point draw, same RNG stream) and each of
the evaluation levels eta in {0.1, 0.5, 0.9}, we draw the same SmoothGrad noise
batch used by the audit (sigma = 0.1, n = 50, seed as in e2_adult_stability)
and measure, per noise sample x0 + eps:

  - fraction inside the AIP half-space description P(x0) (exact, Definition 2);
  - fraction with the activation pattern equal to sigma(x0);
  - fraction whose l2 distance to x0 exceeds r(x0) (norm-ball containment);
  - distribution of the fraction of flipped ReLU units.

Also reported at eta = 0.9: the same statistics for the SmoothGrad evaluation
points x0 + eta*r*u (the five E2 directions), i.e. the containment of the
*query* around which the noise is centered.

Outputs: results/e2_smoothgrad_containment.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aip_core import ReLUMLP, aip_constraints, escape_radius
from experiments.e2_adult_stability import (N_POINTS, RADIUS_FLOOR,
                                            RANDOM_STATE, SG_SIGMA,
                                            SG_STEPS, load_adult, pick_subset)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SAVE_PATH = RESULTS_DIR / "e2_smoothgrad_containment.json"

ETAS = [0.1, 0.5, 0.9]
K_DIRS = 5


def inside_aip(W, b, signs, X):
    """X: (m, n). Returns (m,) bool: all signed constraints satisfied."""
    margins = signs[None, :] * (X @ W.T + b[None, :])
    return (margins >= 0).all(axis=1)


def main():
    net, X_test, y_test, radii_full, test_indices = load_adult()
    rng = np.random.default_rng(RANDOM_STATE)
    work_indices, work_radii = pick_subset(radii_full, test_indices, N_POINTS, rng)
    n_features = X_test.shape[1]
    print(f"points: {len(work_indices)}  n_features={n_features}  "
          f"sigma={SG_SIGMA}  steps={SG_STEPS}")

    dir_rng = np.random.default_rng(RANDOM_STATE + 1)
    summary = {f"eta{eta}": {"inside_frac": [], "same_pattern_frac": [],
                             "in_ball_frac": [], "flip_frac_mean": []}
               for eta in ETAS}
    query_summary = {f"eta{eta}": {"inside_frac": [], "same_pattern_frac": []}
                     for eta in ETAS}

    for pi, (idx, r) in enumerate(zip(work_indices, work_radii)):
        x0 = X_test[idx]
        W, b, signs = aip_constraints(net, x0)
        # consume the direction stream exactly as e2 does (per point)
        D = dir_rng.standard_normal((K_DIRS, n_features))
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30

        for eta in ETAS:
            # SmoothGrad noise batch, mirrors make_smoothgrad draws
            eps = rng.standard_normal((SG_STEPS, n_features)) * SG_SIGMA
            Xn = x0[None, :] + eps
            ins = inside_aip(W, b, signs, Xn)
            pat0 = net.activation_pattern(x0)
            same = np.array([np.array_equal(net.activation_pattern(xn), pat0)
                             for xn in Xn])
            dist = np.linalg.norm(Xn - x0[None, :], axis=1)
            inball = dist <= r
            flips = 1.0 - same.astype(float)
            # per-unit flip fraction: mean over draws of the fraction of ReLUs
            # whose activation differs from sigma(x0)
            margins = signs[None, :] * (Xn @ W.T + b[None, :])
            # per draw: fraction of the N hyperplane constraints violated ==
            # fraction of units on the other side of their boundary
            fpd = (margins < 0).mean(axis=1)
            unit_flip_frac = float(fpd.mean())
            any_flip_frac = float((fpd > 0).mean())
            ratio = float(np.mean(np.linalg.norm(eps, axis=1)) / r)
            s = summary[f"eta{eta}"]
            s["inside_frac"].append(float(ins.mean()))
            s["same_pattern_frac"].append(float(same.mean()))
            s["in_ball_frac"].append(float(inball.mean()))
            s["flip_frac_mean"].append(float(flips.mean()))
            s.setdefault("unit_flip_frac", []).append(unit_flip_frac)
            s.setdefault("any_flip_frac", []).append(any_flip_frac)
            s.setdefault("eps_over_r", []).append(ratio)

            # query points x0 + eta*r*u
            Xq = x0[None, :] + (eta * r) * D
            qins = inside_aip(W, b, signs, Xq)
            qsame = np.array([np.array_equal(net.activation_pattern(xq), pat0)
                              for xq in Xq])
            qs = query_summary[f"eta{eta}"]
            qs["inside_frac"].append(float(qins.mean()))
            qs["same_pattern_frac"].append(float(qsame.mean()))
        if (pi + 1) % 20 == 0:
            print(f"  {pi+1}/{len(work_indices)}", flush=True)

    agg = {}
    for eta in ETAS:
        s = summary[f"eta{eta}"]
        q = query_summary[f"eta{eta}"]
        agg[f"eta{eta}"] = {
            "noise_inside_frac_mean": float(np.mean(s["inside_frac"])),
            "noise_inside_frac_median": float(np.median(s["inside_frac"])),
            "noise_same_pattern_frac_mean": float(np.mean(s["same_pattern_frac"])),
            "noise_in_ball_frac_mean": float(np.mean(s["in_ball_frac"])),
            "noise_flip_frac_mean_of_means": float(np.mean(s["flip_frac_mean"])),
            "noise_unit_flip_frac_mean": float(np.mean(s["unit_flip_frac"])),
            "noise_any_flip_frac_mean": float(np.mean(s["any_flip_frac"])),
            "noise_eps_over_r_median": float(np.median(s["eps_over_r"])),
            "query_inside_frac_mean": float(np.mean(q["inside_frac"])),
            "query_inside_frac_min": float(np.min(q["inside_frac"])),
            "query_same_pattern_frac_mean": float(np.mean(q["same_pattern_frac"])),
            "n_points": len(work_indices),
            "n_noise_per_point": SG_STEPS,
            "sigma": SG_SIGMA,
        }
        print(f"eta={eta}: noise inside {agg[f'eta{eta}']['noise_inside_frac_mean']:.3f} "
              f"| same pattern {agg[f'eta{eta}']['noise_same_pattern_frac_mean']:.3f} "
              f"| in ball {agg[f'eta{eta}']['noise_in_ball_frac_mean']:.3f} "
              f"| query inside {agg[f'eta{eta}']['query_inside_frac_mean']:.3f}")

    doc = {
        "experiment": "e2_smoothgrad_containment",
        "description": "Fraction of SmoothGrad noise draws inside the AIP at x0",
        "config": {"n_points": N_POINTS, "sigma": SG_SIGMA, "steps": SG_STEPS,
                   "etas": ETAS, "random_state": RANDOM_STATE},
        "agg_summary": agg,
    }
    SAVE_PATH.write_text(json.dumps(doc, indent=1))
    print(f"saved -> {SAVE_PATH}")


if __name__ == "__main__":
    main()
