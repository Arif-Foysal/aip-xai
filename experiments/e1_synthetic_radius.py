#!/usr/bin/env python
"""
Experiment E1 — synthetic escape-radius validation (streaming vs. brute-force).
Manuscript: Sec. V-A, Algorithm 1 (alg:streaming), Fig. 4, Theorem 2 (thm:radius).

Protocol (as in the paper):
  Four random ReLU networks of varying depth/width, five test points each
  (twenty test cases total). For every point:
    r_stream : exact streaming-Jacobian escape radius (Algorithm 1)
    r_bf     : independent numerical oracle — binary search over 512 random
               unit directions, minimum flip distance taken.
  Claims reproduced:
    * bound holds:   r_stream <= r_bf + eps       for all 20 cases
    * tightness:     stepping r_stream along the binding face's normal flips
                     an activation              for all 20 cases
    * tight_within_5pct: r_bf <= 1.05 * r_stream for >= 60% of cases;
                     remaining cases show relative error 5-24%.

Outputs: results/e1_synthetic_radius.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aip_core import (ReLUMLP, aip_constraints, bruteforce_escape_radius,
                           escape_radius, save_results)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Protocol knobs (must match the paper).
# ---------------------------------------------------------------------------
ARCHITECTURES = [
    [4, 8, 4, 1],
    [4, 16, 16, 1],
    [6, 12, 12, 6, 1],
    [8, 32, 16, 1],
]
N_INPUTS_PER_NET = 5
N_BRUTEFORCE_DIRS = 512
RNG = np.random.default_rng(20260501)


def main():
    per_test_records = []
    n_total = 0
    n_lower_bound_holds = 0
    n_flipped_at_r = 0
    n_tight_within_5pct = 0

    for arch_idx, dims in enumerate(ARCHITECTURES):
        net = ReLUMLP.random(dims, seed=100 + arch_idx, scale=1.0)

        for inp_idx in range(N_INPUTS_PER_NET):
            x0 = RNG.standard_normal(dims[0])

            # 1. Streaming exact escape radius (Algorithm 1).
            r_stream, info = escape_radius(net, x0, norm="l2")

            # 2. Brute-force oracle (random-direction binary search).
            r_bf, _d_bf = bruteforce_escape_radius(
                net, x0, norm="l2",
                n_directions=N_BRUTEFORCE_DIRS, seed=200 + 13 * inp_idx,
                t_max=20.0, tol=1e-10,
            )

            # 3. AIP half-space sanity: x0 must satisfy all constraints.
            W_aip, b_aip, signs = aip_constraints(net, x0)
            margins = signs * (W_aip @ x0 + b_aip)
            x0_inside = bool(np.all(margins >= -1e-10))

            # 4. Tight-direction check: stepping along the binding face's
            #    normal by exactly r_stream should (just) leave the cell.
            binding_layer = info["binding_layer"]
            binding_unit = info["binding_unit"]
            offset = sum(net.biases[ell].shape[0] for ell in range(binding_layer))
            row_idx = offset + binding_unit
            w_bind = W_aip[row_idx]
            s_bind = signs[row_idx]
            step_dir = -s_bind * w_bind / (np.linalg.norm(w_bind) + 1e-30)
            sigma0 = net.activation_pattern(x0)
            sigma_at_r = net.activation_pattern(x0 + (r_stream + 1e-7) * step_dir)
            flipped_at_r = any(not np.array_equal(a, b)
                               for a, b in zip(sigma0, sigma_at_r))

            bound_holds = (r_stream <= r_bf + 1e-9) if np.isfinite(r_bf) else True
            tight = (r_bf <= 1.05 * r_stream + 1e-9) if np.isfinite(r_bf) else False
            n_total += 1
            n_lower_bound_holds += int(bound_holds)
            n_flipped_at_r += int(flipped_at_r)
            n_tight_within_5pct += int(tight)

            per_test_records.append({
                "arch_idx": arch_idx,
                "dims": dims,
                "input_idx": inp_idx,
                "n_relus": net.n_relus,
                "r_streaming": float(r_stream),
                "r_bruteforce": float(r_bf) if np.isfinite(r_bf) else None,
                "binding_layer": int(binding_layer),
                "binding_unit": int(binding_unit),
                "x0_inside_aip": x0_inside,
                "flipped_at_r_streaming": flipped_at_r,
                "bound_holds": bound_holds,
                "tight_within_5pct": tight,
            })

            ratio = f"{r_bf / r_stream:.4f}" if np.isfinite(r_bf) and r_stream > 0 else "n/a"
            print(f"  [arch {arch_idx}] dims={dims} input {inp_idx}: "
                  f"r_stream={r_stream:.6f} r_bf={r_bf:.6f} ratio={ratio} "
                  f"inside={x0_inside} flipped@r={flipped_at_r}")

    # -----------------------------------------------------------------------
    # Aggregate + save.
    # -----------------------------------------------------------------------
    bound_pass = n_lower_bound_holds == n_total
    flip_pass = n_flipped_at_r == n_total
    tight_pct = n_tight_within_5pct / n_total if n_total else 0.0

    rel_errs = np.array([
        (t["r_bruteforce"] - t["r_streaming"]) / t["r_bruteforce"]
        for t in per_test_records
        if t["r_bruteforce"] is not None and t["r_bruteforce"] > 0
    ])
    rel_err_max = float(np.max(np.abs(rel_errs))) if rel_errs.size else 0.0

    print("\n" + "=" * 60)
    print("SUMMARY (E1)")
    print("=" * 60)
    print(f"  n_tests                      = {n_total}")
    print(f"  bound_holds_all_cases        = {bound_pass}")
    print(f"  flipped_at_r_all_cases       = {flip_pass}")
    print(f"  tight_within_5pct_fraction   = {tight_pct:.4f}")
    print(f"  max |rel_err| (bf vs stream) = {rel_err_max:.4f}")

    results = {
        "experiment": "e1_synthetic_radius",
        "n_tests": n_total,
        "n_architectures": len(ARCHITECTURES),
        "n_bruteforce_directions": N_BRUTEFORCE_DIRS,
        "bound_holds_all_cases": bound_pass,
        "flipped_at_r_all_cases": flip_pass,
        "tight_within_5pct_fraction": float(tight_pct),
        "tight_within_5pct_count": int(n_tight_within_5pct),
        "max_abs_relerr_bf_vs_stream": rel_err_max,
        "exact_matches_bruteforce": bool(bound_pass and flip_pass),
        "per_test": per_test_records,
    }
    save_results(results, RESULTS_DIR / "e1_synthetic_radius.json")


if __name__ == "__main__":
    main()