#!/usr/bin/env python
"""
Miscellaneous per-experiment metrics that feed figures and §IV-C runtime
claims but live outside the main sweep loops:

  1. Streaming-Jacobian runtime vs torch autograd, plus peak traced memory
     (Fig. 12; §IV-C "0.10 ms vs 0.63 ms, ~82 KB").  Repeated on the bundled
     Adult net.
  2. Helper radius statistics per dataset (Table 7): r/sigma-bar ratios.
  3. KernelSHAP budget sweep on Adult (Fig. 3(b), §V-B/§V-C): median relative
     error of the kernel estimate vs the exact Shapley value at coalition
     budgets {100, 1000, 5000, 10000} (l1 disabled).

Outputs: results/misc_metrics.json
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import shap
import torch

from experiments.common import ReLULogitProba, sample_ball
from aip_core import ReLUMLP, escape_radius, save_results, streaming_jacobian

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data" / "adult_model"

RANDOM_STATE = 42
BUDGET_LIST = [100, 1000, 5000, 10000]
BUDGET_POINTS = 12
BG_SIZE = 50
REPEATS = 200

SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    REPEATS, BUDGET_POINTS, BUDGET_LIST = 30, 4, [100, 1000]


def load_adult_bundle():
    with np.load(DATA_DIR / "weights.npz") as z:
        n_w = len(z.files) // 2
        coefs = [z[f"arr_{i}"] for i in range(n_w)]
        biases = [z[f"arr_{i}"] for i in range(n_w, 2 * n_w)]
    net = ReLUMLP.from_weights(coefs, biases)
    X_test = np.load(DATA_DIR / "X_test.npy")
    radii_json = json.loads((DATA_DIR / "radii.json").read_text())
    return net, X_test, np.array(radii_json["radii"]), np.array(radii_json["test_indices"])


def streaming_last_row(net, x0):
    items = [p for p in streaming_jacobian(net, x0, profile=False)]
    if not items:
        return None
    J_last, a_last, _ = items[-1]
    mask_last = (a_last > 0.0).astype(np.float64)
    return J_last, mask_last


def main():
    random.seed(RANDOM_STATE)
    net, X_test, radii_full, test_indices = load_adult_bundle()
    x0 = X_test[test_indices[0]].astype(np.float64)
    print(f"  Adult net on X_test row {test_indices[0]}", flush=True)

    # --- runtime: streaming vs autograd ------------------------------
    t_stream = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for _ in streaming_jacobian(net, x0, profile=False):
            pass
        t_stream.append((time.perf_counter() - t0) * 1e3)

    w = [torch.tensor(a, dtype=torch.float64) for a in net.weights]
    b = [torch.tensor(a, dtype=torch.float64) for a in net.biases]

    def autograd_pass():
        tx = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
        h = tx
        for ell in range(net.n_layers - 1):
            h = torch.nn.functional.relu(w[ell] @ h + b[ell])
        y = (w[-1] @ h + b[-1]).sum()
        y.backward()
        return tx.grad.numpy()

    g_auto = autograd_pass()
    J_last, mask_last = streaming_last_row(net, x0)
    g_stream = ((w[-1].numpy() * mask_last[None, :]) @ J_last).flatten()
    grad_match = float(np.max(np.abs(g_stream - g_auto)))
    print(f"  grad match (streaming vs autograd): max |diff|={grad_match:.2e}", flush=True)

    t_auto = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        autograd_pass()
        t_auto.append((time.perf_counter() - t0) * 1e3)

    # --- memory: tracemalloc peak inside streaming profile ------------
    peak_bytes = 0
    for (_, _, _, prof) in streaming_jacobian(net, x0, profile=True):
        peak_bytes = max(peak_bytes, prof["peak_bytes"])

    rt = {"streaming_ms_med": float(np.median(t_stream)),
          "autograd_ms_med": float(np.median(t_auto)),
          "peak_mem_bytes": int(peak_bytes),
          "grad_match_max_abs": float(grad_match)}

    # --- radius stats per dataset (fig13) -----------------------------
    radius_stats = {"adult": radius_summary(radii_full, sigma_bar=1.0)}
    for ds in ("compas", "german", "diabetes"):
        rr = results_of(ds).get("work_radii", [])
        out = results_of(ds)
        radius_stats[ds] = {
            "median_r_scaled": out.get("r_scaled_median"),
            "frac_r_lt_1sigma": out.get("frac_ratio_lt_1"),
        }
    radius_stats["adult"] = {
        "median_r_scaled": float(np.median(radii_full[radii_full >= 1e-5])),
        "frac_r_lt_1sigma": float(np.mean(radii_full[radii_full >= 1e-5] < 1.0)),
    }

    # --- KernelSHAP budget sweep vs exact closed form (fig03b) --------
    rng = np.random.default_rng(RANDOM_STATE)
    keep = radii_full >= 1e-5
    pick = rng.choice(int(keep.sum()), size=min(BUDGET_POINTS, int(keep.sum())), replace=False)
    work_idx = test_indices[keep][pick]
    probs = ReLULogitProba(net)
    ball_rng = np.random.default_rng(44)
    budget_medians = {}
    for ns in BUDGET_LIST:
        relerrs = []
        for idx in work_idx:
            x = X_test[idx].astype(np.float64)
            r, _ = escape_radius(net, x, norm="l2")
            if r < 1e-5:
                continue
            bg = sample_ball(x, 0.95 * r, BG_SIZE, ball_rng)
            c = logit_grad_of(net, x)
            exact = c * (x - bg.mean(axis=0))
            ke = shap.KernelExplainer(probs.predict_proba, bg)
            k = ke.shap_values(x.reshape(1, -1), nsamples=ns, l1_reg=0.0, silent=True)
            ka = np.asarray(k)
            ka = ka[:, 1] if ka.ndim == 2 else ka[0, :, 1]
            relerrs.append(float(np.linalg.norm(ka - exact) / (np.linalg.norm(exact) + 1e-12)))
        budget_medians[ns] = float(np.median(relerrs))
        print(f"  budget {ns}: median rel-err = {budget_medians[ns]:.4f}", flush=True)

    results = {"experiment": "misc_metrics", "runtime": rt,
               "radius_stats": radius_stats, "budget_medians": budget_medians,
               "budget_list": BUDGET_LIST, "repeats": REPEATS,
               "budget_points": BUDGET_POINTS}
    save_results(results, RESULTS_DIR / "misc_metrics.json")


def radius_summary(radii_full, sigma_bar):
    r_keep = radii_full[radii_full >= 1e-5]
    ratio = r_keep / sigma_bar
    return {"median_r_scaled": float(np.median(r_keep)),
            "frac_r_lt_1sigma": float(np.mean(ratio < 1.0))}


def logit_grad_of(net, x):
    h = x.astype(np.float64)
    J = None
    for ell in range(net.n_layers - 1):
        W, b = net.weights[ell], net.biases[ell]
        J = W if J is None else W @ J
        a = W @ h + b
        mask = a > 0.0
        J = J * mask[:, None]
        h = np.where(mask, a, 0.0)
    return (net.weights[-1] @ J).flatten()


def results_of(dataset):
    p = RESULTS_DIR / f"e3_replication_{dataset}.json"
    return json.loads(p.read_text()) if p.exists() else {}


if __name__ == "__main__":
    main()