#!/usr/bin/env python
"""
Experiment E3 (Adult) — RQ3 attribution-interval controls, §V-C + §V-B claims
on the closed-form Shapley value, feature-selection (l1) toggle, coalition
budget, Shapley-Taylor interaction brackets, and IG containment (paper
experiment E3a/b).

Manuscript anchors:
  * "the exact Shapley value [w.r.t. the in-polytope baseline ball] yields a
    median Jaccard@3 of only 0.20" (0.38 chance of 0.00; cosine 0.45) — §V-B.
  * "neither toggling the l1 feature selection nor raising the coalition budget
    from 100 to 10,000 removes [the divergence]" (median per-point means 0.04)
    — §V-C (KernelSHAP mechanism controls).
  * "limiting [KernelSHAP's] coalition budget to 10^4 ... reduces the relative
    error to ~9 × 10^-1" — §V-C.
  * "all second-order Shapley-Taylor interaction brackets vanish to <= 1e-9" —
    §V-C.
  * "an in-polytope straight-line attribution path is provably constant" /
    IG containment: numeric Integrated-Gradients with an in-ball baseline and
    a zero baseline reproduces the closed form to machine precision (jac3 1.00,
    rel-err ~7e-16 for the valid case) — E3a/b / §V-C.

Outputs: results/e3_mechanisms.json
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

from aip_core import ReLUMLP, save_results
from experiments.common import (ReLULogitProba, jaccard3, logit_grad,
                                same_region, sample_ball)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data" / "adult_model"

N_POINTS      = 60
K_DIRS        = 5
ETA           = 0.9
KS_NSAMPLES     = 100
KS_NSAMPLES_10K = 10000
BG_SIZE         = 50
BG_FRAC_INSIDE  = 0.95
IG_STEPS        = 50
STI_SAMPLES     = 2000
RADIUS_FLOOR    = 1e-5
RANDOM_STATE    = 42
SAVE_PATH = RESULTS_DIR / "e3_mechanisms.json"

SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    N_POINTS, KS_NSAMPLES_10K, STI_SAMPLES = 10, 500, 200


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))


def main():
    random.seed(RANDOM_STATE)  # shap coalition draws
    net, X_test, radii_full, test_indices = load_adult()
    n_features = X_test.shape[1]
    probs = ReLULogitProba(net)

    keep = radii_full >= RADIUS_FLOOR
    rng = np.random.default_rng(RANDOM_STATE)
    pick = rng.choice((radii_full >= RADIUS_FLOOR).sum(), size=N_POINTS, replace=False)
    work = [(int(test_indices[keep][q]), float(radii_full[keep][q])) for q in pick]
    print(f"  Adult net n_features={n_features}, N={len(work)} pts", flush=True)

    dir_rng = np.random.default_rng(43)
    ball_rng = np.random.default_rng(44)

    recs = {"default": [], "noff": [], "b10k": [], "b10k_relerr": [],
            "exact": [], "exact_cos": [], "ip": [], "zero": [], "sti": []}

    t0 = time.time()
    for pi, (idx, r) in enumerate(work):
        x0 = X_test[idx].astype(np.float64)
        c = logit_grad(net, x0)
        bg = sample_ball(x0, BG_FRAC_INSIDE * r, BG_SIZE, ball_rng)
        bg_mean = bg.mean(axis=0)
        exact_shap = c * (x0 - bg_mean)

        D = dir_rng.standard_normal((K_DIRS, n_features))
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30

        # --- KernelSHAP default (l1 on, 'auto'); in-polytope ball background ---
        ke_def = shap.KernelExplainer(probs.predict_proba, bg)
        kd0 = _shap1(ke_def.shap_values(x0.reshape(1, -1), nsamples=KS_NSAMPLES, silent=True))

        # --- KernelSHAP l1 off, ns=100 ---
        ke_off = shap.KernelExplainer(probs.predict_proba, bg)
        ko0 = _shap1(ke_off.shap_values(x0.reshape(1, -1), nsamples=KS_NSAMPLES,
                                        l1_reg=0.0, silent=True))

        # --- KernelSHAP l1 off, ns=10000 (budget control) ---
        ke_10k = shap.KernelExplainer(probs.predict_proba, bg)
        k10 = _shap1(ke_10k.shap_values(x0.reshape(1, -1), nsamples=KS_NSAMPLES_10K,
                                        l1_reg=0.0, silent=True))

        # per-direction jac3 for default & l1-off
        jd, jo = [], []
        for di in range(K_DIRS):
            xp = x0 + ETA * r * D[di]
            kdp = _shap1(ke_def.shap_values(xp.reshape(1, -1), nsamples=KS_NSAMPLES, silent=True))
            kop = _shap1(ke_off.shap_values(xp.reshape(1, -1), nsamples=KS_NSAMPLES,
                                            l1_reg=0.0, silent=True))
            jd.append(jaccard3(kd0, kdp))
            jo.append(jaccard3(ko0, kop))

        recs["default"].append(float(np.mean(jd)))
        recs["noff"].append(float(np.mean(jo)))
        recs["b10k"].append(jaccard3(exact_shap, k10))
        recs["b10k_relerr"].append(rel_err(exact_shap, k10))
        recs["exact"].append(jaccard3(exact_shap, kd0))
        recs["exact_cos"].append(float((exact_shap @ kd0) /
                                       (np.linalg.norm(exact_shap) * np.linalg.norm(kd0) + 1e-30)))

        # --- IG containment (paper E3a/b): in-polytope baseline at ETA*r/2 ---
        b0 = x0 + (ETA * r / 2.0) * D[0]           # inside B(x0, eta*r)
        assert same_region(net, x0, b0), "baseline left the cell"
        gi_ip = numeric_ig(net, x0, b0, IG_STEPS)
        cf_ip = c * (x0 - b0)                       # closed-form IG (gradient constant in-cell)
        recs["ip"].append((jaccard3(cf_ip, gi_ip), rel_err(cf_ip, gi_ip)))

        # zero-baseline diagnostic: g(x0) stays constant in-cell only for the
        # in-ball baseline; the global zero baseline crosses many cells.
        gi_zero = numeric_ig(net, x0, np.zeros(n_features), IG_STEPS)
        cf_zero = c * x0
        recs["zero"].append((jaccard3(cf_zero, gi_zero),
                             rel_err(cf_zero, gi_zero),
                             float((cf_zero @ gi_zero) /
                                   (np.linalg.norm(cf_zero) * np.linalg.norm(gi_zero) + 1e-30))))

        # --- Shapley-Taylor 2nd-order bracket check ---
        stir = np.random.default_rng(100 + pi)
        maxb = 0.0
        for _ in range(STI_SAMPLES):
            i, j = stir.integers(0, n_features, 2)
            if i == j:
                continue
            av = np.zeros(n_features); av[i] = av[j] = 1.0
            bv = np.zeros(n_features); bv[i] = 1.0
            cv = np.zeros(n_features); cv[j] = 1.0
            sizeS = int(stir.integers(1, n_features - 2))
            base = [int(q) for q in stir.choice(n_features, sizeS, replace=False) if q != i and q != j]
            s = np.zeros(n_features)
            s[base] = 1.0
            brk = vg(s + av, x0, bg, net) - vg(s + bv, x0, bg, net) - vg(s + cv, x0, bg, net) + vg(s, x0, bg, net)
            maxb = max(maxb, abs(brk))
        recs["sti"].append(maxb)

        if (pi + 1) % 10 == 0:
            print(f"  point {pi+1}/{N_POINTS}  elapsed={(time.time()-t0)/60:.1f} m", flush=True)

    agg = {
        "n_points": N_POINTS,
        "default_median": float(np.median(recs["default"])),   # per-point mean jac3
        "noff_median": float(np.median(recs["noff"])),
        "b10k_jac3_median": float(np.median(recs["b10k"])),
        "b10k_relerr_median": float(np.median(recs["b10k_relerr"])),
        "exact_jac3_median": float(np.median(recs["exact"])),
        "exact_frac_zero": float(np.mean(np.array(recs["exact"]) <= 1e-9)),
        "exact_cos_median": float(np.median(recs["exact_cos"])),
        "ig_ip_jac3_median": float(np.median([r[0] for r in recs["ip"]])),
        "ig_ip_relerr_median": float(np.median([r[1] for r in recs["ip"]])),
        "ig_zero_jac3_median": float(np.median([r[0] for r in recs["zero"]])),
        "ig_zero_relerr_median": float(np.median([r[1] for r in recs["zero"]])),
        "ig_zero_cos_median": float(np.median([r[2] for r in recs["zero"]])),
        "sti_median": float(np.median(recs["sti"])),
        "sti_max": float(max(recs["sti"])),
    }
    print(json.dumps(agg, indent=1), flush=True)
    save_results({"experiment": "e3_mechanisms", "config": {
        "n_points": N_POINTS, "n_dirs": K_DIRS, "eta": ETA, "bg_size": BG_SIZE,
        "ks_nsamples": KS_NSAMPLES, "ks_nsamples_10k": KS_NSAMPLES_10K, "ig_steps": IG_STEPS,
        "sti_samples": STI_SAMPLES, "random_state": RANDOM_STATE},
        **agg}, SAVE_PATH)


def load_adult():
    with np.load(DATA_DIR / "weights.npz") as z:
        n_w = len(z.files) // 2
        coefs = [z[f"arr_{i}"] for i in range(n_w)]
        biases = [z[f"arr_{i}"] for i in range(n_w, 2 * n_w)]
    net = ReLUMLP.from_weights(coefs, biases)
    X_test = np.load(DATA_DIR / "X_test.npy")
    radii_json = json.loads((DATA_DIR / "radii.json").read_text())
    return net, X_test, np.array(radii_json["radii"]), np.array(radii_json["test_indices"])


def _shap1(vals):
    v = np.asarray(vals)
    if v.ndim == 3:
        return v[0, :, 1].astype(np.float64)
    return v[:, 1].astype(np.float64)


def numeric_ig(net, x0, baseline, steps):
    s = np.linspace(0.0, 1.0, steps, endpoint=False)[1:]  # exclude 0? include endpoints
    s = np.linspace(0.0, 1.0, steps)
    total = np.zeros_like(x0)
    for t in s:
        xt = baseline + t * (x0 - baseline)
        total += logit_grad(net, xt) * (x0 - baseline)
    return total / steps


def vg(mask_row, x0, bg, net):
    masked = np.where(mask_row[None, :], x0[None, :], bg)
    v = masked.astype(np.float64)
    for ell in range(net.n_layers - 1):
        a = v @ net.weights[ell].T + net.biases[ell]
        v = np.where(a > 0.0, a, 0.0)
    return float((v @ net.weights[-1].T + net.biases[-1]).mean())


if __name__ == "__main__":
    main()