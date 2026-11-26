#!/usr/bin/env python
"""
Experiment E2 — within-AIP attribution stability on the Adult network.
Manuscript: Sec. V-B, Fig. 6(a), Fig. 5; Algorithm 2 (alg:audit), Theorem 1 (thm:aip).

Part A (E2 archive phase2b): methods use their DEFAULT sampling while the
perturbation is confined to B(x0, eta*r). Headline numbers at eta = 0.9:
    mean Jaccard@3 : streaming 1.00, IG 0.99, SmoothGrad 0.93,
                     LIME 0.77, KernelSHAP 0.54
    identical top3 : 100%, 99%, 86%, 56%, 24%

Part B (bootstrap CIs): percentile bootstrap 95% CIs on the mean Jaccard@3
at eta in {0.1, 0.5, 0.9} (KernelSHAP ns=50 subset, N=40). The KernelSHAP CI at
eta=0.9 lies entirely below 0.30 (paper §V-B claim); the streaming-gradient CI
is a degenerate point at 1.0.

NOTE: the archived E2 used the sklearn MLPClassifier's predict_proba. The
bundled bundle only stores ReLUMLP weights, so we rebuild an equivalent
logistic-from-logits predict_proba (sigmoid of the ReLUMLP forward pass),
which matches sklearn output to ~1e-16 (verified at bundle time).

Outputs: results/e2_adult_stability.json
"""
from __future__ import annotations

import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message="Regressors in active set degenerate")
warnings.filterwarnings("ignore", message="Linear regression equation is singular")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aip_core import ReLUMLP, save_results
from experiments.common import (ReLULogitProba, bootstrap_ci, jaccard3,
                                logit_grad, make_ig, make_kshap, make_lime,
                                make_smoothgrad, topk_set)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data" / "adult_model"

# ---------------------------------------------------------------------------
# Knobs (must match the paper / archived runs).
# ---------------------------------------------------------------------------
N_POINTS    = 100
N_POINTS_EB = 40
K_DIRS      = 5
EPSILON_FRACS    = [0.1, 0.5, 0.9, 2.0, 5.0]
EPSILON_FRACS_EB = [0.1, 0.5, 0.9]
TOPK              = 3
IG_STEPS          = 50
SG_STEPS          = 50
SG_SIGMA          = 0.1
KSHAP_BACKGROUND  = 50
KSHAP_NSAMPLES    = 100
KSHAP_NSAMPLES_EB = 50
LIME_NSAMPLES     = 500
LIME_NSAMPLES_EB  = 300
N_BOOTSTRAP       = 1000
RADIUS_FLOOR      = 1e-5
RANDOM_STATE      = 42
SAVE_PATH = RESULTS_DIR / "e2_adult_stability.json"


def load_adult():
    with np.load(DATA_DIR / "weights.npz") as z:
        n_w = len(z.files) // 2
        coefs = [z[f"arr_{i}"] for i in range(n_w)]
        biases = [z[f"arr_{i}"] for i in range(n_w, 2 * n_w)]
    net = ReLUMLP.from_weights(coefs, biases)
    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")
    radii_json = json.loads((DATA_DIR / "radii.json").read_text())
    return net, X_test, y_test, np.array(radii_json["radii"]), np.array(radii_json["test_indices"])


def pick_subset(radii_full, test_indices, n_points, rng):
    keep = radii_full >= RADIUS_FLOOR
    indices_kept, radii_kept = test_indices[keep], radii_full[keep]
    pick = rng.choice(len(indices_kept), size=min(n_points, len(indices_kept)), replace=False)
    pick.sort()
    return indices_kept[pick], radii_kept[pick]


def main():
    random.seed(RANDOM_STATE)  # shap's KernelExplainer draws from the python random module
    net, X_test, y_test, radii_full, test_indices = load_adult()
    n_features = X_test.shape[1]
    print(f"  Adult net: n_features={n_features}  n_relus={net.n_relus}  X_test={X_test.shape}")

    rng = np.random.default_rng(RANDOM_STATE)
    work_indices, work_radii = pick_subset(radii_full, test_indices, N_POINTS, rng)
    eb_indices, eb_radii = pick_subset(radii_full, test_indices, N_POINTS_EB, rng)
    print(f"  E2 subset: {len(work_indices)} pts   E_eb subset: {len(eb_indices)} pts")

    probs = ReLULogitProba(net)

    IG_BASELINE = X_test.mean(axis=0).astype(np.float64)
    ig = make_ig(net, IG_BASELINE, n_steps=IG_STEPS)
    sg = make_smoothgrad(net, n_steps=SG_STEPS, sigma=SG_SIGMA)

    bg_idx = rng.choice(X_test.shape[0], size=KSHAP_BACKGROUND, replace=False)
    bg_global = X_test[bg_idx]
    kshap_attr, _ = make_kshap(probs, bg_global, n_samples=KSHAP_NSAMPLES)
    lime_global_attr, _ = make_lime(probs, X_test, n_samples=LIME_NSAMPLES,
                                    random_state=RANDOM_STATE)

    dir_rng = np.random.default_rng(RANDOM_STATE + 1)
    records = []
    print(f"\nE2 sweep: {len(work_indices)} pts x {len(EPSILON_FRACS)} eps x "
          f"{K_DIRS} dirs x 5 methods", flush=True)
    t0 = time.time()

    def method_attr(method, x, x0=None):
        if method == "streaming":
            return logit_grad(net, x)
        if method == "ig":
            return ig(x)
        if method == "sg":
            return sg(x)
        if method == "ks":
            return kshap_attr(x)
        return lime_global_attr(x)

    for pi, (idx, r) in enumerate(zip(work_indices, work_radii)):
        x0 = X_test[idx]
        D = dir_rng.standard_normal((K_DIRS, n_features))
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30

        phi_ref = {m: method_attr(m, x0) for m in ("streaming", "ig", "sg", "ks", "lime")}
        for ef in EPSILON_FRACS:
            eps = ef * r
            for di in range(K_DIRS):
                xp = x0 + eps * D[di]
                for method, a_ref in phi_ref.items():
                    a_p = method_attr(method, xp)
                    records.append({
                        "point_idx": int(idx), "r": float(r),
                        "eps_frac": float(ef), "dir_idx": int(di),
                        "method": method,
                        "top3_jaccard": float(jaccard3(a_ref, a_p)),
                        "top3_identical": bool(topk_set(a_ref, TOPK) == topk_set(a_p, TOPK)),
                    })
        if (pi + 1) % 10 == 0:
            print(f"  E2: {pi+1}/{len(work_indices)}  elapsed={(time.time()-t0)/60:.1f} min",
                  flush=True)

    stability, jaccard = {}, {}
    for method in ("streaming", "ig", "sg", "ks", "lime"):
        stability[method], jaccard[method] = {}, {}
        for ef in EPSILON_FRACS:
            sel = [r for r in records if r["method"] == method and r["eps_frac"] == ef]
            jaccard[method][ef] = float(np.mean([r["top3_jaccard"] for r in sel]))
            stability[method][ef] = float(np.mean([r["top3_identical"] for r in sel]))

    print("\n  mean Jaccard@3 at eta=0.9:", {m: round(jaccard[m][0.9], 3) for m in jaccard})
    print("  identical-3 rate at eta=0.9:", {m: round(stability[m][0.9], 3) for m in stability})

    # ---- E_eb: bootstrap CIs (reduced config: KS ns=50, N=40) ------------
    print(f"\nE_eb: bootstrap CIs on {len(eb_indices)} pts", flush=True)
    bg_idx_eb = rng.choice(X_test.shape[0], size=KSHAP_BACKGROUND, replace=False)
    bg_eb = X_test[bg_idx_eb]
    shap_eb, _ = make_kshap(probs, bg_eb, n_samples=KSHAP_NSAMPLES_EB)
    lime_eb, _ = make_lime(probs, X_test, n_samples=LIME_NSAMPLES_EB,
                           random_state=RANDOM_STATE)
    dir_rng_eb = np.random.default_rng(RANDOM_STATE + 400)

    eb_records = []
    t0 = time.time()
    for pi, (idx, r) in enumerate(zip(eb_indices, eb_radii)):
        x0 = X_test[idx]
        D = dir_rng_eb.standard_normal((K_DIRS, n_features))
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30
        phi_ref_k, phi_ref_l, phi_ref_g = shap_eb(x0), lime_eb(x0), logit_grad(net, x0)
        for ef in EPSILON_FRACS_EB:
            eps = ef * r
            jk, jl, jg = [], [], []
            for di in range(K_DIRS):
                xp = x0 + eps * D[di]
                jk.append(jaccard3(phi_ref_k, shap_eb(xp)))
                jl.append(jaccard3(phi_ref_l, lime_eb(xp)))
                jg.append(jaccard3(phi_ref_g, logit_grad(net, xp)))
            eb_records.append({
                "point_idx": int(idx), "eps_frac": float(ef),
                "jac3_kshap": float(np.mean(jk)),
                "jac3_lime": float(np.mean(jl)),
                "jac3_grad": float(np.mean(jg)),
            })
        if (pi + 1) % 10 == 0:
            print(f"  E_eb: {pi+1}/{len(eb_indices)}  elapsed={(time.time()-t0)/60:.1f} min",
                  flush=True)

    eb_ci = {}
    for ef in EPSILON_FRACS_EB:
        for method in ("kshap", "lime", "grad"):
            vals = np.array([rc["jac3_" + method] for rc in eb_records if rc["eps_frac"] == ef])
            mean, lo, hi = bootstrap_ci(vals, n_bootstrap=N_BOOTSTRAP, seed=RANDOM_STATE + 500)
            eb_ci[f"{method}_eps{ef}_mean"] = mean
            eb_ci[f"{method}_eps{ef}_ci_lo"] = lo
            eb_ci[f"{method}_eps{ef}_ci_hi"] = hi

    print("\n  E_eb bootstrap CIs (eta=0.9):")
    for method in ("kshap", "lime", "grad"):
        print(f"    {method}: {eb_ci[f'{method}_eps0.9_mean']:.3f} "
              f"[{eb_ci[f'{method}_eps0.9_ci_lo']:.3f}, {eb_ci[f'{method}_eps0.9_ci_hi']:.3f}]")

    results = {
        "experiment": "e2_adult_stability",
        "config": {
            "n_points": N_POINTS, "n_points_eb": N_POINTS_EB, "k_dirs": K_DIRS,
            "epsilon_fracs": EPSILON_FRACS, "epsilon_fracs_eb": EPSILON_FRACS_EB,
            "topk": TOPK, "ig_steps": IG_STEPS, "sg_steps": SG_STEPS,
            "sg_sigma": SG_SIGMA, "kshap_background": KSHAP_BACKGROUND,
            "kshap_nsamples": KSHAP_NSAMPLES, "kshap_nsamples_eb": KSHAP_NSAMPLES_EB,
            "lime_nsamples": LIME_NSAMPLES, "lime_nsamples_eb": LIME_NSAMPLES_EB,
            "n_bootstrap": N_BOOTSTRAP, "radius_floor": RADIUS_FLOOR,
            "random_state": RANDOM_STATE,
        },
        "work_indices": work_indices.tolist(),
        "work_radii": work_radii.tolist(),
        "stability": stability,
        "jaccard": jaccard,
        "e_eb_ci": eb_ci,
        "eb_records": eb_records,
        "records": records,
    }
    save_results(results, SAVE_PATH)


if __name__ == "__main__":
    main()