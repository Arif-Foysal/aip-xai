#!/usr/bin/env python
"""Experiment E3b' (E3c pipeline) — cross-dataset KernelSHAP budget sweep.

For each canonical E3c model, standard-cohort KernelSHAP is evaluated at
coalition budgets {100, 500, 2000} on N=80 test points, five directions,
eta=0.9. Reports mean/median Jaccard@3 over (point, direction) records and a
coalition-sampling self-noise floor at each budget (two independent draws of
the same x0 with the same background).

Outputs: results/e3b_budget_e3c.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import aip_core  # noqa: E402

import shap  # noqa: E402

from experiments.common import ReLULogitProba  # noqa: E402
from experiments.e3_replication import (  # noqa: E402
    load_adult_bundle, train_compas, train_german, train_diabetes,
    topk_jaccard, topk_set,
)

RESULTS_DIR = ROOT / "results"
N_POINTS = 80
K_DIRS = 5
ETA = 0.9
BUDGETS = [100, 500, 2000]
KSHAP_BACKGROUND = 50
RADIUS_FLOOR = 1e-5
RANDOM_STATE = 42
DATASETS = ("compas", "german", "diabetes", "adult")


def get_model(ds):
    if ds == "adult":
        net, X, y, _radii_1k, _idx = load_adult_bundle()
        radii = np.array([aip_core.escape_radius(net, X[i], norm="l2")[0]
                          for i in range(X.shape[0])])
        return ReLULogitProba(net).predict_proba, X, radii
    out = {"compas": train_compas, "german": train_german,
           "diabetes": train_diabetes}[ds]()
    net, mlp, X, y, X_train, acc = out
    radii = np.array(json.loads(
        (RESULTS_DIR / f"e3_replication_{ds}.json").read_text())["radii_full"])
    return mlp.predict_proba, X, radii


def kshap(explainer, x, nsamples):
    sv = explainer.shap_values(x.reshape(1, -1), nsamples=nsamples, silent=True)
    if isinstance(sv, list):
        return np.asarray(sv[1][0])
    arr = np.asarray(sv)
    return arr[0, :, 1] if arr.ndim == 3 else arr.flatten()


def run_dataset(ds):
    proba, X, radii = get_model(ds)
    keep = radii >= RADIUS_FLOOR
    idx_kept, r_kept = np.arange(len(radii))[keep], radii[keep]
    rng = np.random.default_rng(RANDOM_STATE)
    pick = rng.choice(len(idx_kept), size=min(N_POINTS, len(idx_kept)), replace=False)
    pick.sort()
    work_idx, work_r = idx_kept[pick], r_kept[pick]
    bg_idx = rng.choice(X.shape[0], size=KSHAP_BACKGROUND, replace=False)
    bg = X[bg_idx]

    dir_rng = np.random.default_rng(RANDOM_STATE + 1)
    dirs = {}
    for i in work_idx:
        D = dir_rng.standard_normal((K_DIRS, X.shape[1]))
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30
        dirs[int(i)] = D

    out = {"n_features": int(X.shape[1]), "n_points": int(len(work_idx)),
           "budgets": {}}
    for b in BUDGETS:
        ks = shap.KernelExplainer(proba, bg)
        j3, sn = [], []
        for i, r in zip(work_idx, work_r):
            x0 = X[i]
            phi0 = kshap(ks, x0, b)
            for d in range(K_DIRS):
                xp = x0 + ETA * r * dirs[int(i)][d]
                j3.append(topk_jaccard(topk_set(phi0, 3),
                                       topk_set(kshap(ks, xp, b), 3)))
            a = kshap(ks, x0, b)
            c = kshap(ks, x0, b)
            sn.append(topk_jaccard(topk_set(a, 3), topk_set(c, 3)))
        out["budgets"][str(b)] = {
            "j3_mean": float(np.mean(j3)),
            "j3_median": float(np.median(j3)),
            "self_noise_mean": float(np.mean(sn)),
            "self_noise_median": float(np.median(sn)),
        }
        print(f"  [{ds}] budget {b}: mean={np.mean(j3):.4f} "
              f"median={np.median(j3):.4f} self-noise={np.mean(sn):.4f}",
              flush=True)
    return out


def main():
    results = {"eta": ETA, "n_points": N_POINTS, "k_dirs": K_DIRS,
               "budgets": BUDGETS, "pipeline": "e3c", "datasets": {}}
    for ds in DATASETS:
        print(f"=== {ds}", flush=True)
        results["datasets"][ds] = run_dataset(ds)
    results["experiment_complete"] = len(results["datasets"]) == len(DATASETS)
    out = RESULTS_DIR / "e3b_budget_e3c.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
