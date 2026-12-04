#!/usr/bin/env python
"""Experiment E3e-baseline (E3c pipeline) — probability-target control.

Companion to e3e_logit_target_e3c.py: identical models, test points, and
perturbation directions, but the explained target is the class-1 probability
p1 = sigma(F1) (LIME classification mode, KernelSHAP on predict_proba). This
gives a matched within-run probability-target baseline for the logit-target
comparison, instead of mixing N=80 budget-sweep values with N=60 E3e values.

Outputs: results/e3e_prob_target_e3c.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e3e_logit_target_e3c import get_model  # noqa: E402
from experiments.e3e_logit_utils import (  # noqa: E402
    ETA, K_DIRS, N_POINTS, RADIUS_FLOOR, RANDOM_STATE, jaccard3, soft_jaccard3,
    topk_set,
)
from experiments.e3f_multiseed_e3c import (  # noqa: E402
    kshap_inaip, lime_inaip, make_explainers,
)

RESULTS_DIR = ROOT / "results"
DATASETS = ("compas", "german", "diabetes", "adult")


def run_dataset(ds):
    net, mlp, X, y, radii_full, acc_expected = get_model(ds)
    if hasattr(mlp, "score"):
        acc = float(mlp.score(X, y))
    else:
        acc = float(np.mean((mlp.predict_proba(X)[:, 1] >= 0.5) == y))
    if abs(acc - acc_expected) > 1e-9:
        raise RuntimeError(f"{ds}: acc {acc:.6f} != expected {acc_expected:.6f}")

    keep = radii_full >= RADIUS_FLOOR
    idx_kept, r_kept = np.arange(len(radii_full))[keep], radii_full[keep]
    rng = np.random.default_rng(RANDOM_STATE)
    pick = rng.choice(len(idx_kept), size=min(N_POINTS, len(idx_kept)), replace=False)
    pick.sort()
    work_idx, work_r = idx_kept[pick], r_kept[pick]

    ks_g, lime_g = make_explainers(mlp, X, rng)
    dir_rng = np.random.default_rng(RANDOM_STATE + 1)
    inaip_rng = np.random.default_rng(RANDOM_STATE + 7)

    recs = []
    for x0_i, r in zip(work_idx, work_r):
        x0 = X[x0_i]
        D = dir_rng.standard_normal((K_DIRS, x0.size))
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30
        ref = {
            ("std", "kshap"): ks_g(x0),
            ("std", "lime"): lime_g(x0),
            ("inaip", "kshap"): kshap_inaip(mlp, x0, x0, r, inaip_rng),
            ("inaip", "lime"): lime_inaip(mlp, x0, x0, r, inaip_rng),
        }
        eps = ETA * r
        for di in range(K_DIRS):
            xp = x0 + eps * D[di]
            outs = {
                ("std", "kshap"): ks_g(xp),
                ("std", "lime"): lime_g(xp),
                ("inaip", "kshap"): kshap_inaip(mlp, xp, x0, r, inaip_rng),
                ("inaip", "lime"): lime_inaip(mlp, xp, x0, r, inaip_rng),
            }
            for key, phi_p in outs.items():
                phi_r = ref[key]
                recs.append({
                    "point": int(x0_i), "dir": int(di),
                    "cohort": key[0], "method": key[1],
                    "j3": float(jaccard3(topk_set(phi_r), topk_set(phi_p))),
                    "sj3": float(soft_jaccard3(phi_r, phi_p)),
                })

    agg = {}
    for cohort in ("std", "inaip"):
        for method in ("kshap", "lime"):
            sel = [r for r in recs if r["cohort"] == cohort and r["method"] == method]
            j = np.array([r["j3"] for r in sel])
            s = np.array([r["sj3"] for r in sel])
            agg[f"{cohort}__{method}__j3_mean"] = float(j.mean())
            agg[f"{cohort}__{method}__j3_median"] = float(np.median(j))
            agg[f"{cohort}__{method}__sj3_mean"] = float(s.mean())
    return agg, {"n_features": int(X.shape[1]), "n_points": int(len(work_idx)),
                 "test_accuracy": acc}


def main():
    results = {"eta": ETA, "n_points": N_POINTS, "k_dirs": K_DIRS,
               "target": "probability", "pipeline": "e3c", "datasets": {}}
    for ds in DATASETS:
        print(f"  [{ds}]", flush=True)
        agg, meta = run_dataset(ds)
        results["datasets"][ds] = {"agg": agg, **meta}
        print(f"    {ds} nfeat={meta['n_features']} acc={meta['test_accuracy']:.4f}",
              flush=True)
        for key, v in agg.items():
            print(f"    {ds}_{key.replace('__', '_')} = {v:.4f}", flush=True)
    results["datasets_done"] = len(results["datasets"])
    results["experiment_complete"] = results["datasets_done"] == len(DATASETS)
    out = RESULTS_DIR / "e3e_prob_target_e3c.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"Saved: {out}")
    return 0 if results["experiment_complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
