#!/usr/bin/env python
"""Experiment E3e (E3c pipeline) — logit-target control.

Repeats the logit-target control on the canonical E3c models:
  * Adult    : archived 103-feature bundle (data/adult_model)
  * COMPAS   : E3c deterministic retrain (data/raw/compas.csv, 10 features)
  * German   : E3c deterministic retrain (data/raw/german.csv, 26 features)
  * Diabetes : E3c deterministic retrain (20k subsample, 96 features)

The protocol is unchanged from e3e_logit_target.py (N=60 points, 5 directions,
eta=0.9, standard and AIP-contained cohorts, logit target). Radii for the
retrained datasets are taken from the E3c replication JSON; Adult radii are
recomputed from the bundle.

Outputs: results/e3e_logit_target_e3c.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import aip_core  # noqa: E402

from experiments.common import ReLULogitProba  # noqa: E402
from experiments.e3_replication import (  # noqa: E402
    load_adult_bundle, train_compas, train_german, train_diabetes,
)
from experiments.e3e_logit_utils import (  # noqa: E402
    ETA, K_DIRS, N_POINTS, RADIUS_FLOOR, RANDOM_STATE,
    check_logit_fn, jaccard3, kshap_inaip, lime_inaip, make_logit_explainers,
    make_logit_fn, soft_jaccard3, topk_set,
)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
DATASETS = ("compas", "german", "diabetes", "adult")


def get_model(ds):
    """Return (net, mlp_like, X_test, y_test, radii_full, expected_acc)."""
    if ds == "adult":
        net, X, y, _radii_1k, _idx = load_adult_bundle()
        radii = np.array([aip_core.escape_radius(net, X[i], norm="l2")[0]
                          for i in range(X.shape[0])])
        mlp = ReLULogitProba(net)
        meta = json.loads((ROOT / "data" / "adult_model" / "model_meta.json").read_text())
        return net, mlp, X, y, radii, float(meta["test_accuracy"])
    out = {"compas": train_compas, "german": train_german,
           "diabetes": train_diabetes}[ds]()
    net, mlp, X, y, X_train, acc = out
    radii = np.array(json.loads(
        (RESULTS_DIR / f"e3_replication_{ds}.json").read_text())["radii_full"])
    return net, mlp, X, y, radii, float(acc)


def run_dataset(ds):
    net, mlp, X, y, radii_full, acc_expected = get_model(ds)
    if hasattr(mlp, "score"):
        acc = float(mlp.score(X, y))
    else:
        acc = float(np.mean((mlp.predict_proba(X)[:, 1] >= 0.5) == y))
    if abs(acc - acc_expected) > 1e-9:
        raise RuntimeError(f"{ds}: acc {acc:.6f} != expected {acc_expected:.6f}")

    keep = radii_full >= RADIUS_FLOOR
    indices_kept, radii_kept = np.arange(len(radii_full))[keep], radii_full[keep]
    rng = np.random.default_rng(RANDOM_STATE)
    pick = rng.choice(len(indices_kept), size=min(N_POINTS, len(indices_kept)),
                      replace=False)
    pick.sort()
    work_idx, work_r = indices_kept[pick], radii_kept[pick]

    f_logit = make_logit_fn(net)
    dmax = check_logit_fn(net, mlp, X)
    if dmax > 1e-6:
        raise RuntimeError(f"{ds}: logit fn diverges from predict_proba ({dmax:.2e})")

    ks_g, lime_g = make_logit_explainers(f_logit, X, rng)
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
            ("inaip", "kshap"): kshap_inaip(f_logit, x0, x0, r, inaip_rng),
            ("inaip", "lime"): lime_inaip(f_logit, x0, x0, r, inaip_rng),
        }
        eps = ETA * r
        for di in range(K_DIRS):
            xp = x0 + eps * D[di]
            outs = {
                ("std", "kshap"): ks_g(xp),
                ("std", "lime"): lime_g(xp),
                ("inaip", "kshap"): kshap_inaip(f_logit, xp, x0, r, inaip_rng),
                ("inaip", "lime"): lime_inaip(f_logit, xp, x0, r, inaip_rng),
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
                 "test_accuracy": acc, "logit_check_max_diff": dmax}


def main():
    results = {"eta": ETA, "n_points": N_POINTS, "k_dirs": K_DIRS,
               "target": "logit", "pipeline": "e3c", "datasets": {}}
    for ds in DATASETS:
        print(f"  [{ds}]", flush=True)
        agg, meta = run_dataset(ds)
        results["datasets"][ds] = {"agg": agg, **meta}
        print(f"    {ds} nfeat={meta['n_features']} acc={meta['test_accuracy']:.4f} "
              f"gate={meta['logit_check_max_diff']:.1e}", flush=True)
        for key, v in agg.items():
            print(f"    {ds}_{key.replace('__', '_')} = {v:.4f}", flush=True)
    results["datasets_done"] = len(results["datasets"])
    results["experiment_complete"] = results["datasets_done"] == len(DATASETS)
    results["logit_gate_max"] = max(v["logit_check_max_diff"]
                                    for v in results["datasets"].values())
    out = RESULTS_DIR / "e3e_logit_target_e3c.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"Saved: {out}")
    return 0 if results["experiment_complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
