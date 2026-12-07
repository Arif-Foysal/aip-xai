#!/usr/bin/env python
"""Experiment E3f-grad — multi-seed replication for IG and SmoothGrad.

Extends the archived E3f multi-seed control (e3f_multiseed_e3c.py) to the
gradient-family explainers, closing the scope gap flagged in internal review:
IG and SmoothGrad were previously audited on the primary seed-42 models only
(Table 8), while Table 6 covered LIME / KernelSHAP / streaming gradient.

Reuses the exact E3f pipeline (same preprocessing, splits, model seeds 42-46,
same audited points, same perturbation directions via the shared RNG stream)
so the new aggregates are directly comparable with the archived LIME /
KernelSHAP / gradient rows in Table 6.

For each (dataset, seed):
  * retrain the MLP exactly as in E3f (same seed -> same weights),
  * recompute escape radii and re-pick the same 40 working points,
  * replay the same direction stream (rng 43) used for the other methods,
  * compute IG (zero baseline, 50 steps) and SmoothGrad (50 steps, sigma=0.1,
    stream 42) at x0 and at each perturbed point, then Jaccard@3.

Outputs: results/e3f_multiseed_grad.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.common import make_ig, make_smoothgrad  # noqa: E402

import experiments.e3f_multiseed_e3c as base  # noqa: E402

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

IG_STEPS = 50
SG_STEPS = 50
SG_SIGMA = 0.1


def main():
    results = {"seeds": base.SEEDS, "eta": base.ETA, "n_points": base.N_POINTS,
               "k_dirs": base.K_DIRS, "ig_steps": IG_STEPS,
               "smoothgrad": {"steps": SG_STEPS, "sigma": SG_SIGMA},
               "pipeline": "e3f-grad", "datasets": {}}
    for ds in base.DATASETS:
        X, y, NUM, CAT, test_size, max_iter, hidden = base.LOADERS[ds]()
        print(f"=== {ds}: rows={len(X)}  num={len(NUM)}  cat={len(CAT)}", flush=True)
        ds_out = []
        for seed in base.SEEDS:
            print(f"  [{ds} seed={seed}]", flush=True)
            # --- identical retrain/radius/point-selection as E3f run_seed ---
            from sklearn.model_selection import train_test_split
            X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
                X, y, test_size=test_size, stratify=y, random_state=seed)
            preproc = base.ColumnTransformer([("num", base.StandardScaler(), NUM),
                                              ("cat", base._ohe(), CAT)])
            X_tr = preproc.fit_transform(X_tr_raw).astype(np.float64)
            X_te = preproc.transform(X_te_raw).astype(np.float64)

            mlp = base.MLPClassifier(hidden_layer_sizes=hidden, activation="relu",
                                     max_iter=max_iter, random_state=seed,
                                     early_stopping=True, validation_fraction=0.1)
            mlp.fit(X_tr, y_tr)
            net = base.aip_core.ReLUMLP.from_sklearn(mlp)
            radii = np.empty(X_te.shape[0])
            for k in range(X_te.shape[0]):
                radii[k], _ = base.aip_core.escape_radius(net, X_te[k], norm="l2")
            keep = radii >= base.RADIUS_FLOOR
            indices_kept = np.arange(len(radii))[keep]
            radii_kept = radii[keep]
            rng = np.random.default_rng(base.RANDOM_STATE)
            pick = rng.choice(len(indices_kept), size=min(base.N_POINTS, len(indices_kept)),
                              replace=False)
            pick.sort()
            work_idx, work_r = indices_kept[pick], radii_kept[pick]

            # --- replay the same direction stream (rng 43) as E3f ---
            dir_rng = np.random.default_rng(base.RANDOM_STATE + 1)

            ig_baseline = X_te.mean(axis=0).astype(np.float64)
            ig = make_ig(net, ig_baseline, n_steps=IG_STEPS)
            sg_rng = np.random.default_rng(base.RANDOM_STATE)
            sg = make_smoothgrad(net, n_steps=SG_STEPS, sigma=SG_SIGMA, rng=sg_rng)

            ig_j3, sg_j3 = [], []
            for x0_i, r in zip(work_idx, work_r):
                x0 = X_te[x0_i]
                eps = base.ETA * r
                phi0_ig, phi0_sg = ig(x0), sg(x0)
                s0_ig, s0_sg = base.topk_set(phi0_ig), base.topk_set(phi0_sg)
                D = dir_rng.standard_normal((base.K_DIRS, x0.size))
                D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30
                for di in range(base.K_DIRS):
                    xp = x0 + eps * D[di]
                    p_ig, p_sg = ig(xp), sg(xp)
                    ig_j3.append(base.jaccard3(s0_ig, base.topk_set(p_ig)))
                    sg_j3.append(base.jaccard3(s0_sg, base.topk_set(p_sg)))

            ds_out.append({
                "dataset": ds, "seed": seed,
                "test_acc": float(mlp.score(X_te, y_te)),
                "agg": {
                    "ig__j3_mean": float(np.mean(ig_j3)),
                    "sg__j3_mean": float(np.mean(sg_j3)),
                },
            })
            print(f"    ig={ds_out[-1]['agg']['ig__j3_mean']:.4f} "
                  f"sg={ds_out[-1]['agg']['sg__j3_mean']:.4f} "
                  f"acc={ds_out[-1]['test_acc']:.4f}", flush=True)

        across = {}
        for metric in ds_out[0]["agg"]:
            vals = np.array([o["agg"][metric] for o in ds_out])
            across[metric] = {
                "per_seed": [float(v) for v in vals],
                "median": float(np.median(vals)),
                "iqr": [float(np.percentile(vals, 25)),
                        float(np.percentile(vals, 75))],
            }
        results["datasets"][ds] = {
            "per_seed": ds_out, "across_seeds": across,
            "n_features": int(X_te.shape[1]),
        }
        for metric in ("ig__j3_mean", "sg__j3_mean"):
            m = across[metric]
            print(f"    {ds} {metric}: {m['median']:.4f} "
                  f"[{m['iqr'][0]:.4f},{m['iqr'][1]:.4f}]", flush=True)

    results["n_seeds"] = len(base.SEEDS)
    results["experiment_complete"] = all(
        len(v["per_seed"]) == len(base.SEEDS) for v in results["datasets"].values())
    out = RESULTS_DIR / "e3f_multiseed_grad.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"Saved: {out}")
    return 0 if results["experiment_complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
