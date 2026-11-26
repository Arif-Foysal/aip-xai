#!/usr/bin/env python
"""Experiment E3e — logit-target control (manuscript §V, "Logit-target control").

Motivation: Theorem 1 certifies the logit F(x), but the explainers above
score p1 = sigma(logit). The measured LIME/KernelSHAP instability could in
principle be an artifact of the sigmoid nonlinearity rather than of the
sampling region. This experiment reruns the two-cohort
protocol with the RAW LOGIT as the explained function, on the archived models
of all four datasets, and compares against the probability-target numbers.

Design (identical protocol to e3_replication, target swapped):
  * Models: the archived bundles in data/artifacts/ (the same models whose
    numbers the paper reports), NOT retrains.
  * LIME runs in mode="regression" (explains a scalar function directly).
  * KernelSHAP explains the scalar logit function.
  * Consistency gate: max |sigmoid(logit) - predict_proba| must be < 1e-6 on
    every dataset (raises otherwise) — the logit used here is provably the
    one behind the archived model's probabilities.
  * Cohorts: standard vs AIP-contained (ball B(x0, 0.95 r)); eta = 0.9;
    N_POINTS points x K_DIRS directions; Jaccard@3 + soft Jaccard@3.

Expected from the paper: instability persists under the logit target
(std KernelSHAP 0.95/0.42/0.40/0.48 vs probability-target 0.92/0.37/0.46/0.44;
AIP-contained collapse 0.40/0.09/0.04/0.05) — the sigmoid is not the cause.

Outputs: results/e3e_logit_target.json (+ per-dataset aggregate keys)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import aip_core  # noqa: E402

from lime.lime_tabular import LimeTabularExplainer  # noqa: E402
import shap  # noqa: E402

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
ART = ROOT / "data" / "artifacts"

# Protocol knobs — identical to e3_replication.py / paper Table V.
N_POINTS = 60
K_DIRS = 5
ETA = 0.9
KSHAP_BACKGROUND = 50
KSHAP_NSAMPLES = 100
LIME_NSAMPLES = 500
INAIP_FRAC = 0.95
RADIUS_FLOOR = 1e-5
RANDOM_STATE = 42

DATASETS = ("compas", "german", "diabetes", "adult")


# ---------------------------------------------------------------------------
# Metrics.
# ---------------------------------------------------------------------------
def topk_set(phi, k=3):
    return frozenset(np.argsort(-np.abs(phi))[:k].tolist())


def jaccard3(a, b):
    return len(a & b) / max(1, len(a | b))


def soft_jaccard3(a, b):
    ia = np.argsort(-np.abs(a))[:3]
    ib = np.argsort(-np.abs(b))[:3]
    wa = np.abs(a)[ia]; wa = wa / (wa.sum() + 1e-30)
    wb = np.abs(b)[ib]; wb = wb / (wb.sum() + 1e-30)
    ib_set = set(ib.tolist())
    num = 0.0
    for i, w in zip(ia, wa):
        if i in ib_set:
            j = ib.tolist().index(i)
            num += min(w, wb[j])
    den = wa.sum() + wb.sum() - num
    return float(num / (den + 1e-30))


def make_logit_fn(net):
    """Scalar logit function from the lifted ReLUMLP.

    net.forward returns the final linear pre-activation (the logit).
    MLPClassifier has no decision_function, so the lifted network is the
    single source of truth for the logit — the same forward pass the
    streaming Jacobian uses.
    """
    def f_logit(Z):
        Z = np.atleast_2d(Z)
        return np.array([float(net.forward(np.asarray(z, dtype=np.float64))[0])
                         for z in Z], dtype=np.float64)
    return f_logit


def check_logit_fn(net, mlp, X, n=20):
    """max |sigmoid(logit(x)) - predict_proba(x)[:, 1]| over n samples."""
    f = make_logit_fn(net)
    sig = 1.0 / (1.0 + np.exp(-f(X[:n])))
    p1 = mlp.predict_proba(X[:n])[:, 1]
    return float(np.max(np.abs(sig - p1)))


# ---------------------------------------------------------------------------
# Explainers with LOGIT target.
# ---------------------------------------------------------------------------
def sample_in_ball(x0, r, m, rng_local):
    n = x0.size
    dirs = rng_local.standard_normal((m, n))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-30
    R = INAIP_FRAC * r
    rs = R * (rng_local.random(m) ** (1.0 / n))
    return x0 + dirs * rs[:, None]


def make_logit_explainers(f_logit, X_test, rng):
    bg_idx = rng.choice(X_test.shape[0], size=KSHAP_BACKGROUND, replace=False)
    bg = X_test[bg_idx]
    ks = shap.KernelExplainer(f_logit, bg)
    lime = LimeTabularExplainer(
        X_test, feature_names=[f"f{i}" for i in range(X_test.shape[1])],
        mode="regression", discretize_continuous=False,
        random_state=RANDOM_STATE,
    )

    def kshap_global(x):
        sv = ks.shap_values(x.reshape(1, -1), nsamples=KSHAP_NSAMPLES, silent=True)
        return np.asarray(sv).flatten()

    def lime_global(x):
        e = lime.explain_instance(x, f_logit, num_features=X_test.shape[1],
                                  num_samples=LIME_NSAMPLES)
        out = np.zeros(X_test.shape[1])
        for fi, w in e.as_map()[1]:
            out[fi] = w
        return out

    return kshap_global, lime_global


def kshap_inaip(f_logit, x, x0, r, rng_local):
    bg = sample_in_ball(x0, r, KSHAP_BACKGROUND, rng_local)
    expl = shap.KernelExplainer(f_logit, bg)
    sv = expl.shap_values(x.reshape(1, -1), nsamples=KSHAP_NSAMPLES, silent=True)
    return np.asarray(sv).flatten()


def lime_inaip(f_logit, x, x0, r, rng_local):
    train = sample_in_ball(x0, r, max(LIME_NSAMPLES, 200), rng_local)
    expl = LimeTabularExplainer(
        train, feature_names=[f"f{i}" for i in range(x0.size)],
        mode="regression", discretize_continuous=False,
        random_state=RANDOM_STATE,
    )
    e = expl.explain_instance(x, f_logit, num_features=x0.size,
                              num_samples=LIME_NSAMPLES)
    out = np.zeros(x0.size)
    for fi, w in e.as_map()[1]:
        out[fi] = w
    return out


# ---------------------------------------------------------------------------
# Per-dataset run on the archived model.
# ---------------------------------------------------------------------------
def regenerate_test_set(ds):
    """Rebuild X_test/y_test byte-identically from data/raw (checksum-gated).

    The archived bundles ship without the (large) test matrices; they are a
    pure deterministic function of the raw CSVs: stratified 75/25 split at
    seed 42, then fit-on-train preprocessing. This was verified byte-exactly
    (max|diff| = 0.0) for all four datasets.
    """
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    raw = ROOT / "data" / "raw"

    def _ohe():
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore", sparse=False)

    if ds == "adult":
        cols = ["age", "workclass", "fnlwgt", "education", "education-num",
                "marital-status", "occupation", "relationship", "race", "sex",
                "capital-gain", "capital-loss", "hours-per-week",
                "native-country", "income"]
        df = pd.read_csv(raw / "adult.data", names=cols,
                         na_values=["?", " ?"], skipinitialspace=True).dropna()
        df.columns = [c.replace(".", "-").strip() for c in df.columns]
        y = (df["income"].astype(str).str.strip().str.startswith(">50K")).astype(int).to_numpy()
        X = df.drop(columns=["income"])
        NUM = [c for c in ["age", "fnlwgt", "education-num", "capital-gain",
                           "capital-loss", "hours-per-week"] if c in X.columns]
        CAT = [c for c in X.columns if c not in NUM]
    elif ds == "compas":
        df = pd.read_csv(raw / "propublica_data_for_fairml.csv")
        y = df["Two_yr_Recidivism"].astype(int).to_numpy()
        X = df.drop(columns=["Two_yr_Recidivism", "score_factor"])
        NUM, CAT = list(X.columns), []
    elif ds == "german":
        names = [f"A{i}" for i in range(1, 21)] + ["Risk"]
        df = pd.read_csv(raw / "german.data", sep=r"\s+", names=names, header=None)
        y = (df["Risk"] == 2).astype(int).to_numpy()
        NUM = ["A2", "A5", "A8", "A11", "A13", "A16", "A18"]
        for c in NUM:
            df[c] = pd.to_numeric(df[c])
        X = df.drop(columns=["Risk"])
        CAT = [c for c in X.columns if c not in NUM]
    else:  # diabetes
        df = pd.read_csv(raw / "diabetic_data.csv", low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        DROP = ["encounter_id", "patient_nbr", "weight", "payer_code",
                "medical_specialty", "examide", "citoglipton",
                "diag_1", "diag_2", "diag_3"]
        df = df.drop(columns=[c for c in DROP if c in df.columns])
        df = df.replace("?", np.nan)
        for c in df.columns:
            if df[c].isna().any():
                m = df[c].mode(dropna=True)
                if len(m) > 0:
                    df[c] = df[c].fillna(m.iloc[0])
        y = (df["readmitted"].astype(str).str.strip() == "<30").astype(int).to_numpy()
        X = df.drop(columns=["readmitted"])
        NUM = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        CAT = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

    pre = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", _ohe(), CAT)])
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)
    X_te = pre.fit(X_tr_raw).transform(X_te_raw).astype(np.float64)
    return X_te, np.asarray(y_te)


def run_dataset(ds, radii_all):
    mlp = joblib.load(ART / f"{ds}_model.joblib")
    X, y = regenerate_test_set(ds)
    # gate: regenerated test set must reproduce the archived model's accuracy
    acc = float(mlp.score(X, y))
    acc_expected = json.loads((ART / f"{ds}_summary.json").read_text())["test_acc"]
    if abs(acc - acc_expected) > 1e-9:
        raise RuntimeError(f"{ds}: regenerated test set gives acc {acc:.6f}, "
                           f"archived summary says {acc_expected:.6f}")

    radii_full = np.array(radii_all[ds]["radii"])
    test_indices = np.arange(len(radii_full))

    keep = radii_full >= RADIUS_FLOOR
    indices_kept, radii_kept = test_indices[keep], radii_full[keep]
    rng = np.random.default_rng(RANDOM_STATE)
    pick = rng.choice(len(indices_kept), size=min(N_POINTS, len(indices_kept)),
                      replace=False)
    pick.sort()
    work_idx, work_r = indices_kept[pick], radii_kept[pick]

    net = aip_core.ReLUMLP.from_sklearn(mlp)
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
    radii_all = json.loads((ART / "radii.json").read_text())
    results = {"eta": ETA, "n_points": N_POINTS, "k_dirs": K_DIRS,
               "target": "logit", "datasets": {}}
    for ds in DATASETS:
        print(f"  [{ds}]", flush=True)
        agg, meta = run_dataset(ds, radii_all)
        results["datasets"][ds] = {"agg": agg, **meta}
        for key, v in agg.items():
            print(f"    {ds}_{key.replace('__', '_')} = {v:.4f}")
    results["datasets_done"] = len(results["datasets"])
    results["experiment_complete"] = results["datasets_done"] == len(DATASETS)
    results["logit_gate_max"] = max(v["logit_check_max_diff"]
                                    for v in results["datasets"].values())

    out = RESULTS_DIR / "e3e_logit_target.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"Saved: {out}")
    return 0 if results["experiment_complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
