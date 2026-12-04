#!/usr/bin/env python
"""Experiment E3f (E3c pipeline) — multi-seed replication.

Re-runs the five-seed control on the SAME preprocessing/split specification as
the canonical E3c replication:

  * Adult   : UCI adult.data, 80/20 stratified split, (32,32,16) MLP, max_iter 400
  * COMPAS  : data/raw/compas.csv (score_factor dropped), 75/25, (16,16), 800
  * German  : data/raw/german.csv (Kaggle variant), 75/25, (16,16), 800
  * Diabetes: 20k-row E3c subsample (rng 42, fixed across seeds), 75/25, (16,16), 800

For each dataset the split seed and the MLP initialization seed both equal the
run seed (42-46). Preprocessing is fit on the training split only. The output
format mirrors e3f_multiseed.py so the manuscript table can be rebuilt directly.

Outputs: results/e3f_multiseed_e3c.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import aip_core  # noqa: E402

from lime.lime_tabular import LimeTabularExplainer  # noqa: E402
import shap  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
RAW = ROOT / "data" / "raw"

SEEDS = [42, 43, 44, 45, 46]
N_POINTS = 40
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
# E3c preprocessing / split specification.
# ---------------------------------------------------------------------------
def load_adult():
    import pandas as pd
    cols = ["age", "workclass", "fnlwgt", "education", "education-num",
            "marital-status", "occupation", "relationship", "race", "sex",
            "capital-gain", "capital-loss", "hours-per-week", "native-country",
            "income"]
    df = pd.read_csv(RAW / "adult.data", names=cols, na_values=["?", " ?"],
                     skipinitialspace=True).dropna()
    df.columns = [c.replace(".", "-").strip() for c in df.columns]
    y = (df["income"].astype(str).str.strip().str.startswith(">50K")).astype(int).to_numpy()
    X = df.drop(columns=["income"])
    NUM = ["age", "fnlwgt", "education-num", "capital-gain",
           "capital-loss", "hours-per-week"]
    CAT = [c for c in X.columns if c not in NUM]
    return X, y, NUM, CAT, 0.20, 400, (32, 32, 16)


def load_compas():
    import pandas as pd
    df = pd.read_csv(RAW / "compas.csv")
    target_col = "Two_yr_Recidivism"
    drop = ["score_factor"] if "score_factor" in df.columns else []
    y = df[target_col].astype(int).to_numpy()
    X = df.drop(columns=[target_col] + drop)
    return X, y, list(X.columns), [], 0.25, 800, (16, 16)


def load_german():
    import pandas as pd
    df = pd.read_csv(RAW / "german.csv")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    yraw = df["Risk"]
    if yraw.dtype.kind == "O":
        y = (yraw.astype(str).str.strip() == "bad").astype(int).to_numpy()
    else:
        y = yraw.astype(int).to_numpy()
    X = df.drop(columns=["Risk"])
    for col in X.columns:
        if X[col].dtype.kind == "O":
            X[col] = X[col].fillna("NA")
    NUM = [c for c in X.columns if X[c].dtype.kind != "O"]
    CAT = [c for c in X.columns if X[c].dtype.kind == "O"]
    return X, y, NUM, CAT, 0.25, 800, (16, 16)


DIABETES_DROP_COLS = [
    "encounter_id", "patient_nbr",
    "weight", "payer_code", "medical_specialty",
    "examide", "citoglipton",
    "diag_1", "diag_2", "diag_3",
]
DIABETES_SAMPLE_LIMIT = 20000


def load_diabetes():
    import pandas as pd
    rng = np.random.default_rng(RANDOM_STATE)
    df = pd.read_csv(RAW / "diabetic_data.csv", low_memory=False)
    df = df.drop(columns=[c for c in DIABETES_DROP_COLS if c in df.columns])
    df = df.replace("?", np.nan)
    for c in df.columns:
        if df[c].isna().any():
            mv = df[c].mode(dropna=True)
            if len(mv) > 0:
                df[c] = df[c].fillna(mv.iloc[0])
    y = (df["readmitted"].astype(str).str.strip() == "<30").astype(int).to_numpy()
    X = df.drop(columns=["readmitted"])
    if len(X) > DIABETES_SAMPLE_LIMIT:
        idx = rng.choice(len(X), size=DIABETES_SAMPLE_LIMIT, replace=False)
        X = X.iloc[idx].reset_index(drop=True)
        y = y[idx]
    NUM = [c for c in X.columns if X[c].dtype.kind != "O"]
    CAT = [c for c in X.columns if X[c].dtype.kind == "O"]
    return X, y, NUM, CAT, 0.25, 800, (16, 16)


LOADERS = {"adult": load_adult, "compas": load_compas,
           "german": load_german, "diabetes": load_diabetes}


def _ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


# ---------------------------------------------------------------------------
# Metrics / explainers (identical to e3f_multiseed.py).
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


def logit_grad(net, x):
    h = x
    J = None
    for ell in range(net.n_layers - 1):
        W, b = net.weights[ell], net.biases[ell]
        J = W if J is None else W @ J
        a = W @ h + b
        mask = a > 0.0
        J = J * mask[:, None]
        h = np.where(mask, a, 0.0)
    return (net.weights[-1] @ J).flatten()


def sample_in_ball(x0, r, m, rng_local):
    n = x0.size
    dirs = rng_local.standard_normal((m, n))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-30
    R = INAIP_FRAC * r
    rs = R * (rng_local.random(m) ** (1.0 / n))
    return x0 + dirs * rs[:, None]


def make_explainers(mlp, X_test, rng):
    bg_idx = rng.choice(X_test.shape[0], size=KSHAP_BACKGROUND, replace=False)
    bg = X_test[bg_idx]
    ks = shap.KernelExplainer(mlp.predict_proba, bg)
    lime = LimeTabularExplainer(
        X_test, feature_names=[f"f{i}" for i in range(X_test.shape[1])],
        class_names=["0", "1"], discretize_continuous=False,
        mode="classification", random_state=RANDOM_STATE,
    )

    def kshap_global(x):
        sv = ks.shap_values(x.reshape(1, -1), nsamples=KSHAP_NSAMPLES, silent=True)
        if isinstance(sv, list):
            return np.asarray(sv[1][0])
        arr = np.asarray(sv)
        return arr[0, :, 1] if arr.ndim == 3 else arr.flatten()

    def lime_global(x):
        e = lime.explain_instance(x, mlp.predict_proba,
                                  num_features=X_test.shape[1],
                                  num_samples=LIME_NSAMPLES)
        out = np.zeros(X_test.shape[1])
        for fi, w in e.as_map()[1]:
            out[fi] = w
        return out

    return kshap_global, lime_global


def kshap_inaip(mlp, x, x0, r, rng_local):
    bg = sample_in_ball(x0, r, KSHAP_BACKGROUND, rng_local)
    expl = shap.KernelExplainer(mlp.predict_proba, bg)
    sv = expl.shap_values(x.reshape(1, -1), nsamples=KSHAP_NSAMPLES, silent=True)
    if isinstance(sv, list):
        return np.asarray(sv[1][0])
    arr = np.asarray(sv)
    return arr[0, :, 1] if arr.ndim == 3 else arr.flatten()


def lime_inaip(mlp, x, x0, r, rng_local):
    train = sample_in_ball(x0, r, max(LIME_NSAMPLES, 200), rng_local)
    expl = LimeTabularExplainer(
        train, feature_names=[f"f{i}" for i in range(x0.size)],
        class_names=["0", "1"], discretize_continuous=False,
        mode="classification", random_state=RANDOM_STATE,
    )
    e = expl.explain_instance(x, mlp.predict_proba,
                              num_features=x0.size, num_samples=LIME_NSAMPLES)
    out = np.zeros(x0.size)
    for fi, w in e.as_map()[1]:
        out[fi] = w
    return out


# ---------------------------------------------------------------------------
# Per (dataset, seed): retrain + radii + two-cohort sweep.
# ---------------------------------------------------------------------------
def run_seed(ds, seed, X, y, NUM, CAT, test_size, max_iter, hidden):
    preproc = ColumnTransformer([("num", StandardScaler(), NUM),
                                 ("cat", _ohe(), CAT)])
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    X_tr = preproc.fit_transform(X_tr_raw).astype(np.float64)
    X_te = preproc.transform(X_te_raw).astype(np.float64)

    mlp = MLPClassifier(hidden_layer_sizes=hidden, activation="relu",
                        max_iter=max_iter, random_state=seed,
                        early_stopping=True, validation_fraction=0.1)
    mlp.fit(X_tr, y_tr)
    acc = float(mlp.score(X_te, y_te))
    y_pred = mlp.predict(X_te)
    bal_acc = float(balanced_accuracy_score(y_te, y_pred))
    try:
        auc = float(roc_auc_score(y_te, mlp.predict_proba(X_te)[:, 1]))
    except Exception:
        auc = float("nan")

    net = aip_core.ReLUMLP.from_sklearn(mlp)
    radii = np.empty(X_te.shape[0])
    for k in range(X_te.shape[0]):
        radii[k], _ = aip_core.escape_radius(net, X_te[k], norm="l2")

    keep = radii >= RADIUS_FLOOR
    indices_kept = np.arange(len(radii))[keep]
    radii_kept = radii[keep]
    rng = np.random.default_rng(RANDOM_STATE)
    pick = rng.choice(len(indices_kept), size=min(N_POINTS, len(indices_kept)),
                      replace=False)
    pick.sort()
    work_idx, work_r = indices_kept[pick], radii_kept[pick]

    ks_g, lime_g = make_explainers(mlp, X_te, rng)
    dir_rng = np.random.default_rng(RANDOM_STATE + 1)
    inaip_rng = np.random.default_rng(RANDOM_STATE + 7)

    recs = []
    for x0_i, r in zip(work_idx, work_r):
        x0 = X_te[x0_i]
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
                    "point": int(x0_i), "dir": int(di), "seed": seed,
                    "cohort": key[0], "method": key[1],
                    "j3": float(jaccard3(topk_set(phi_r), topk_set(phi_p))),
                    "sj3": float(soft_jaccard3(phi_r, phi_p)),
                })

    g_j3 = []
    for x0_i, r in zip(work_idx, work_r):
        x0 = X_te[x0_i]
        eps = ETA * r
        for di in range(K_DIRS):
            D = dir_rng.standard_normal(x0.size)
            D /= np.linalg.norm(D) + 1e-30
            g0 = logit_grad(net, x0)
            gp = logit_grad(net, x0 + eps * D)
            g_j3.append(jaccard3(topk_set(g0), topk_set(gp)))

    agg = {}
    for cohort in ("std", "inaip"):
        for method in ("kshap", "lime"):
            sel = [r for r in recs if r["cohort"] == cohort and r["method"] == method]
            j = np.array([r["j3"] for r in sel])
            s = np.array([r["sj3"] for r in sel])
            agg[f"{cohort}__{method}__j3_mean"] = float(j.mean())
            agg[f"{cohort}__{method}__j3_median"] = float(np.median(j))
            agg[f"{cohort}__{method}__sj3_mean"] = float(s.mean())
    agg["grad__j3_mean"] = float(np.mean(g_j3)) if g_j3 else float("nan")

    return {
        "dataset": ds, "seed": seed, "test_acc": acc, "balanced_acc": bal_acc,
        "auc": auc, "n_features": int(X_te.shape[1]),
        "n_work": int(len(work_idx)),
        "r_median": float(np.median(work_r)),
        "agg": agg,
    }


def main():
    results = {"seeds": SEEDS, "eta": ETA, "n_points": N_POINTS,
               "k_dirs": K_DIRS,
               "kshap": {"background": KSHAP_BACKGROUND, "nsamples": KSHAP_NSAMPLES},
               "lime_nsamples": LIME_NSAMPLES,
               "pipeline": "e3c", "datasets": {}}
    for ds in DATASETS:
        X, y, NUM, CAT, test_size, max_iter, hidden = LOADERS[ds]()
        print(f"=== {ds}: rows={len(X)}  num={len(NUM)}  cat={len(CAT)}", flush=True)
        ds_out = []
        for seed in SEEDS:
            print(f"  [{ds} seed={seed}]", flush=True)
            ds_out.append(run_seed(ds, seed, X, y, NUM, CAT,
                                   test_size, max_iter, hidden))
            print(f"    acc={ds_out[-1]['test_acc']:.4f} "
                  f"nfeat={ds_out[-1]['n_features']}", flush=True)
        across = {}
        for metric in ds_out[0]["agg"]:
            vals = np.array([o["agg"][metric] for o in ds_out])
            across[metric] = {
                "per_seed": [float(v) for v in vals],
                "median": float(np.median(vals)),
                "iqr": [float(np.percentile(vals, 25)),
                        float(np.percentile(vals, 75))],
            }
        accs = [o["test_acc"] for o in ds_out]
        results["datasets"][ds] = {
            "per_seed": ds_out, "across_seeds": across,
            "n_features": ds_out[0]["n_features"],
            "acc_median": float(np.median(accs)),
            "acc_iqr": [float(np.percentile(accs, 25)),
                        float(np.percentile(accs, 75))],
        }
        for metric in ("std__kshap__j3_mean", "std__lime__j3_mean",
                       "inaip__kshap__j3_mean", "inaip__lime__j3_mean"):
            m = across[metric]
            print(f"    {ds} {metric}: {m['median']:.4f} "
                  f"[{m['iqr'][0]:.4f},{m['iqr'][1]:.4f}]", flush=True)

    results["n_seeds"] = len(SEEDS)
    results["experiment_complete"] = all(
        len(v["per_seed"]) == len(SEEDS) for v in results["datasets"].values())
    out = RESULTS_DIR / "e3f_multiseed_e3c.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"Saved: {out}")
    return 0 if results["experiment_complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
