"""Experiment E3f-Adult rerun — frozen 103-column preprocessing.

The original E3f Adult arm refit preprocessing from the raw UCI adult.data file,
whose one-hot expansion (drop='if_binary' not applied) yielded 104 inputs instead
of the archived 103-input bundle. This rerun freezes the categorical level set and
column layout to exactly 103 features (6 standardized numeric + 97 one-hot with
the binary sex column collapsed), fit once on the full cleaned pool and reused
for every seed, so all five models receive an identical feature representation.

Split: 80/20 stratified per seed (test fraction 0.20001989258006764 = 6033/30162,
matching the archived bundle). The MLP configuration mirrors the archived primary
model: MLPClassifier(32,32,16), relu, max_iter=400, early_stopping=True,
validation_fraction=0.1, initialization seed = run seed.

Two-cohort protocol mirrors e3f_multiseed_e3c.py (N=40 audited points, 5
directions, eta=0.9, KernelSHAP 100 coalitions/50-row background, LIME 500
samples), with the frozen 103-column representation throughout.

Outputs: results/e3f_adult_103col.json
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
TEST_SIZE = 0.20001989258006764  # 6033/30162, matches the archived bundle

COLS = ["age", "workclass", "fnlwgt", "education", "education-num",
        "marital-status", "occupation", "relationship", "race", "sex",
        "capital-gain", "capital-loss", "hours-per-week", "native-country",
        "income"]
NUM = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss",
       "hours-per-week"]


def load_pool():
    import pandas as pd
    df = pd.read_csv(RAW / "adult.data", names=COLS, na_values=["?", " ?"],
                     skipinitialspace=True).dropna()
    df.columns = [c.replace(".", "-").strip() for c in df.columns]
    y = (df["income"].astype(str).str.strip().str.startswith(">50K")).astype(int).to_numpy()
    X = df.drop(columns=["income"])
    CAT = [c for c in X.columns if X[c].dtype.kind == "O"]
    return X, y, NUM, CAT


def frozen_preproc(X, NUM, CAT):
    """Fit ONCE on the full cleaned pool; the level set and column layout are
    then frozen across all seeds (identical 103-feature representation)."""
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary",
                              sparse_output=False), CAT),
    ])
    pre.fit(X)
    return pre


# --- metrics / explainers (mirror e3f_multiseed_e3c.py) ---------------------
def topk_set(phi, k=3):
    return frozenset(np.argsort(-np.abs(phi))[:k].tolist())


def jaccard3(a, b):
    return len(a & b) / max(1, len(a | b))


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


def run_seed(seed, pre, X, y):
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)
    X_tr = pre.transform(X_tr_raw).astype(np.float64)
    X_te = pre.transform(X_te_raw).astype(np.float64)
    assert X_tr.shape[1] == 103 and X_te.shape[1] == 103

    mlp = MLPClassifier(hidden_layer_sizes=(32, 32, 16), activation="relu",
                        max_iter=400, random_state=seed,
                        early_stopping=True, validation_fraction=0.1)
    mlp.fit(X_tr, y_tr)
    acc = float(mlp.score(X_te, y_te))
    bal_acc = float(balanced_accuracy_score(y_te, mlp.predict(X_te)))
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
            agg[f"{cohort}__{method}__j3_mean"] = float(j.mean())
            agg[f"{cohort}__{method}__j3_median"] = float(np.median(j))
    agg["grad__j3_mean"] = float(np.mean(g_j3)) if g_j3 else float("nan")

    return {"seed": seed, "test_acc": acc, "balanced_acc": bal_acc, "auc": auc,
            "n_features": 103, "n_work": int(len(work_idx)),
            "r_median": float(np.median(work_r)), "agg": agg}


def main():
    X, y, NUM, CAT = load_pool()
    pre = frozen_preproc(X, NUM, CAT)
    n_cols = pre.transform(X.iloc[:5]).shape[1]
    assert n_cols == 103, n_cols
    print(f"pool rows={len(X)}  frozen layout cols={n_cols}", flush=True)

    ds_out = []
    for seed in SEEDS:
        print(f"[adult seed={seed}]", flush=True)
        ds_out.append(run_seed(seed, pre, X, y))
        print(f"  acc={ds_out[-1]['test_acc']:.4f}  bal_acc={ds_out[-1]['balanced_acc']:.4f}",
              flush=True)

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
    results = {
        "seeds": SEEDS, "eta": ETA, "n_points": N_POINTS, "k_dirs": K_DIRS,
        "kshap": {"background": KSHAP_BACKGROUND, "nsamples": KSHAP_NSAMPLES},
        "lime_nsamples": LIME_NSAMPLES, "pipeline": "e3c-103col",
        "test_fraction": TEST_SIZE,
        "preprocessing": ("StandardScaler on 6 numeric + OneHotEncoder "
                          "(handle_unknown=ignore, drop='if_binary') fit once on the "
                          "full cleaned pool; identical 103-column layout for every seed"),
        "adult": {
            "per_seed": ds_out, "across_seeds": across, "n_features": 103,
            "acc_median": float(np.median(accs)),
            "acc_iqr": [float(np.percentile(accs, 25)),
                        float(np.percentile(accs, 75))],
        },
        "experiment_complete": len(ds_out) == len(SEEDS),
    }
    out = RESULTS_DIR / "e3f_adult_103col.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"Saved: {out}")
    for metric in ("std__kshap__j3_mean", "std__lime__j3_mean",
                   "inaip__kshap__j3_mean", "inaip__lime__j3_mean"):
        m = across[metric]
        print(f"  {metric}: {m['median']:.4f} [{m['iqr'][0]:.4f},{m['iqr'][1]:.4f}]")
    return 0 if results["experiment_complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
