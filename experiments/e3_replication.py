#!/usr/bin/env python
"""
Experiment E3 — cross-dataset replication of the E2 headline on Adult, COMPAS,
German Credit and Diabetes 130-US (§V, Fig. 6, Table 8 "replication";
Sec. V-C sampling-region claims; Table 7 escape-radius scale data).

Model provenance (matches the executed Kaggle kernels whose numbers Table 8
reports): Adult is loaded from the bundled phase-2a weights (data/adult_model/,
103 model-input features); COMPAS, German Credit and Diabetes are retrained
fresh with the deterministic package spec. German Credit uses the Kaggle CSV
variant of the UCI set (26 model-input features) and Diabetes uses the 20k-row
phase-4 preparation (96 model-input features) — the shipped results/
e3_replication_*.json were produced by exactly these preparations, and
verify.py checks reproduce them. The 5-seed, logit-target, matched
probability-target, and budget controls (E3f/E3e/E3e-baseline/E3b') rerun on
the same E3c loaders, splits, and model family; see
e3f_multiseed_e3c.py / e3e_logit_target_e3c.py / e3e_prob_target_e3c.py /
e3b_budget_e3c.py for that provenance.

For each dataset: same model-family MLP, N=80 working test points, 5
directions, eta in {0.1, 0.5, 0.9}. Two explainer cohorts:
  * standard ("std") — global background (exactly the E2 phase2b recipe);
  * in-polytope ("inaip") — KernelSHAP background / LIME surrogate restricted
    to the ball B(x0, 0.95 r), which lies inside the attribution-invariance
    polytope by Theorem 2 (the escape-radius bound, thm:radius).
Metrics per (cohort, method, point, dir, eps): top-k Jaccard for k in {1,3,5,10},
Spearman, cosine, attribution L2. Aggregated both as archive-style overall
median (matches phase2_revision_*) and as the manuscript-style median over
points of per-point mean over directions (matches Table 8).

Also emits radius-vs-sigma_bar ratios for Table 7 (in scaled space
sigma_bar ~= 1.0 per dataset).

Outputs: results/e3_replication_<dataset>.json  (one per dataset)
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
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

from aip_core import ReLUMLP, escape_radius, format_result, save_results
from experiments.common import ReLULogitProba

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ADULT_DIR = DATA_DIR / "adult_model"

N_POINTS = 80
K_DIRS = 5
EPSILON_FRACS = [0.1, 0.5, 0.9]
TOPK_LIST = [1, 3, 5, 10]
IG_STEPS = 50
SG_STEPS = 50
SG_SIGMA = 0.1
KSHAP_BACKGROUND = 50
KSHAP_NSAMPLES = 100
LIME_NSAMPLES = 500
INAIP_RADIUS_FRAC = 0.95
RADIUS_FLOOR = 1e-5
RANDOM_STATE = 42

SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    N_POINTS = 6


def load_adult_bundle():
    with np.load(ADULT_DIR / "weights.npz") as z:
        n_w = len(z.files) // 2
        coefs = [z[f"arr_{i}"] for i in range(n_w)]
        biases = [z[f"arr_{i}"] for i in range(n_w, 2 * n_w)]
    net = ReLUMLP.from_weights(coefs, biases)
    X_test = np.load(ADULT_DIR / "X_test.npy")
    y_test = np.load(ADULT_DIR / "y_test.npy")
    radii_json = json.loads((ADULT_DIR / "radii.json").read_text())
    return net, X_test, y_test, np.array(radii_json["radii"]), np.array(radii_json["test_indices"])


def train_compas():
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    df = pd.read_csv(RAW_DIR / "compas.csv")
    target_col = "Two_yr_Recidivism"
    drop = ["score_factor"] if "score_factor" in df.columns else []
    y = df[target_col].astype(int).to_numpy()
    X = df.drop(columns=[target_col] + drop)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X.to_numpy(dtype=np.float64), y, test_size=0.25, stratify=y,
        random_state=RANDOM_STATE)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw).astype(np.float64)
    mlp = _make_mlp().fit(X_train, y_train)
    net = ReLUMLP.from_sklearn(mlp)
    return net, mlp, X_test, y_test, X_train, float(mlp.score(X_test, y_test))


def train_german():
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df = pd.read_csv(RAW_DIR / "german.csv")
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
    numeric = [c for c in X.columns if X[c].dtype.kind != "O"]
    categorical = [c for c in X.columns if X[c].dtype.kind == "O"]
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preproc = ColumnTransformer([("num", StandardScaler(), numeric),
                                 ("cat", ohe, categorical)])
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)
    X_train = preproc.fit_transform(X_train_raw).astype(np.float64)
    X_test = preproc.transform(X_test_raw).astype(np.float64)
    mlp = _make_mlp().fit(X_train, y_train)
    net = ReLUMLP.from_sklearn(mlp)
    return net, mlp, X_test, y_test, X_train, float(mlp.score(X_test, y_test))


DIABETES_DROP_COLS = [
    "encounter_id", "patient_nbr",                     # identifiers
    "weight", "payer_code", "medical_specialty",        # >40% missing
    "examide", "citoglipton",                          # constant
    "diag_1", "diag_2", "diag_3",                      # ICD-9 (high cardinality)
]
DIABETES_SAMPLE_LIMIT = 20000


def train_diabetes():
    """Diabetes 130-US Hospitals (UCI). Replicates templates/phase4_diabetes
    data prep (96 one-hot/scaled features, early-readmission binary); the MLP
    uses the package-standard _make_mlp spec, which reproduces the archived
    test accuracy 0.8892."""
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    rng = np.random.default_rng(RANDOM_STATE)
    df = pd.read_csv(RAW_DIR / "diabetic_data.csv", low_memory=False)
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
    numeric = [c for c in X.columns if X[c].dtype.kind != "O"]
    categorical = [c for c in X.columns if X[c].dtype.kind == "O"]
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preproc = ColumnTransformer([("num", StandardScaler(), numeric),
                                 ("cat", ohe, categorical)])
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)
    X_train = preproc.fit_transform(X_train_raw).astype(np.float64)
    X_test = preproc.transform(X_test_raw).astype(np.float64)
    mlp = _make_mlp().fit(X_train, y_train)
    net = ReLUMLP.from_sklearn(mlp)
    return net, mlp, X_test, y_test, X_train, float(mlp.score(X_test, y_test))


def _make_mlp():
    from sklearn.neural_network import MLPClassifier
    return MLPClassifier(hidden_layer_sizes=(16, 16), activation="relu",
                         max_iter=800, random_state=RANDOM_STATE,
                         early_stopping=True, validation_fraction=0.1)


class ReplRunner:
    """Runs the two-cohort stability sweep for one dataset, mirroring
    templates/phase2_revision_<ds>.py exactly."""

    def __init__(self, dataset, net, proba_fn, X_test, y_test, radii_full,
                 test_indices, sigma_bar, test_accuracy=None):
        self.dataset = dataset
        self.net = net
        self.proba = proba_fn
        self.X_test = X_test.astype(np.float64)
        self.y_test = y_test
        self.radii_full = radii_full
        self.test_indices = test_indices
        self.sigma_bar = sigma_bar
        self.test_accuracy = test_accuracy
        self.n_features = X_test.shape[1]

    def run(self):
        rng = np.random.default_rng(RANDOM_STATE)
        keep = self.radii_full >= RADIUS_FLOOR
        indices_kept, radii_kept = self.test_indices[keep], self.radii_full[keep]
        pick = rng.choice(len(indices_kept), size=min(N_POINTS, len(indices_kept)), replace=False)
        pick.sort()
        work_indices, work_radii = indices_kept[pick], radii_kept[pick]
        print(f"  [{self.dataset}] n_features={self.n_features}  n_relus={self.net.n_relus}  "
              f"med r={np.median(self.radii_full):.4f}  working={len(work_indices)}", flush=True)

        def logit_grad(x):
            return (logit_grad_impl(self.net, x))

        # ---- standard cohort ---------------------------------------------
        bg_idx = rng.choice(self.X_test.shape[0], size=KSHAP_BACKGROUND, replace=False)
        bg_global = self.X_test[bg_idx]
        shap_global = shap.KernelExplainer(self.proba, bg_global)
        lime_global = LimeTabularExplainer(
            self.X_test, feature_names=[f"f{i}" for i in range(self.n_features)],
            class_names=["0", "1"], discretize_continuous=False,
            mode="classification", random_state=RANDOM_STATE)
        ig_baseline = self.X_test.mean(axis=0).astype(np.float64)
        sg_rng = np.random.default_rng(RANDOM_STATE)

        def attrs(x, cohort, x0, r, inaip_rng):
            out = {
                ("std", "streaming"): logit_grad(x),
                ("std", "ig"): integrated_gradients(logit_grad, x, ig_baseline, self.n_features),
                ("std", "sg"): smoothgrad(logit_grad, x, sg_rng, self.n_features),
                ("std", "kshap"): kshap_global_attr(shap_global, x),
                ("std", "lime"): lime_global_attr(lime_global, x, self.proba, self.n_features),
            }
            if cohort in ("inaip", "both"):
                bg = sample_in_aip(x0, r, KSHAP_BACKGROUND, inaip_rng)
                kshap_inaip_fn = shap.KernelExplainer(self.proba, bg)
                out[("inaip", "kshap")] = kshap_global_attr(kshap_inaip_fn, x)
                train = sample_in_aip(x0, r, max(LIME_NSAMPLES, 200), inaip_rng)
                lime_in = LimeTabularExplainer(
                    train, feature_names=[f"f{i}" for i in range(self.n_features)],
                    class_names=["0", "1"], discretize_continuous=False,
                    mode="classification", random_state=RANDOM_STATE)
                out[("inaip", "lime")] = lime_global_attr(lime_in, x, self.proba, self.n_features)
            return out

        dir_rng = np.random.default_rng(RANDOM_STATE + 1)
        inaip_rng = np.random.default_rng(RANDOM_STATE + 7)
        records = []
        t0 = time.time()
        for pi, (idx, r) in enumerate(zip(work_indices, work_radii)):
            x0 = self.X_test[idx]
            D = dir_rng.standard_normal((K_DIRS, self.n_features))
            D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30
            phi_ref = attrs(x0, "both", x0, r, inaip_rng)
            for ef in EPSILON_FRACS:
                eps = ef * r
                for di in range(K_DIRS):
                    x_p = x0 + eps * D[di]
                    for (cohort, method), phi_p in attrs(x_p, "both", x0, r, inaip_rng).items():
                        m = attr_metrics(phi_ref[(cohort, method)], phi_p)
                        records.append({"point_idx": int(idx), "r": float(r),
                                        "eps_frac": float(ef), "dir_idx": int(di),
                                        "cohort": cohort, "method": method, **m})
            if (pi + 1) % 10 == 0:
                print(f"  [{self.dataset}] point {pi+1}/{len(work_indices)}  "
                      f"elapsed={(time.time()-t0)/60:.1f}m", flush=True)

        elapsed = time.time() - t0
        agg = build_aggregates(records)
        ratio = [float(rr / self.sigma_bar) for rr in self.radii_full if rr >= RADIUS_FLOOR]
        out = {"dataset": self.dataset, "n_points": int(len(work_indices)),
               "n_features": self.n_features, "n_relus": self.net.n_relus,
               "test_accuracy": float(self.test_accuracy) if self.test_accuracy else None,
               "epsilon_fracs": EPSILON_FRACS, "topk_list": TOPK_LIST,
               "inaip_radius_frac": INAIP_RADIUS_FRAC,
               "kshap_background": KSHAP_BACKGROUND, "kshap_nsamples": KSHAP_NSAMPLES,
               "lime_nsamples": LIME_NSAMPLES, "sweep_minutes": elapsed / 60,
               "sigma_bar": float(self.sigma_bar),
               "r_scaled_median": float(np.median(radii_kept)),
               "ratio_median": float(np.median(ratio)),
               "frac_ratio_lt_1": float(np.mean([q < 1.0 for q in ratio])),
               "frac_ratio_lt_0p05": float(np.mean([q < 0.05 for q in ratio])),
               "radii_full": self.radii_full.tolist(),
               "ratio_full": ratio,
               "work_indices": work_indices.tolist(), "work_radii": work_radii.tolist(),
               "agg_summary": agg, "records": records}
        save_results(out, RESULTS_DIR / f"e3_replication_{self.dataset}.json")
        return out


# ---- helpers --------------------------------------------------------------

def logit_grad_impl(net, x):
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


def integrated_gradients(logit_grad, x, baseline, n_features):
    alphas = np.linspace(0.0, 1.0, IG_STEPS + 1)[1:]
    g = np.zeros(n_features, dtype=np.float64)
    for a in alphas:
        g += logit_grad(baseline + a * (x - baseline))
    return (g / IG_STEPS) * (x - baseline)


def smoothgrad(logit_grad, x, sg_rng, n_features):
    g = np.zeros(n_features, dtype=np.float64)
    for _ in range(SG_STEPS):
        g += logit_grad(x + sg_rng.standard_normal(n_features) * SG_SIGMA)
    return g / SG_STEPS


def kshap_global_attr(explainer, x):
    sv = explainer.shap_values(np.asarray(x).reshape(1, -1), nsamples=KSHAP_NSAMPLES, silent=True)
    if isinstance(sv, list):
        return np.asarray(sv[1][0], dtype=np.float64)
    arr = np.asarray(sv)
    return arr[0, :, 1].astype(np.float64) if arr.ndim == 3 else arr.flatten()


def lime_global_attr(explainer, x, proba, n_features):
    exp = explainer.explain_instance(x, proba, num_features=n_features,
                                     num_samples=LIME_NSAMPLES)
    out = np.zeros(n_features, dtype=np.float64)
    for fi, w in exp.as_map()[1]:
        out[fi] = w
    return out


def sample_in_aip(x0, r, m, rng_local):
    n = x0.size
    dirs = rng_local.standard_normal((m, n))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-30
    R = INAIP_RADIUS_FRAC * r
    rs = R * (rng_local.random(m) ** (1.0 / n))
    return x0 + dirs * rs[:, None]


def topk_set(phi, k):
    return frozenset(np.argsort(-np.abs(phi))[:k].tolist())


def topk_jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def attr_metrics(phi_ref, phi_p):
    out = {}
    for k in TOPK_LIST:
        out[f"jaccard_top{k}"] = topk_jaccard(topk_set(phi_ref, k), topk_set(phi_p, k))
    rho, _ = spearmanr(phi_ref, phi_p)
    out["spearman"] = float(rho if np.isfinite(rho) else 0.0)
    nr, npn = np.linalg.norm(phi_ref), np.linalg.norm(phi_p)
    out["cosine"] = float((phi_ref @ phi_p) / (nr * npn + 1e-30))
    out["attr_l2"] = float(np.linalg.norm(phi_ref - phi_p))
    return out


def build_aggregates(records):
    """Both archive-style (median over all records) and manuscript-style
    (median over points of per-point mean over directions) Jaccard@k."""
    agg_summary = {}
    for cohort in ("std", "inaip"):
        methods = ("streaming", "ig", "sg", "kshap", "lime")
        if cohort == "inaip":
            methods = ("kshap", "lime")
        for method in methods:
            sel_all = [r for r in records if r["cohort"] == cohort and r["method"] == method]
            if not sel_all:
                continue
            for ef in EPSILON_FRACS:
                sel = [r for r in sel_all if r["eps_frac"] == ef]
                for k in TOPK_LIST:
                    agg_summary[f"{cohort}__{method}__eps{ef}__jaccard_top{k}"] = \
                        float(np.median([r[f"jaccard_top{k}"] for r in sel]))
                agg_summary[f"{cohort}__{method}__eps{ef}__perpt_jaccard_top3"] = \
                    per_point_median(sel, "jaccard_top3")
                agg_summary[f"{cohort}__{method}__eps{ef}__perpt_jaccard_top5"] = \
                    per_point_median(sel, "jaccard_top5")
    return agg_summary


def per_point_median(records_sel, key):
    per_point = {}
    for r in records_sel:
        per_point.setdefault((r["point_idx"], r["dir_idx"] % 1), []).append(r[key])
    means = [float(np.mean(v)) for v in per_point.values()]
    return float(np.median(means))


def main():
    random.seed(RANDOM_STATE)
    outputs = {}

    net, X_test, y_test, radii_full, test_indices = load_adult_bundle()
    adult_meta = json.loads((ADULT_DIR / "model_meta.json").read_text())
    # sigma_bar = mean per-feature std of the preprocessed matrix (~0.207), the same
    # convention as the other datasets; reproduces Table 5's Adult column
    # (median 0.028, p95 0.124). radii_full spans the full 6,033-input test split.
    # X_test is already StandardScaler-scaled (per-feature std 1), so the mean
    # per-feature std there is 1.0; the Table 7 convention divides by the
    # sigma_bar of the preprocessed TRAINING split (~0.2064), matching
    # adult_radii_full.py and the other three datasets.
    _radii_meta = json.loads((ADULT_DIR / "radii.json").read_text())
    sigma_bar_adult = float(_radii_meta["sigma_bar"])
    assert abs(sigma_bar_adult - 0.2064) < 0.01, sigma_bar_adult
    outputs["adult"] = ReplRunner("adult", net, ReLULogitProba(net).predict_proba,
                                  X_test, y_test, radii_full, test_indices,
                                  sigma_bar=sigma_bar_adult,
                                  test_accuracy=float(adult_meta["test_accuracy"])).run()

    net_c, mlp_c, X_c, y_c, Xtrain_c, acc_c = train_compas()
    print(f"  [compas] retrained test_acc={acc_c:.3f}", flush=True)
    radii_c = np.array([escape_radius(net_c, X_c[i], norm="l2")[0] for i in range(X_c.shape[0])])
    outputs["compas"] = ReplRunner("compas", net_c, mlp_c.predict_proba, X_c, y_c,
                                   radii_c, np.arange(X_c.shape[0]),
                                   sigma_bar=float(np.mean(np.std(Xtrain_c, axis=0))),
                                   test_accuracy=acc_c).run()

    net_g, mlp_g, X_g, y_g, Xtrain_g, acc_g = train_german()
    print(f"  [german] retrained test_acc={acc_g:.3f}", flush=True)
    radii_g = np.array([escape_radius(net_g, X_g[i], norm="l2")[0] for i in range(X_g.shape[0])])
    outputs["german"] = ReplRunner("german", net_g, mlp_g.predict_proba, X_g, y_g,
                                   radii_g, np.arange(X_g.shape[0]),
                                   sigma_bar=float(np.mean(np.std(Xtrain_g, axis=0))),
                                   test_accuracy=acc_g).run()

    net_d, mlp_d, X_d, y_d, Xtrain_d, acc_d = train_diabetes()
    print(f"  [diabetes] retrained test_acc={acc_d:.3f}", flush=True)
    radii_d = np.array([escape_radius(net_d, X_d[i], norm="l2")[0] for i in range(X_d.shape[0])])
    outputs["diabetes"] = ReplRunner("diabetes", net_d, mlp_d.predict_proba, X_d, y_d,
                                     radii_d, np.arange(X_d.shape[0]),
                                     sigma_bar=float(np.mean(np.std(Xtrain_d, axis=0))),
                                     test_accuracy=acc_d).run()

    for ds, o in outputs.items():
        a = o["agg_summary"]
        for ef in EPSILON_FRACS:
            for cohort in ("std", "inaip"):
                if cohort == "inaip":
                    methods = ("kshap", "lime")
                else:
                    methods = ("streaming", "ig", "sg", "kshap", "lime")
                for method in methods:
                    key = f"{cohort}__{method}__eps{ef}__jaccard_top3"
                    if key in a:
                        format_result(f"{ds}__{key}", f"{a[key]:.4f}")
        format_result(f"{ds}__r_scaled_median", f"{o['r_scaled_median']:.4f}")
        format_result(f"{ds}__frac_r_lt_1sigma", f"{o['frac_ratio_lt_1']:.4f}")
    print("done")


if __name__ == "__main__":
    main()