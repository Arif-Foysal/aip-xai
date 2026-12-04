"""Escape radii for the full Adult test split (6,033 inputs) and Table 5's Adult column.

The archived bundle shipped radii for a 1,000-input subset, so Table 5's Adult
statistics ("6027 of 6033 test inputs") could not be re-derived from the repo.
This script recomputes the exact escape radius r(x0) for every archived test
input and emits data/adult_model/radii.json (full split) plus the Table 5
Adult column scaled by sigma_bar = mean per-feature std of the preprocessed
training split (reproduced from data/raw/adult.data with the paper's split and
one-hot configuration; sigma_bar ~= 0.2064, consistent with the other three
datasets whose e3_replication runs compute sigma_bar the same way).

Run:  python experiments/adult_radii_full.py
Output: data/adult_model/radii.json (overwrites the 1,000-input subset; the
original subset is preserved as radii_1000_backup.json), and prints the
Table 5 Adult column for comparison.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aip_core import ReLUMLP, escape_radius

ADULT_DIR = Path(__file__).resolve().parent.parent / "data" / "adult_model"
RADIUS_FLOOR = 1e-5


def load_bundle():
    with np.load(ADULT_DIR / "weights.npz") as z:
        n_w = len(z.files) // 2
        coefs = [z[f"arr_{i}"] for i in range(n_w)]
        biases = [z[f"arr_{i}"] for i in range(n_w, 2 * n_w)]
    net = ReLUMLP.from_weights(coefs, biases)
    X_test = np.load(ADULT_DIR / "X_test.npy")
    return net, X_test


def sigma_bar_from_train_split():
    """Mean per-feature std of the preprocessed training split (~0.2064).

    Rebuilt from data/raw/adult.data with the paper's configuration
    (80/20 stratified split, seed 42, StandardScaler + one-hot), matching the
    sigma_bar convention used for COMPAS/German/Diabetes in e3_replication.py.
    """
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cols = ["age", "workclass", "fnlwgt", "education", "education-num",
            "marital-status", "occupation", "relationship", "race", "sex",
            "capital-gain", "capital-loss", "hours-per-week", "native-country",
            "income"]
    df = pd.read_csv(ADULT_DIR.parent / "raw" / "adult.data", names=cols,
                     na_values=["?", " ?"], skipinitialspace=True).dropna()
    df.columns = [c.replace(".", "-").strip() for c in df.columns]
    y = (df["income"].astype(str).str.strip().str.startswith(">50K")).astype(int).to_numpy()
    X = df.drop(columns=["income"])
    NUM = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    CAT = [c for c in X.columns if c not in NUM]
    X_train_raw, _, _, _ = train_test_split(X, y, test_size=0.20, stratify=y,
                                            random_state=42)
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False), CAT)])
    X_train = pre.fit_transform(X_train_raw)
    return float(np.mean(np.std(X_train, axis=0)))


def main():
    net, X_test = load_bundle()
    n = len(X_test)
    print(f"computing escape radii for all {n} Adult test inputs ...", flush=True)
    t0 = time.time()
    radii = np.empty(n)
    binding = []
    for i in range(n):
        r, info = escape_radius(net, X_test[i])
        radii[i] = r
        binding.append([int(info["binding_layer"]), int(info["binding_unit"])])
    print(f"done in {time.time() - t0:.1f}s")

    radii_path = ADULT_DIR / "radii.json"
    old = json.loads(radii_path.read_text())
    if len(old.get("radii", [])) < n:
        (ADULT_DIR / "radii_1000_backup.json").write_text(json.dumps(old))
        print("archived previous subset -> radii_1000_backup.json")

    sigma_bar = sigma_bar_from_train_split()
    out = {"test_indices": list(range(n)), "radii": radii.tolist(),
           "binding": binding, "norm": "l2", "n_test": int(n),
           "sigma_bar": sigma_bar}
    radii_path.write_text(json.dumps(out))
    print(f"saved radii.json (n={n}, sigma_bar={sigma_bar:.6f})")

    r = radii[radii >= RADIUS_FLOOR]
    print("\nTable 5 Adult column (r / sigma_bar, above 1e-5 floor):")
    print(f"  n        = {len(r)} of {n}")
    print(f"  median   = {np.median(r) / sigma_bar:.3f}")
    print(f"  p25      = {np.percentile(r, 25) / sigma_bar:.3f}")
    print(f"  p75      = {np.percentile(r, 75) / sigma_bar:.3f}")
    print(f"  p95      = {np.percentile(r, 95) / sigma_bar:.3f}")
    print(f"  frac <1  = {np.mean(r < sigma_bar):.3f}")
    print("\n  manuscript: 6027 / 0.028 / 0.012 / 0.058 / 0.124 / 1.000")


if __name__ == "__main__":
    main()
