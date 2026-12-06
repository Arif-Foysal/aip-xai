#!/usr/bin/env python
"""Re-run the LIME self-noise floor at the audit's main budget (500 samples),
matching Table 3, so the floor is directly comparable to the headline E2/E3
results.  Protocol identical to e3d_facet_magnitude.py section 4 (same 40
audited EB points, two explainer objects under seeds 42/43, master RNG stream
replayed), except LIME neighborhoods use 500 samples instead of 300.

Outputs: results/lime_selfnoise_500.json
"""
from __future__ import annotations

import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from aip_core import ReLUMLP  # noqa: E402
from experiments.common import ReLULogitProba, jaccard3, make_lime  # noqa: E402

DATA_DIR = ROOT / "data" / "adult_model"
RESULTS_DIR = ROOT / "results"

N_POINTS_EB = 40
LIME_NSAMPLES = 500          # Table 3 main audit budget (was 300 in e3d)
KSHAP_BACKGROUND = 50        # not used here; kept for stream parity notes
RADIUS_FLOOR = 1e-5
RANDOM_STATE = 42


def load_adult():
    with np.load(DATA_DIR / "weights.npz") as z:
        n_w = len(z.files) // 2
        coefs = [z[f"arr_{i}"] for i in range(n_w)]
        biases = [z[f"arr_{i}"] for i in range(n_w, 2 * n_w)]
    net = ReLUMLP.from_weights(coefs, biases)
    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")
    radii_json = json.loads((DATA_DIR / "radii.json").read_text())
    return (net, X_test, y_test, np.array(radii_json["radii"]),
            np.array(radii_json["test_indices"]))


def main():
    random.seed(RANDOM_STATE)
    net, X_test, y_test, radii_full, test_indices = load_adult()
    probs = ReLULogitProba(net)

    rng = np.random.default_rng(RANDOM_STATE)
    keep = radii_full >= RADIUS_FLOOR
    indices_kept = test_indices[keep]

    # Replay the master RNG stream exactly as e3d does: main 100-point draw,
    # then the EB 40-point draw, then the 50-row background draw.  This puts
    # the audited EB points on exactly the same indices as the shipped run.
    pick = rng.choice(len(indices_kept), size=min(100, len(indices_kept)),
                      replace=False)
    pick.sort()
    eb_pick = rng.choice(len(indices_kept), size=min(N_POINTS_EB, len(indices_kept)),
                         replace=False)
    eb_pick.sort()
    eb_idx = indices_kept[eb_pick]
    bg_idx = rng.choice(X_test.shape[0], size=KSHAP_BACKGROUND, replace=False)  # stream parity

    print(f"audited EB points: {len(eb_idx)}", flush=True)

    l1, _ = make_lime(probs, X_test, n_samples=LIME_NSAMPLES,
                      random_state=RANDOM_STATE)
    l2, _ = make_lime(probs, X_test, n_samples=LIME_NSAMPLES,
                      random_state=RANDOM_STATE + 1)

    t0 = time.time()
    floors = []
    for k, idx in enumerate(eb_idx):
        x0 = X_test[idx]
        floors.append(jaccard3(l1(x0), l2(x0)))
        if (k + 1) % 10 == 0:
            print(f"   {k+1}/{len(eb_idx)}  ({time.time()-t0:.0f}s)", flush=True)

    out = {
        "experiment": "lime_selfnoise_500",
        "n_points": len(eb_idx),
        "lime_nsamples": LIME_NSAMPLES,
        "seeds": [RANDOM_STATE, RANDOM_STATE + 1],
        "lime_seed_mean": float(np.mean(floors)),
        "lime_seed_median": float(np.median(floors)),
        "per_point": [float(v) for v in floors],
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "lime_selfnoise_500.json").write_text(json.dumps(out, indent=1))
    print(f"\nLIME self-noise floor @500 samples: mean {out['lime_seed_mean']:.4f} "
          f"median {out['lime_seed_median']:.4f}")


if __name__ == "__main__":
    main()
