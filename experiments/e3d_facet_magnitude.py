#!/usr/bin/env python
"""Experiments E3d/E3e-supplement on the Adult audit model.

Produces the numbers quoted in the manuscript that earlier shipped result
files did not contain:

  1. Polytope extent (E3d geometry): the facet distance t(u) of Eq. (10)
     versus the inscribed-ball radius r(x0) over 100 points x 5 directions
     (500 point-direction pairs), computed from the half-space description
     of the AIP (aip_constraints).

  2. Facet-directed sampling (E3d stability): standard-cohort KernelSHAP and
     LIME evaluated at ball samples (0.9 r(x0)) versus facet-directed samples
     (0.99 t(u)), same points and directions.

  3. Magnitude-aware agreement metrics (IV-C2): soft magnitude-weighted
     Jaccard, thresholded Jaccard@3, and cosine similarity for the standard
     and in-polytope KernelSHAP cohorts at eta = 0.9 (100 points, 5
     directions, same protocol as E2).

  4. Self-noise floors on Adult (V-C): coalition-sampling floor, background-
     resample floor, and LIME self-noise at the paper's default budget.

  5. Finite-difference facet cross-check (V-A): the binding unit's
     pre-activation and input gradient recomputed by central differences;
     the resulting facet distance compared to the streaming radius.

  6. Sigmoid-curvature bound (III/Remark 2): max |grad p1| change and max
     p1 shift across the escape-radius ball at eta = 0.9.

Outputs: results/e3d_facet_magnitude.json

Protocol mirrors e2_adult_stability.py (N=100 points, 5 directions,
probability target, 100 KernelSHAP coalitions, 50-row background, 500 LIME
samples) and e3e_logit_utils.py (same metrics).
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")

from aip_core import ReLUMLP, aip_constraints, escape_radius  # noqa: E402
from experiments.common import (  # noqa: E402
    ReLULogitProba, jaccard3, kshap_inaip, logit_grad,
    make_kshap, make_lime, sample_ball, topk_set,
)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
DATA_DIR = ROOT / "data" / "adult_model"

N_POINTS = 100
K_DIRS = 5
ETA = 0.9
KSHAP_BACKGROUND = 50
KSHAP_NSAMPLES = 100
LIME_NSAMPLES = 500
LIME_NSAMPLES_EB = 300
N_POINTS_EB = 40
RADIUS_FLOOR = 1e-5
RANDOM_STATE = 42
IN_POLY_FRAC = 0.95
BALL_FRAC = 0.9
FACET_FRAC = 0.99


# ---------------------------------------------------------------------------
# Metrics (same definitions as e3e_logit_utils, plus the paper's magnitude-
# aware variants of Sec. IV-C2).
# ---------------------------------------------------------------------------
def soft_jaccard(a, b):
    """Soft magnitude-weighted Jaccard over ALL features (paper Eq. in
    Sec. IV-C2): J_w = sum min(w_i, v_i) / sum max(w_i, v_i) with w, v the
    l1-normalized attribution magnitudes.  Degenerate conventions match the
    set-based Jaccard@3's implicit behavior: both vectors exactly zero ->
    1.0 (identical all-zero attributions, as argsort ties give identical
    top-3 sets); exactly one zero -> 0.0."""
    wa = np.abs(np.asarray(a, dtype=np.float64))
    wb = np.abs(np.asarray(b, dtype=np.float64))
    za, zb = wa.sum() <= 0.0, wb.sum() <= 0.0
    if za and zb:
        return 1.0
    if za or zb:
        return 0.0
    wa, wb = wa / wa.sum(), wb / wb.sum()
    return float(np.minimum(wa, wb).sum() / np.maximum(wa, wb).sum())


def cosine_sim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def thresholded_jaccard3(a, b, frac=1e-3):
    m = frac * max(np.max(np.abs(a)), np.max(np.abs(b)))
    ia = [i for i in np.argsort(-np.abs(a))[:3] if abs(a[i]) >= m]
    ib = [i for i in np.argsort(-np.abs(b))[:3] if abs(b[i]) >= m]
    if not ia or not ib:
        return 1.0 if not ia and not ib else 0.0
    sa, sb = set(ia), set(ib)
    return len(sa & sb) / len(sa | sb)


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


def facet_distance(net, x0, u):
    """t(u) from Eq. (10): smallest positive t at which any AIP half-space
    constraint turns active along the ray x0 + t*u."""
    W, b, signs = aip_constraints(net, x0)
    A = W * signs[:, None]
    bb = b * signs
    den = A @ u
    num = -(A @ x0 + bb)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(den < 0, num / den, np.inf)
    pos = t[t > 1e-12]
    return float(pos.min()) if pos.size else float("inf")


def main():
    random.seed(RANDOM_STATE)  # shap's KernelExplainer uses the python random module
    net, X_test, y_test, radii_full, test_indices = load_adult()
    probs = ReLULogitProba(net)
    n_features = X_test.shape[1]

    rng = np.random.default_rng(RANDOM_STATE)
    keep = radii_full >= RADIUS_FLOOR
    indices_kept, radii_kept = test_indices[keep], radii_full[keep]
    pick = rng.choice(len(indices_kept), size=min(N_POINTS, len(indices_kept)),
                      replace=False)
    pick.sort()
    work_idx, work_r = indices_kept[pick], radii_kept[pick]

    # EB-style subset (40 points) for the self-noise floors, mirroring the
    # E2 EB draw that follows the main draw in the master RNG stream.
    eb_pick = rng.choice(len(indices_kept), size=min(N_POINTS_EB, len(indices_kept)),
                         replace=False)
    eb_pick.sort()
    eb_idx = indices_kept[eb_pick]

    bg_idx = rng.choice(X_test.shape[0], size=KSHAP_BACKGROUND, replace=False)
    bg_global = X_test[bg_idx]
    kshap_std, _ = make_kshap(probs, bg_global, n_samples=KSHAP_NSAMPLES)
    lime_std, _ = make_lime(probs, X_test, n_samples=LIME_NSAMPLES,
                            random_state=RANDOM_STATE)

    dir_rng = np.random.default_rng(RANDOM_STATE + 1)
    inaip_rng = np.random.default_rng(RANDOM_STATE + 7)

    out = {"experiment": "e3d_facet_magnitude", "pipeline": "e3c-adult-bundle",
           "n_points": int(len(work_idx)), "k_dirs": K_DIRS, "eta": ETA,
           "n_features": int(n_features)}

    # ------------------------------------------------------------------
    # 1) Polytope extent: t(u) vs r(x0) over 500 point-direction pairs.
    # ------------------------------------------------------------------
    print("== 1) polytope extent (t(u) vs r)", flush=True)
    ratios = []
    t_start = time.time()
    for idx, r in zip(work_idx, work_r):
        x0 = X_test[idx]
        D = dir_rng.standard_normal((K_DIRS, x0.size))
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30
        for di in range(K_DIRS):
            tu = facet_distance(net, x0, D[di])
            if np.isfinite(tu) and r > 0:
                ratios.append(tu / r)
    ratios = np.array(ratios)
    out["extent"] = {
        "n_pairs": int(len(ratios)),
        "ratio_median": float(np.median(ratios)),
        "ratio_iqr": [float(np.percentile(ratios, 25)),
                      float(np.percentile(ratios, 75))],
        "ratio_max": float(ratios.max()),
    }
    print(f"   median x{out['extent']['ratio_median']:.1f}  "
          f"IQR {out['extent']['ratio_iqr'][0]:.0f}-{out['extent']['ratio_iqr'][1]:.0f}  "
          f"max {out['extent']['ratio_max']:.0f}  ({time.time()-t_start:.0f}s)", flush=True)

    # ------------------------------------------------------------------
    # 2) Facet-directed sampling vs ball sampling (standard cohort).
    #    Each KernelSHAP call is bracketed by an explicit global-stream
    #    seed (call_seed, below) so the shipped artifact is bit-
    #    reproducible; the paper's Sec. exp-protocol notes the library's
    #    unseeded default.  LIME objects are seeded at construction.
    # ------------------------------------------------------------------
    print("== 2) facet vs ball stability (std cohort)", flush=True)
    recs2 = []
    call_seed = [0]

    def kshap_seed_call(fn, x):
        np.random.seed(RANDOM_STATE * 1000 + call_seed[0])
        call_seed[0] += 1
        return fn(x)

    t_start = time.time()
    for pi, (idx, r) in enumerate(zip(work_idx, work_r)):
        x0 = X_test[idx]
        D = dir_rng.standard_normal((K_DIRS, x0.size))
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30
        ref_ks = kshap_seed_call(kshap_std, x0)
        ref_lime = lime_std(x0)
        for di in range(K_DIRS):
            u = D[di]
            tu = facet_distance(net, x0, u)
            if not np.isfinite(tu):
                continue
            # queries: in-ball point and facet point at the same direction
            x_ball = x0 + BALL_FRAC * r * u
            x_facet = x0 + FACET_FRAC * tu * u
            for name, xq in (("ball", x_ball), ("facet", x_facet)):
                recs2.append({
                    "point": int(idx), "dir": int(di), "region": name,
                    "ks": float(jaccard3(ref_ks, kshap_seed_call(kshap_std, xq))),
                    "lime": float(jaccard3(ref_lime, lime_std(xq))),
                })
        if (pi + 1) % 20 == 0:
            print(f"   {pi+1}/{len(work_idx)}  ({time.time()-t_start:.0f}s)", flush=True)

    def mean_of(region, m):
        v = [x[m] for x in recs2 if x["region"] == region]
        return float(np.mean(v))

    out["facet_stability"] = {
        "kshap_ball_mean": mean_of("ball", "ks"),
        "kshap_facet_mean": mean_of("facet", "ks"),
        "lime_ball_mean": mean_of("ball", "lime"),
        "lime_facet_mean": mean_of("facet", "lime"),
        "n_records": len(recs2),
    }
    fs = out["facet_stability"]
    print(f"   KS ball {fs['kshap_ball_mean']:.2f} vs facet {fs['kshap_facet_mean']:.2f} | "
          f"LIME ball {fs['lime_ball_mean']:.2f} vs facet {fs['lime_facet_mean']:.2f}", flush=True)

    # ------------------------------------------------------------------
    # 3) Magnitude-aware metrics (std vs in-polytope KernelSHAP, eta=0.9).
    # ------------------------------------------------------------------
    print("== 3) magnitude-aware metrics", flush=True)
    recs3 = []
    t_start = time.time()
    for pi, (idx, r) in enumerate(zip(work_idx, work_r)):
        x0 = X_test[idx]
        D = dir_rng.standard_normal((K_DIRS, x0.size))
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30
        ref_std = kshap_seed_call(kshap_std, x0)
        ref_ip_fn = kshap_inaip(probs, x0, r, inaip_rng)[0]
        ref_ip = ref_ip_fn(x0)
        eps = ETA * r
        for di in range(K_DIRS):
            xp = x0 + eps * D[di]
            a_std = kshap_seed_call(kshap_std, xp)
            a_ip = ref_ip_fn(xp)
            for cohort, ref, a in (("std", ref_std, a_std), ("ip", ref_ip, a_ip)):
                recs3.append({
                    "cohort": cohort,
                    "j3": float(jaccard3(ref, a)),
                    "sj3": float(soft_jaccard(ref, a)),
                    "tj3": float(thresholded_jaccard3(ref, a)),
                    "cos": cosine_sim(ref, a),
                    "ref_norm": float(np.linalg.norm(ref)),
                    "pert_norm": float(np.linalg.norm(a - ref)),
                })
        if (pi + 1) % 20 == 0:
            print(f"   {pi+1}/{len(work_idx)}  ({time.time()-t_start:.0f}s)", flush=True)

    mag = {}
    for cohort in ("std", "ip"):
        sel = [x for x in recs3 if x["cohort"] == cohort]
        mag[f"{cohort}_j3_mean"] = float(np.mean([x["j3"] for x in sel]))
        mag[f"{cohort}_sj3_mean"] = float(np.mean([x["sj3"] for x in sel]))
        mag[f"{cohort}_tj3_mean"] = float(np.mean([x["tj3"] for x in sel]))
        mag[f"{cohort}_cos_mean"] = float(np.mean([x["cos"] for x in sel]))
        mag[f"{cohort}_pert_norm_median"] = float(np.median([x["pert_norm"] for x in sel]))
    out["magnitude"] = mag
    print(f"   std: raw {mag['std_j3_mean']:.2f} soft {mag['std_sj3_mean']:.2f} "
          f"thresh {mag['std_tj3_mean']:.2f} | ip: raw {mag['ip_j3_mean']:.2f} "
          f"soft {mag['ip_sj3_mean']:.2f} thresh {mag['ip_tj3_mean']:.2f} "
          f"cos {mag['ip_cos_mean']:.2f}", flush=True)

    # ------------------------------------------------------------------
    # 4) Self-noise floors on Adult at the paper's budgets.
    #    KernelSHAP floors: EB configuration (40 audited points, 100
    #    coalitions, 50-row backgrounds).  LIME floor: two explainer
    #    objects with different seeds, 300-sample neighborhood (the EB
    #    budget), measured on the same 40 points.
    # ------------------------------------------------------------------
    print("== 4) self-noise floors", flush=True)
    floor_n = N_POINTS_EB
    idx_floor = eb_pick
    ks_floor, bg_floor, lime_floor = [], [], []
    # Two independent LIME explainer objects under two seeds (paper Sec.
    # exp-protocol), created once so each object's internal sampling stream
    # continues across the audited points.
    l1, _ = make_lime(probs, X_test, n_samples=LIME_NSAMPLES_EB,
                      random_state=RANDOM_STATE)
    l2, _ = make_lime(probs, X_test, n_samples=LIME_NSAMPLES_EB,
                      random_state=RANDOM_STATE + 1)
    t_start = time.time()
    for k, idx in enumerate(idx_floor):
        x0 = X_test[indices_kept[idx]]
        # coalition-sampling floor: same x0, same background, redrawn coalitions
        a1 = kshap_seed_call(kshap_std, x0)
        a2 = kshap_seed_call(kshap_std, x0)
        ks_floor.append(jaccard3(a1, a2))
        # background-resample floor: two independent 50-row backgrounds
        b1 = X_test[rng.choice(X_test.shape[0], size=KSHAP_BACKGROUND, replace=False)]
        b2 = X_test[rng.choice(X_test.shape[0], size=KSHAP_BACKGROUND, replace=False)]
        ka1, _ = make_kshap(probs, b1, n_samples=KSHAP_NSAMPLES)
        ka2, _ = make_kshap(probs, b2, n_samples=KSHAP_NSAMPLES)
        bg_floor.append(jaccard3(ka1(x0), ka2(x0)))
        # LIME self-noise: same x0, two seeds
        lime_floor.append(jaccard3(l1(x0), l2(x0)))
        if (k + 1) % 10 == 0:
            print(f"   {k+1}/{len(idx_floor)}  ({time.time()-t_start:.0f}s)", flush=True)

    out["floors"] = {
        "n_points": int(len(idx_floor)),
        "kshap_coalition_mean": float(np.mean(ks_floor)),
        "kshap_coalition_median": float(np.median(ks_floor)),
        "kshap_background_mean": float(np.mean(bg_floor)),
        "kshap_background_median": float(np.median(bg_floor)),
        "lime_seed_mean": float(np.mean(lime_floor)),
        "lime_seed_median": float(np.median(lime_floor)),
    }
    fl = out["floors"]
    print(f"   coalition {fl['kshap_coalition_mean']:.2f}/{fl['kshap_coalition_median']:.2f} "
          f"bg {fl['kshap_background_mean']:.2f}/{fl['kshap_background_median']:.2f} "
          f"lime {fl['lime_seed_mean']:.2f}/{fl['lime_seed_median']:.2f}", flush=True)

    # ------------------------------------------------------------------
    # 5) Finite-difference facet cross-check on the trained model,
    #    over the 100 audited Adult points (paper Sec. V-A).
    # ------------------------------------------------------------------
    print("== 5) finite-difference facet check", flush=True)
    fd_idx = pick  # the audited 100 points
    rel_diffs = []
    h = 1.5e-6  # central-difference step; h=1e-6..3e-6 all give ~1e-12 medians
    t_start = time.time()
    for k, idx in enumerate(fd_idx):
        x0 = X_test[indices_kept[idx]].astype(np.float64)
        r_stream, info = escape_radius(net, x0)
        layer, unit = info["binding_layer"], info["binding_unit"]
        # central-difference gradient of binding unit's pre-activation
        g_fd = np.zeros(x0.size)
        for j in range(x0.size):
            xp, xm = x0.copy(), x0.copy()
            xp[j] += h; xm[j] -= h
            ap = _preact(net, xp, layer, unit)
            am = _preact(net, xm, layer, unit)
            g_fd[j] = (ap - am) / (2 * h)
        a0 = _preact(net, x0, layer, unit)
        w_star = np.linalg.norm(g_fd, ord=2)
        r_fd = abs(a0) / w_star if w_star > 0 else np.inf
        if np.isfinite(r_fd) and r_stream > 0:
            rel_diffs.append(abs(r_fd - r_stream) / r_stream)
        if (k + 1) % 25 == 0:
            print(f"   {k+1}/{len(fd_idx)}  ({time.time()-t_start:.0f}s)", flush=True)

    rel_diffs = np.array(rel_diffs)
    out["finite_diff"] = {
        "n_points": int(len(rel_diffs)),
        "rel_diff_median": float(np.median(rel_diffs)),
        "rel_diff_max": float(rel_diffs.max()),
    }
    print(f"   median rel diff {out['finite_diff']['rel_diff_median']:.2e}  "
          f"max {out['finite_diff']['rel_diff_max']:.2e}", flush=True)

    # ------------------------------------------------------------------
    # 6) Sigmoid-curvature magnitude across the ball at eta=0.9,
    #    over the 100 audited Adult points (paper Sec. III / Remark 2).
    # ------------------------------------------------------------------
    print("== 6) sigmoid curvature", flush=True)
    curv_idx = pick  # the audited 100 points
    grad_changes, p1_shifts = [], []
    t_start = time.time()
    for k, idx in enumerate(curv_idx):
        x0 = X_test[indices_kept[idx]]
        r = float(radii_kept[idx])
        D = dir_rng.standard_normal((K_DIRS, x0.size))
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-30
        for di in range(K_DIRS):
            u = D[di]
            x = x0 + ETA * r * u  # endpoint only: paper's "at eta = 0.9"
            g0 = _sigmoid_grad(net, x0)
            gx = _sigmoid_grad(net, x)
            denom = np.linalg.norm(g0, ord=np.inf)
            if denom > 0:
                grad_changes.append(abs(np.linalg.norm(gx, ord=np.inf) - denom) / denom)
            p1_shifts.append(abs(_p1(net, x) - _p1(net, x0)))
        if (k + 1) % 25 == 0:
            print(f"   {k+1}/{len(curv_idx)}  ({time.time()-t_start:.0f}s)", flush=True)

    out["sigmoid_curvature"] = {
        "n_evals": len(grad_changes),
        "grad_inf_change_max": float(np.max(grad_changes)) if grad_changes else None,
        "grad_inf_change_median": float(np.median(grad_changes)) if grad_changes else None,
        "p1_shift_max": float(np.max(p1_shifts)) if p1_shifts else None,
    }
    sc = out["sigmoid_curvature"]
    print(f"   |grad p1| change max {sc['grad_inf_change_max']*100:.1f}% "
          f"(median {sc['grad_inf_change_median']*100:.1f}%)  "
          f"p1 shift max {sc['p1_shift_max']:.2e}", flush=True)

    out["experiment_complete"] = True
    path = RESULTS_DIR / "e3d_facet_magnitude.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"\nSaved: {path}")


def _preact(net, x, layer, unit):
    """Pre-activation of hidden unit `unit` in hidden layer `layer` (0-based)."""
    h = np.asarray(x, dtype=np.float64)
    for ell in range(layer):
        a = net.weights[ell] @ h + net.biases[ell]
        h = np.maximum(a, 0.0)
    a = net.weights[layer] @ h + net.biases[layer]
    return float(a[unit])


def _logit(net, x):
    return float(net.forward(np.asarray(x, dtype=np.float64))[0])


def _p1(net, x):
    return 1.0 / (1.0 + np.exp(-_logit(net, x)))


def _sigmoid_grad(net, x):
    """Gradient of p1 = sigmoid(logit) at x (exact via chain rule)."""
    x = np.asarray(x, dtype=np.float64)
    g = logit_grad(net, x)
    p1 = _p1(net, x)
    return p1 * (1.0 - p1) * g


if __name__ == "__main__":
    main()
