"""Task 1 + 2: KernelSHAP re-verification battery + DeepSHAP/Shapley-Taylor comparison.

Reproduces and audits the manuscript's headline claim on UCI Adult:
"KernelSHAP stays at Jaccard@3 = 0.00 inside the AIP on an exactly affine function."

Key finding during development: shap's KernelExplainer applies l1-regularized FEATURE
SELECTION by default (l1_reg="num_features(10)" in shap>=0.47; Lasso-AIC under the
legacy "auto" used on Kaggle). The paper interprets the failure as "variance of the
weighted least-squares regression" (citing Covert & Lee). This battery separates the
two mechanisms:

  * l1 feature selection  (LARS / Lasso-AIC over the MC-sampled design matrix)
  * plain WLS variance

Battery:
  CV   cross-validate manual WLS KernelSHAP vs shap.KernelExplainer(l1_reg=False)
  A    closed-form Shapley constancy + large-budget convergence
  A2   reproduce the 0.00 with shap default l1_reg, and the control with l1_reg=False
  B    coalition exit fraction + accepted-size distribution distortion under rejection
  B2   Jaccard@3 (x0 vs in-polytope pert) for standard / reject / importance variants
  C    background / design-matrix degeneracy check
  D    default (global) background with restricted coalitions
  E    budget sweep
  F    self-noise floor
  G    DeepSHAP (DeepLIFT-Rescale) + Shapley-Taylor interactions (Task 2)
  V    verdict / reframe recommendation

Outputs: kshap_reverification_results.json
"""
import json
import os
import sys
from itertools import combinations

import joblib
import numpy as np
from scipy.special import comb

import shap

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
sys.path.insert(0, SRC)
import tropical_core as core

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kshap_reverification_results.json")

RANDOM_STATE = 42
N_POINTS = 60
N_POINTS_SUB = 20
INAIP_FRAC = 0.95
KSHAP_BG = 50
KSHAP_NSAMPLES = 500
KSHAP_NSAMPLES_LARGE = 10000
BUDGETS = [100, 500, 2000]
PERT_EPS = 0.9

rng = np.random.default_rng(RANDOM_STATE)

mlp = joblib.load(os.path.join(ART, "adult_model.joblib"))
X_test = np.load(os.path.join(ART, "adult_X_test.npy"))
y_test = np.load(os.path.join(ART, "adult_y_test.npy"))
with open(os.path.join(ART, "adult_summary.json")) as fh:
    summary = json.load(fh)

net = core.ReLUMLP.from_sklearn(mlp)
n_features = X_test.shape[1]
print(f"Adult: {n_features} features, {net.n_relus} ReLUs, acc={summary['test_acc']:.4f}")

pick = rng.choice(len(X_test), size=N_POINTS, replace=False)
pick.sort()
work_x0 = X_test[pick].astype(np.float64)
work_r = np.array([core.escape_radius(net, x, norm="l2")[0] for x in work_x0])
print(f"radii: median={np.median(work_r):.4f}  min={work_r.min():.4f}")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def logit(x):
    return net.forward(x.astype(np.float64)).item()


def logit_grad(x):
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


def activation_masks(x):
    h = x.astype(np.float64)
    masks = []
    for ell in range(net.n_layers - 1):
        W, b = net.weights[ell], net.biases[ell]
        a = W @ h + b
        masks.append(a > 0.0)
        h = np.where(masks[-1], a, 0.0)
    return masks


def in_polytope(x0, x):
    m0 = activation_masks(x0)
    m1 = activation_masks(x)
    return all(np.array_equal(a, b) for a, b in zip(m0, m1))


def sample_ball(x0, R, m, rng_local):
    n = x0.size
    dirs = rng_local.standard_normal((m, n))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-30
    rs = R * (rng_local.random(m) ** (1.0 / n))
    return x0 + dirs * rs[:, None]


def in_ball_bg(x0, r, m, rng_local):
    pts = []
    while len(pts) < m:
        cand = sample_ball(x0, INAIP_FRAC * r, m, rng_local)
        for c in cand:
            if in_polytope(x0, c):
                pts.append(c)
            if len(pts) == m:
                break
    return np.array(pts)


def exact_shap(c, x0, mu):
    return c * (x0 - mu)


def jaccard_topk(a, b, k=3):
    sa = frozenset(np.argsort(-np.abs(a))[:k].tolist())
    sb = frozenset(np.argsort(-np.abs(b))[:k].tolist())
    return len(sa & sb) / max(1, len(sa | sb))


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))


def in_polytope_pert(x0, r, rng_local):
    """Random direction perturbation at PERT_EPS*r, shrunk until inside P(x0)."""
    d = rng_local.standard_normal(n_features)
    d /= np.linalg.norm(d) + 1e-30
    xp = x0 + PERT_EPS * r * d
    if not in_polytope(x0, xp):
        for t in np.linspace(0.9, 0.1, 9):
            xp = x0 + t * PERT_EPS * r * d
            if in_polytope(x0, xp):
                break
    return xp


# ---------------------------------------------------------------------------
# Manual KernelSHAP: pure WLS, kernel-proportional sampling.
# Background is a single point mu (as in shap's Independent masker mean).
# ---------------------------------------------------------------------------
def manual_wls_shap(x0, mu, nsamples, rng_local, f=logit,
                    in_polytope_check=None, importance_correct=False):
    n = x0.size
    mass = np.array([(n - 1.0) / (k * (n - k)) for k in range(1, n)])
    q_size = np.concatenate([[0.0], mass / mass.sum(), [0.0]])
    pi = np.zeros(n + 1)
    for k in range(1, n):
        pi[k] = (n - 1) / (comb(n, k) * k * (n - k))

    rows, sizes = [], []
    n_exit = 0
    while len(rows) < nsamples:
        k = rng_local.choice(n + 1, p=q_size)
        S = rng_local.choice(n, size=k, replace=False) if 0 < k < n else (
            np.array([], dtype=int) if k == 0 else np.arange(n))
        mask = np.zeros(n); mask[S] = 1.0
        z = mu + (x0 - mu) * mask
        if in_polytope_check is not None and not in_polytope_check(z):
            n_exit += 1
            continue
        w = pi[k] / (q_size[k] / comb(n, k)) if not importance_correct else 1.0
        rows.append((mask, f(z), w))
        sizes.append(k)

    Z = np.array([r[0] for r in rows])
    fz = np.array([r[1] for r in rows])
    W = np.array([r[2] for r in rows])
    A = np.column_stack([np.ones(len(rows)), Z])
    Wsq = np.sqrt(W)
    coef, *_ = np.linalg.lstsq(A * Wsq[:, None], fz * Wsq, rcond=None)
    return coef[1:], {"n_used": len(rows), "n_exit": n_exit,
                      "exit_frac": n_exit / (n_exit + len(rows)),
                      "sizes": np.array(sizes)}


def shap_lib_attr(x0, bg, nsamples, l1_reg, f=logit):
    expl = shap.KernelExplainer(lambda X: np.array([f(z) for z in X]), bg, link="identity")
    sv = expl.shap_values(x0.reshape(1, -1), nsamples=nsamples, l1_reg=l1_reg, silent=True)
    arr = np.asarray(sv)
    return arr[0] if arr.ndim == 2 else arr.flatten()


# ---------------------------------------------------------------------------
# DeepLIFT-Rescale (DeepSHAP) for the ReLU MLP.
# ---------------------------------------------------------------------------
def deeplift_rescale(x, b):
    n = x.size
    pre_x, act_x = [], [x.astype(np.float64)]
    pre_b, act_b = [], [b.astype(np.float64)]
    hx, hb = x.astype(np.float64), b.astype(np.float64)
    for ell in range(net.n_layers - 1):
        W, bb = net.weights[ell], net.biases[ell]
        ax, ab = W @ hx + bb, W @ hb + bb
        pre_x.append(ax); pre_b.append(ab)
        hx = np.maximum(0.0, ax); hb = np.maximum(0.0, ab)
        act_x.append(hx); act_b.append(hb)
    m = net.weights[-1].astype(np.float64).T.copy()
    for ell in range(net.n_layers - 2, -1, -1):
        zx, zb = pre_x[ell], pre_b[ell]
        denom = zx - zb
        mul = np.where(zx > 0.0, 1.0, 0.0).astype(np.float64)
        cross = (denom != 0.0) & ((zx > 0.0) != (zb > 0.0))
        mul[cross] = (np.maximum(0.0, zx[cross]) - np.maximum(0.0, zb[cross])) / denom[cross]
        m = m * mul[:, None]
        if ell > 0:
            m = net.weights[ell].T @ m
        else:
            m = net.weights[0].T @ m
    return (m.flatten()) * (x - b)


results = {"n_features": int(n_features), "n_points": int(N_POINTS)}

# ===========================================================================
# CV. Cross-validate manual WLS vs shap lib (l1_reg=False).
# ===========================================================================
print("\n" + "=" * 70)
print("CV. Manual WLS KernelSHAP vs shap.KernelExplainer(l1_reg=False)")
print("=" * 70)
cv_jac = []
for i in range(8):
    x0 = work_x0[i]; r = work_r[i]
    bg = in_ball_bg(x0, r, KSHAP_BG, rng)
    mu = bg.mean(axis=0)
    phi_manual, _ = manual_wls_shap(x0, mu, 300, rng)
    phi_lib = shap_lib_attr(x0, bg, 300, l1_reg=False)
    cv_jac.append(jaccard_topk(phi_manual, phi_lib))
    cv_jac.append(jaccard_topk(-phi_manual, -phi_lib))
cv_jac = np.array(cv_jac)
results["CV_manual_vs_lib_wls_jaccard3_med"] = float(np.median(cv_jac))
print(f"  median Jaccard@3 (manual WLS vs shap lib WLS): {np.median(cv_jac):.3f}")
assert np.median(cv_jac) >= 0.7, "manual WLS diverges from shap lib!"

# ===========================================================================
# A. Closed-form Shapley constancy + large-budget convergence (manual WLS).
# ===========================================================================
print("\n" + "=" * 70)
print("A. Closed-form Shapley constancy + large-budget convergence")
print("=" * 70)
a_jac, a_relerr = [], []
for i in range(N_POINTS_SUB):
    x0 = work_x0[i]; r = work_r[i]
    c = logit_grad(x0)
    bg = in_ball_bg(x0, r, KSHAP_BG, rng)
    mu = bg.mean(axis=0)
    phi_exact = exact_shap(c, x0, mu)
    phi_ks, _ = manual_wls_shap(x0, mu, KSHAP_NSAMPLES_LARGE, rng)
    a_jac.append(jaccard_topk(phi_exact, phi_ks))
    a_relerr.append(rel_err(phi_exact, phi_ks))
results["A_large_budget_jaccard3_med"] = float(np.median(a_jac))
results["A_large_budget_relerr_med"] = float(np.median(a_relerr))
print(f"  large-budget (n={KSHAP_NSAMPLES_LARGE}) Jaccard@3 vs exact: med={np.median(a_jac):.3f}  "
      f"rel-err med={np.median(a_relerr):.4f}")

# ===========================================================================
# A2. Reproduce paper 0.00: shap lib with default l1_reg (num_features(10))
#     vs l1_reg=False vs legacy "auto". Jaccard@3 between x0 and in-polytope
#     perturbation, on PROBABILITY output (as in the paper) and on logit.
# ===========================================================================
print("\n" + "=" * 70)
print("A2. shap-lib reproduction: default vs WLS vs legacy 'auto' l1_reg")
print("=" * 70)


def proba(x):
    return 1.0 / (1.0 + np.exp(-logit(x)))


def shap_lib_proba(x0, bg, nsamples, l1_reg):
    expl = shap.KernelExplainer(lambda X: np.array([proba(z) for z in X]), bg)
    sv = expl.shap_values(x0.reshape(1, -1), nsamples=nsamples, l1_reg=l1_reg, silent=True)
    arr = np.asarray(sv)
    return arr[0] if arr.ndim == 2 else arr.flatten()


a2 = {lbl: {"jac": []} for lbl in ("default", "wls", "legacy_auto")}
for i in range(min(20, N_POINTS)):
    x0 = work_x0[i]; r = work_r[i]
    bg = in_ball_bg(x0, r, KSHAP_BG, rng)
    mu = bg.mean(axis=0)
    xp = in_polytope_pert(x0, r, rng)
    for lbl, l1 in (("default", "num_features(10)"), ("wls", False), ("legacy_auto", "auto")):
        phi0 = shap_lib_proba(x0, bg, KSHAP_NSAMPLES, l1)
        phip = shap_lib_proba(xp, bg, KSHAP_NSAMPLES, l1)
        a2[lbl]["jac"].append(jaccard_topk(phi0, phip))
for lbl in a2:
    v = np.array(a2[lbl]["jac"])
    print(f"  {lbl:>12}: median Jaccard@3 = {np.median(v):.3f}")
    results[f"A2_{lbl}_jaccard3_med"] = float(np.median(v))

# ===========================================================================
# B. Coalition exit fraction + accepted-size distribution distortion.
# ===========================================================================
print("\n" + "=" * 70)
print("B. Coalition exit fraction + accepted-size distribution distortion")
print("=" * 70)
exit_fracs, kls, maxratios = [], [], []
for i in range(min(20, N_POINTS)):
    x0 = work_x0[i]; r = work_r[i]
    bg = in_ball_bg(x0, r, KSHAP_BG, rng)
    mu = bg.mean(axis=0)
    n = n_features
    pi = np.zeros(n + 1)
    for k in range(1, n):
        pi[k] = (n - 1) / (comb(n, k) * k * (n - k))
    trials = np.zeros(n + 1); accepts = np.zeros(n + 1)
    for _ in range(800):
        k = rng.integers(1, n)
        S = rng.choice(n, size=k, replace=False)
        mask = np.zeros(n); mask[S] = 1.0
        z = mu + (x0 - mu) * mask
        trials[k] += 1
        if in_polytope(x0, z):
            accepts[k] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        acc_rate = np.where(trials > 0, accepts / np.maximum(trials, 1), np.nan)
    exit_fracs.append(1.0 - np.nanmean(acc_rate[1:-1]))
    pi_eff = pi * np.where(np.isnan(acc_rate), 1.0, acc_rate)
    pi_eff = pi_eff / pi_eff.sum()
    pi_norm = pi / pi.sum()
    eps = 1e-12
    kls.append(float(np.sum(pi_norm * np.log((pi_norm + eps) / (pi_eff + eps)))))
    ok = np.isfinite(acc_rate) & (pi > 0)
    maxratios.append(float(np.max(pi_eff[ok] / np.maximum(pi_norm[ok], eps))))
results["B_median_exit_frac"] = float(np.median(exit_fracs))
results["B_mean_exit_frac"] = float(np.mean(exit_fracs))
results["B_median_KL_accepted_vs_kernel"] = float(np.median(kls))
results["B_median_max_weight_ratio"] = float(np.median(maxratios))
print(f"  median exit fraction of masked coalitions: {np.median(exit_fracs):.4f} "
      f"(mean {np.mean(exit_fracs):.4f})")
print(f"  median KL(accepted size dist || Shapley kernel): {np.median(kls):.4f}")
print(f"  median max accepted/kernel weight ratio: {np.median(maxratios):.2f}")

# ===========================================================================
# B2. Jaccard@3 (x0 vs in-polytope pert) — manual WLS variants, matched budget.
# ===========================================================================
print("\n" + "=" * 70)
print("B2. Manual WLS variants: standard / reject / importance-corrected")
print("=" * 70)
b2 = {"standard": [], "reject": [], "importance": []}
for i in range(N_POINTS_SUB):
    x0 = work_x0[i]; r = work_r[i]
    bg = in_ball_bg(x0, r, KSHAP_BG, rng)
    mu = bg.mean(axis=0)
    xp = in_polytope_pert(x0, r, rng)
    for v in b2:
        if v == "standard":
            phi0, _ = manual_wls_shap(x0, mu, KSHAP_NSAMPLES, rng)
            phip, _ = manual_wls_shap(xp, mu, KSHAP_NSAMPLES, rng)
        elif v == "reject":
            phi0, _ = manual_wls_shap(x0, mu, KSHAP_NSAMPLES, rng,
                                      in_polytope_check=lambda z: in_polytope(x0, z))
            phip, _ = manual_wls_shap(xp, mu, KSHAP_NSAMPLES, rng,
                                      in_polytope_check=lambda z: in_polytope(xp, z))
        else:
            phi0, _ = manual_wls_shap(x0, mu, KSHAP_NSAMPLES, rng,
                                      in_polytope_check=lambda z: in_polytope(x0, z),
                                      importance_correct=True)
            phip, _ = manual_wls_shap(xp, mu, KSHAP_NSAMPLES, rng,
                                      in_polytope_check=lambda z: in_polytope(xp, z),
                                      importance_correct=True)
        b2[v].append(jaccard_topk(phi0, phip))
for v in b2:
    print(f"  {v:>10}: median Jaccard@3 = {np.median(b2[v]):.3f}")
    results[f"B2_{v}_jaccard3_med"] = float(np.median(b2[v]))

# ===========================================================================
# C. Background degeneracy.
# ===========================================================================
print("\n" + "=" * 70)
print("C. Background / design-matrix non-degeneracy")
print("=" * 70)
min_deltas = []
for i in range(10):
    x0 = work_x0[i]; r = work_r[i]
    bg = in_ball_bg(x0, r, KSHAP_BG, rng)
    mu = bg.mean(axis=0)
    min_deltas.append(float(((x0 - mu) ** 2).min()))
results["C_min_abs_delta_median"] = float(np.median(min_deltas))
print(f"  median min_j |x0_j - mu_j| = {np.median(min_deltas):.3e}")

# ===========================================================================
# D. Default (global) background + restricted coalitions.
# ===========================================================================
print("\n" + "=" * 70)
print("D. Default background, restricted coalitions")
print("=" * 70)
mu_global = X_test.mean(axis=0)
d_jac = {"default_no_reject": [], "default_reject": []}
for i in range(min(30, N_POINTS)):
    x0 = work_x0[i]; r = work_r[i]
    xp = in_polytope_pert(x0, r, rng)
    phi0, _ = manual_wls_shap(x0, mu_global, KSHAP_NSAMPLES, rng)
    phip, _ = manual_wls_shap(xp, mu_global, KSHAP_NSAMPLES, rng)
    d_jac["default_no_reject"].append(jaccard_topk(phi0, phip))
    phi0r, _ = manual_wls_shap(x0, mu_global, KSHAP_NSAMPLES, rng,
                               in_polytope_check=lambda z: in_polytope(x0, z))
    phipr, _ = manual_wls_shap(xp, mu_global, KSHAP_NSAMPLES, rng,
                               in_polytope_check=lambda z: in_polytope(xp, z))
    d_jac["default_reject"].append(jaccard_topk(phi0r, phipr))
for k in d_jac:
    v = np.array(d_jac[k])
    print(f"  {k}: median Jaccard@3 = {np.median(v):.3f}")
    results[f"D_{k}_jaccard3_med"] = float(np.median(v))

# ===========================================================================
# E. Budget sweep (manual WLS, in-chamber mu).
# ===========================================================================
print("\n" + "=" * 70)
print("E. Budget sweep")
print("=" * 70)
e_rows = {}
for bgt in BUDGETS:
    js = []
    for i in range(N_POINTS_SUB):
        x0 = work_x0[i]; r = work_r[i]
        bg = in_ball_bg(x0, r, KSHAP_BG, rng)
        mu = bg.mean(axis=0)
        xp = in_polytope_pert(x0, r, rng)
        phi0, _ = manual_wls_shap(x0, mu, bgt, rng)
        phip, _ = manual_wls_shap(xp, mu, bgt, rng)
        js.append(jaccard_topk(phi0, phip))
    e_rows[bgt] = float(np.median(js))
    print(f"  nsamples={bgt:5d}: median Jaccard@3 = {e_rows[bgt]:.3f}")
results["E_budget_jaccard"] = e_rows

# ===========================================================================
# F. Self-noise floor (manual WLS, main budget).
# ===========================================================================
print("\n" + "=" * 70)
print("F. Self-noise floor")
print("=" * 70)
f_jac = []
for i in range(N_POINTS_SUB):
    x0 = work_x0[i]; r = work_r[i]
    bg = in_ball_bg(x0, r, KSHAP_BG, rng)
    mu = bg.mean(axis=0)
    phi1, _ = manual_wls_shap(x0, mu, KSHAP_NSAMPLES, rng)
    phi2, _ = manual_wls_shap(x0, mu, KSHAP_NSAMPLES, rng)
    f_jac.append(jaccard_topk(phi1, phi2))
results["F_selfnoise_jaccard3_med"] = float(np.median(f_jac))
print(f"  self-noise Jaccard@3 (median): {np.median(f_jac):.3f}")

# ===========================================================================
# G. DeepSHAP + Shapley-Taylor (Task 2).
# ===========================================================================
print("\n" + "=" * 70)
print("G. DeepSHAP (DeepLIFT-Rescale) + Shapley-Taylor interactions")
print("=" * 70)
g_jac, g_relerr, g_int = [], [], []
for i in range(N_POINTS):
    x0 = work_x0[i]; r = work_r[i]
    c = logit_grad(x0)
    bg = in_ball_bg(x0, r, KSHAP_BG, rng)
    mu = bg.mean(axis=0)
    phi_exact = exact_shap(c, x0, mu)
    phi_deep = deeplift_rescale(x0, mu)
    g_jac.append(jaccard_topk(phi_exact, phi_deep))
    g_relerr.append(rel_err(phi_exact, phi_deep))
    # Shapley-Taylor 2nd-order: discrete 2nd diff along top-4 gradient features.
    ii = np.argsort(-np.abs(c))[:4]
    ints = []
    for a in range(len(ii)):
        for bb in range(a + 1, len(ii)):
            i1, i2 = ii[a], ii[bb]
            e = np.zeros(n_features); e[i1] = 1.0
            e2 = np.zeros(n_features); e2[i2] = 1.0
            h = 0.1 * r
            d2 = (logit(x0 + h * e + h * e2) - logit(x0 + h * e)
                  - logit(x0 + h * e2) + logit(x0)) / (h * h)
            ints.append(abs(d2))
    g_int.append(float(np.max(ints)))
g_jac = np.array(g_jac); g_relerr = np.array(g_relerr); g_int = np.array(g_int)
results["G_deepshap_jaccard3_vs_exact_med"] = float(np.median(g_jac))
results["G_deepshap_relerr_vs_exact_med"] = float(np.median(g_relerr))
results["G_shapley_taylor_max_interaction"] = float(np.median(g_int))
print(f"  DeepSHAP vs exact: median Jaccard@3 = {np.median(g_jac):.3f}")
print(f"  DeepSHAP vs exact: median rel-err = {np.median(g_relerr):.2e}")
print(f"  Shapley-Taylor max |2nd interaction| (med over pts): {np.median(g_int):.2e}")

# ===========================================================================
# H. Control: exact-Shapley and DeepSHAP stability between x0 and xp.
#     The paper's metric compares attrs at x0 vs attrs at an in-polytope xp.
#     Exact Shapley phi = c*(x0-mu) changes with x0 (background dependence),
#     so we must know the GROUND-TRUTH x0-vs-xp Jaccard to interpret the 0.00.
# ===========================================================================
print("\n" + "=" * 70)
print("H. Ground-truth Shapley stability between x0 and in-polytope xp")
print("=" * 70)
h_exact, h_deep, h_grad = [], [], []
h_nearzero = []
for i in range(N_POINTS):
    x0 = work_x0[i]; r = work_r[i]
    c = logit_grad(x0)
    bg = in_ball_bg(x0, r, KSHAP_BG, rng)
    mu = bg.mean(axis=0)
    xp = in_polytope_pert(x0, r, rng)
    cp = logit_grad(xp)
    phi_exact_x0 = exact_shap(c, x0, mu)
    phi_exact_xp = exact_shap(cp, xp, mu)
    h_exact.append(jaccard_topk(phi_exact_x0, phi_exact_xp))
    h_deep.append(jaccard_topk(deeplift_rescale(x0, mu), deeplift_rescale(xp, mu)))
    h_grad.append(jaccard_topk(c, cp))
    h_nearzero.append(float(np.mean(np.abs(x0 - mu) < 0.01 * r)))
h_exact = np.array(h_exact); h_deep = np.array(h_deep); h_grad = np.array(h_grad)
results["H_exact_shap_jaccard3_x0_vs_xp_med"] = float(np.median(h_exact))
results["H_deepshap_jaccard3_x0_vs_xp_med"] = float(np.median(h_deep))
results["H_grad_jaccard3_x0_vs_xp_med"] = float(np.median(h_grad))
results["H_mean_frac_features_near_background"] = float(np.mean(h_nearzero))
print(f"  EXACT Shapley, Jaccard@3 (x0 vs xp):  med = {np.median(h_exact):.3f}")
print(f"  DeepSHAP,     Jaccard@3 (x0 vs xp):  med = {np.median(h_deep):.3f}")
print(f"  gradient,     Jaccard@3 (x0 vs xp):  med = {np.median(h_grad):.3f}")
print(f"  mean fraction of features with |x0-mu| < 0.01*r: {np.mean(h_nearzero):.3f}")

# ===========================================================================
# V. Verdict.
# ===========================================================================
verdict = {
    "manual_wls_matches_shap_lib": bool(results["CV_manual_vs_lib_wls_jaccard3_med"] >= 0.7),
    "paper_000_reproduced_with_default_l1": bool(results["A2_default_jaccard3_med"] < 0.5),
    "wls_converges_to_exact_at_large_budget": bool(results["A_large_budget_jaccard3_med"] >= 0.9),
    "exit_fraction_significant": bool(results["B_median_exit_frac"] > 0.05),
    "rejection_distorts_weights": bool(results["B_median_KL_accepted_vs_kernel"] > 0.05),
    "deepshap_exact_incore": bool(results["G_deepshap_jaccard3_vs_exact_med"] >= 0.95),
    "exact_shap_changes_top3_inside_polytope": bool(results["H_exact_shap_jaccard3_x0_vs_xp_med"] < 0.9),
}
results["verdict"] = verdict
print("\n" + "=" * 70)
print("VERDICT")
print("=" * 70)
for k, v in verdict.items():
    print(f"  {k}: {v}")

with open(OUT, "w") as fh:
    json.dump(results, fh, indent=2, default=float)
print("\nSaved:", OUT)
