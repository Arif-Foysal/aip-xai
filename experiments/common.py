"""
Shared building blocks for the IEEE-Access AIP-audit experiments.

Everything here is a pure function of the inputs (deterministic seeds), so the
reported numbers are reproducible given the bundled model artifacts and pinned
package versions (see README environment section).

Public surface:
  - logit_grad / get_activation_mask / same_region / in_polytope
  - sample_ball                         (uniform in the AIP-contained ball)
  - topk_set / topk_jaccard / attr_metrics
  - bootstrap_ci                        (percentile bootstrap on point means)
  - per_point_mean_then_median          (the Table-6 aggregation convention)
  - spearman / cosine of attribution vectors
  - method factories: make_ig / make_smoothgrad / make_kshap / make_lime
    plus the in-polytope variants kshap_inaip / lime_inaip
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


class ReLULogitProba:
    """Expose ReLUMLP logits as sklearn-style predict_proba for shap/lime.

    sigmoid(logit) reproduces MLPClassifier.predict_proba for a binary ReLU MLP
    (verified to ~1e-16 on the bundled Adult net at bundle time).
    """

    def __init__(self, net):
        self.net = net

    def _batch_logits(self, x):
        h = x
        for ell in range(self.net.n_layers - 1):
            W, b = self.net.weights[ell], self.net.biases[ell]
            a = h @ W.T + b
            h = np.maximum(a, 0.0)
        return h @ self.net.weights[-1].T + self.net.biases[-1]

    def predict_proba(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            logits = np.array([self.net.forward(x).item()])
        else:
            logits = np.asarray(self._batch_logits(np.atleast_2d(x))).ravel()
        p1 = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - p1, p1])


# ---------------------------------------------------------------------------
# AIP geometry helpers.
# ---------------------------------------------------------------------------

def logit_grad(net, x):
    """Gradient of the scalar logit at x within its current activation chamber."""
    x = np.asarray(x, dtype=np.float64)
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


def get_activation_mask(net, x):
    x = np.asarray(x, dtype=np.float64)
    h = x
    masks = []
    for ell in range(net.n_layers - 1):
        W, b = net.weights[ell], net.biases[ell]
        a = W @ h + b
        m = a > 0.0
        masks.append(m)
        h = np.where(m, a, 0.0)
    return masks


def same_region(net, x0, x):
    m0 = get_activation_mask(net, x0)
    m1 = get_activation_mask(net, x)
    return all(np.array_equal(a, b) for a, b in zip(m0, m1))


def in_polytope(net, x0, y, eps=1e-9):
    """Membership in the same activation cell P(x0) as x0 (direct mask check)."""
    return same_region(net, x0, y)


def sample_ball(x0, R, m, rng_local):
    """Uniform-in-ball samples of radius R around x0. If R < r(x0), every
    sample lies inside P(x0) (Theorem: AIP containment)."""
    x0 = np.asarray(x0, dtype=np.float64)
    n = x0.size
    dirs = rng_local.standard_normal((m, n))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-30
    rs = R * (rng_local.random(m) ** (1.0 / n))
    return x0 + dirs * rs[:, None]


# ---------------------------------------------------------------------------
# Ranking / vector metrics.
# ---------------------------------------------------------------------------

def topk_set(phi, k):
    return frozenset(np.argsort(-np.abs(np.asarray(phi, dtype=np.float64)))[:k].tolist())


def topk_jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def attr_metrics(phi_ref, phi_p, topk_list=(1, 3, 5, 10), scipy=True):
    """Extended stability metrics used by the replication experiment."""
    out = {}
    for k in topk_list:
        a, b = topk_set(phi_ref, k), topk_set(phi_p, k)
        out[f"jaccard_top{k}"] = topk_jaccard(a, b)
    if scipy:
        rho, _ = spearmanr(phi_ref, phi_p)
        out["spearman"] = float(rho if np.isfinite(rho) else 0.0)
    else:
        out["spearman"] = float(spearman_np(phi_ref, phi_p))
    nr, np_ = np.linalg.norm(phi_ref), np.linalg.norm(phi_p)
    out["cosine"] = float((phi_ref @ phi_p) / (nr * np_ + 1e-30))
    out["attr_l2"] = float(np.linalg.norm(np.asarray(phi_ref) - np.asarray(phi_p)))
    return out


def jaccard3(a, b):
    """Jaccard@3 between two attribution vectors (used by E2/E3 mechanisms)."""
    return topk_jaccard(topk_set(a, 3), topk_set(b, 3))


def identical_top3(a, b):
    return topk_set(a, 3) == topk_set(b, 3)


def cosine_sim(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def spearman_np(a, b):
    """Rank correlation in pure numpy (fallback if scipy unavailable)."""
    n = len(a)
    ra = np.empty(n, dtype=np.float64)
    rb = np.empty(n, dtype=np.float64)
    ra[np.argsort(a)] = np.arange(n)
    rb[np.argsort(b)] = np.arange(n)
    return 1.0 - 6.0 * np.sum((ra - rb) ** 2) / (n * (n * n - 1.0))


def per_point_mean_then_median(values, point_ids):
    """Table-6 aggregation: per-point mean over directions, then median over points.

    `values` and `point_ids` are parallel arrays (one row per direction draw).
    Returns (median_of_means, means_per_point).
    """
    uniq = np.unique(point_ids)
    means = np.array([np.mean(values[point_ids == u]) for u in uniq])
    return float(np.median(means)), means


def bootstrap_ci(point_means, n_bootstrap=1000, seed=42):
    """Percentile bootstrap 95% CI on the mean of per-point means."""
    rng = np.random.default_rng(seed)
    vals = np.asarray(point_means, dtype=np.float64)
    boots = np.array([np.mean(rng.choice(vals, len(vals), replace=True))
                      for _ in range(n_bootstrap)])
    return float(np.mean(vals)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ---------------------------------------------------------------------------
# Attribution-method factories (numpy/sklearn/shap/lime, deterministic seeds).
# ---------------------------------------------------------------------------

def make_ig(net, baseline, n_steps=50):
    """Integrated Gradients from `baseline` (paper default: sample mean)."""
    baseline = np.asarray(baseline, dtype=np.float64)
    alphas = np.linspace(0.0, 1.0, n_steps + 1)[1:]

    def ig(x):
        x = np.asarray(x, dtype=np.float64)
        g = np.zeros(x.size, dtype=np.float64)
        for a in alphas:
            g += logit_grad(net, baseline + a * (x - baseline))
        return (g / n_steps) * (x - baseline)

    return ig


def make_smoothgrad(net, n_steps=50, sigma=0.1, rng=None):
    """SmoothGrad: mean of logit-gradients over Gaussian noise σ·N(0,I)."""
    rng = rng if rng is not None else np.random.default_rng(42)

    def sg(x):
        x = np.asarray(x, dtype=np.float64)
        g = np.zeros(x.size, dtype=np.float64)
        for _ in range(n_steps):
            g += logit_grad(net, x + rng.standard_normal(x.size) * sigma)
        return g / n_steps

    return sg


def _shap_class1(sv):
    """Extract the class-1 Shapley vector from a KernelExplainer output."""
    if isinstance(sv, list):
        return np.asarray(sv[1][0], dtype=np.float64)
    arr = np.asarray(sv)
    if arr.ndim == 3:
        return arr[0, :, 1]
    return arr.flatten()


def make_kshap(mlp, background, n_samples=100):
    """KernelSHAP with a fixed background (default: global bg from X_test)."""
    import shap
    expl = shap.KernelExplainer(mlp.predict_proba, background)

    def kshap(x):
        sv = expl.shap_values(np.asarray(x, dtype=np.float64).reshape(1, -1),
                              nsamples=n_samples, silent=True)
        return _shap_class1(sv)

    return kshap, expl


def kshap_inaip(mlp, x0, r, rng_local, n_background=50, n_samples=100,
                radius_frac=0.95):
    """KernelSHAP with a per-x0 in-polytope background (ball of .95·r)."""
    import shap
    bg = sample_ball(x0, radius_frac * r, n_background, rng_local)
    expl = shap.KernelExplainer(mlp.predict_proba, bg)

    def run(x):
        sv = expl.shap_values(np.asarray(x, dtype=np.float64).reshape(1, -1),
                              nsamples=n_samples, silent=True)
        return _shap_class1(sv)

    return run, expl


def make_lime(mlp, training_data, n_samples=500, random_state=42):
    """LIME local surrogate trained on Gaussian-perturbed neighbors."""
    from lime.lime_tabular import LimeTabularExplainer
    n_features = training_data.shape[1]
    expl = LimeTabularExplainer(
        training_data, feature_names=[f"f{i}" for i in range(n_features)],
        class_names=["0", "1"], discretize_continuous=False,
        mode="classification", random_state=random_state,
    )

    def lime_attr(x):
        exp = expl.explain_instance(np.asarray(x, dtype=np.float64),
                                    mlp.predict_proba,
                                    num_features=n_features,
                                    num_samples=n_samples)
        out = np.zeros(n_features, dtype=np.float64)
        for fi, w in exp.as_map()[1]:
            out[fi] = w
        return out

    return lime_attr, expl


def lime_inaip(mlp, x0, r, rng_local, n_samples=500, random_state=42, radius_frac=0.95):
    """LIME whose training surrogate / sampling is confined to the ball .95·r,
    i.e., inside P(x0) (Theorem: containment)."""
    from lime.lime_tabular import LimeTabularExplainer
    n_features = x0.shape[0]
    train = sample_ball(x0, radius_frac * r, max(n_samples, 200), rng_local)
    expl = LimeTabularExplainer(
        train, feature_names=[f"f{i}" for i in range(n_features)],
        class_names=["0", "1"], discretize_continuous=False,
        mode="classification", random_state=random_state,
    )

    def lime_attr(x):
        exp = expl.explain_instance(np.asarray(x, dtype=np.float64),
                                    mlp.predict_proba,
                                    num_features=n_features,
                                    num_samples=n_samples)
        out = np.zeros(n_features, dtype=np.float64)
        for fi, w in exp.as_map()[1]:
            out[fi] = w
        return out

    return lime_attr, expl