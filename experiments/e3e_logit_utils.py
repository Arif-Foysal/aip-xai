#!/usr/bin/env python
"""Shared metrics and logit-target explainers for experiment E3e.

These helpers are used by the canonical E3e scripts on the E3c pipeline:

  * ``e3e_logit_target_e3c.py`` — logit as the explained function
  * ``e3e_prob_target_e3c.py``  — matched probability-target baseline

The archived-model E3e run that originally lived in ``e3e_logit_target.py``
has been retired; the canonical paper numbers come from the ``_e3c`` scripts.

Constants and functions are identical to the original E3e implementation so
the protocol (N=60 points, 5 directions, eta=0.9, 100 KernelSHAP coalitions,
500 LIME samples, 50-row background) is unchanged.
"""
from __future__ import annotations

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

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


# ---------------------------------------------------------------------------
# Logit target.
# ---------------------------------------------------------------------------
def make_logit_fn(net):
    """Scalar logit function from the lifted ReLUMLP.

    ``net.forward`` returns the final linear pre-activation (the logit).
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
