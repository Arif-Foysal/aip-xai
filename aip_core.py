"""
aip_core — core library for the IEEE Access paper's AIP audit package.

Dependency-free (numpy-only) engine containing exactly the pieces the
paper's experiments need:

  - ReLUMLP              — minimal numpy-only feedforward ReLU network
  - streaming_jacobian   — layer-wise input-Jacobian propagation (§4.1)
  - escape_radius        — exact AIP escape radius via the streaming Jacobian
  - bruteforce_escape_radius — random-direction binary-search oracle (ground truth)
  - aip_constraints      — half-space description of the AIP at x0
  - format_result, save_results — [RESULT]-line / JSON output helpers

Not included: chamber walks / counterfactual experiments, torch hooks, and
Kaggle-mount discovery.

Concept-to-implementation map:
  escape_radius : "The escape radius", Theorem 2 (thm:radius)
                  (r = min_i |a_i(x0)| / ||w_i||_*)
  streaming_jacobian : §4.1 streaming Jacobian (J^ell = W^ell D^ell-1 J^ell-1)
  aip_constraints : Definition "AIP" half-space description (Theorem 1, thm:aip)
  bruteforce_escape_radius : independent numerical oracle used as ground truth in E1
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# I/O helpers (kept so the paper's scripts emit the same [RESULT] convention).
# ---------------------------------------------------------------------------

def format_result(key, value, comment=None):
    """Print a greppable [RESULT] line and return the formatted string."""
    line = f"[RESULT] {key} = {value}"
    if comment:
        line += f"  # {comment}"
    print(line)
    return line


def save_results(data: dict, path):
    """Write a results dict as JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  Saved: {p}")


# ---------------------------------------------------------------------------
# Minimal ReLU MLP (numpy-only).
# ---------------------------------------------------------------------------

@dataclass
class ReLUMLP:
    """Feedforward ReLU MLP: y = W^(L) ReLU(... ReLU(W^(1) x + b^(1)) ... ) + b^(L).

    Hidden layers use ReLU; the final layer is linear. Weights and biases are
    plain numpy arrays. Chambers are determined by the hidden ReLUs.
    """
    weights: list[np.ndarray]   # [W^(1), ..., W^(L)], shapes [d_l, d_{l-1}]
    biases: list[np.ndarray]    # [b^(1), ..., b^(L)], shapes [d_l]

    @classmethod
    def random(cls, dims: list[int], seed: int = 0, scale: float = 1.0) -> "ReLUMLP":
        """Glorot-ish random init. dims = [n_in, h_1, ..., h_{L-1}, n_out]."""
        rng = np.random.default_rng(seed)
        weights, biases = [], []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            w = rng.standard_normal((d_out, d_in)) * scale * np.sqrt(2.0 / d_in)
            b = rng.standard_normal(d_out) * 0.1
            weights.append(w)
            biases.append(b)
        return cls(weights=weights, biases=biases)

    @classmethod
    def from_sklearn(cls, mlp) -> "ReLUMLP":
        """Lift a trained sklearn MLPClassifier / MLPRegressor into ReLUMLP.

        sklearn stores coefs as (fan_in, fan_out); we want (d_out, d_in).
        Hidden activation must be 'relu'. `forward()` returns the final linear
        pre-activation (logits for binary classifiers via MLPClassifier).
        """
        if mlp.activation != "relu":
            raise ValueError(f"Expected hidden activation 'relu', got {mlp.activation!r}")
        weights = [c.T.copy() for c in mlp.coefs_]
        biases = [b.copy() for b in mlp.intercepts_]
        return cls(weights=weights, biases=biases)

    @classmethod
    def from_weights(cls, weights: list[np.ndarray], biases: list[np.ndarray]) -> "ReLUMLP":
        """Build from explicit weight/bias lists (used for the bundled Adult model)."""
        return cls(weights=[w.copy() for w in weights],
                   biases=[b.copy() for b in biases])

    @property
    def n_layers(self) -> int:
        return len(self.weights)

    @property
    def n_relus(self) -> int:
        """Total ReLU units (all layers except the final linear one)."""
        return sum(b.shape[0] for b in self.biases[:-1])

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for ell in range(self.n_layers - 1):
            h = np.maximum(0.0, self.weights[ell] @ h + self.biases[ell])
        return self.weights[-1] @ h + self.biases[-1]

    def activation_pattern(self, x: np.ndarray) -> list[np.ndarray]:
        """Per-hidden-layer boolean masks σ^(ℓ)(x): True = unit active."""
        masks = []
        h = x
        for ell in range(self.n_layers - 1):
            a = self.weights[ell] @ h + self.biases[ell]
            mask = a > 0.0
            masks.append(mask)
            h = np.where(mask, a, 0.0)
        return masks


# ---------------------------------------------------------------------------
# Streaming Jacobian propagation (§4.1).
# ---------------------------------------------------------------------------

def streaming_jacobian(net: ReLUMLP, x: np.ndarray, profile: bool = False):
    """Return per-hidden-layer (J^(ell), a^(ell), ell) pairs evaluated at x.

    J^(ell) has shape [d_ell, n] — one row per ReLU at layer ell, the gradient
    of that pre-activation w.r.t. the input. a^(ell) is the pre-activation
    vector at x. Yields hidden layers only (the final linear layer is not a
    chamber-defining layer).

    When ``profile=True``, every yielded tuple is ``(J, a, ell, prof_step)``
    where ``prof_step`` records {"layer": ell, "elapsed_s", "current_bytes",
    "peak_bytes"} for the matmul that produced that layer's Jacobian. The
    caller is responsible for tracemalloc lifecycle.
    """
    import time
    import tracemalloc
    h = x
    J = None
    if profile and not tracemalloc.is_tracing():
        tracemalloc.start()
    for ell in range(net.n_layers - 1):
        W, b = net.weights[ell], net.biases[ell]
        t0 = time.perf_counter() if profile else None
        # J^(ell) = W · D^(ell-1) · J^(ell-1); for ell=0, D^(-1)·J^(-1) := I.
        J = W if J is None else W @ J
        a = W @ h + b
        if profile:
            cur, peak = tracemalloc.get_traced_memory()
            yield J, a, ell, {
                "layer": ell,
                "elapsed_s": time.perf_counter() - t0,
                "current_bytes": int(cur),
                "peak_bytes": int(peak),
            }
        else:
            yield J, a, ell
        mask = a > 0.0
        # D^(ell) applied to next layer's input: zero out inactive rows of J
        # and inactive entries of h before the next W multiplies in.
        J = J * mask[:, None]
        h = np.where(mask, a, 0.0)


def aip_constraints(net: ReLUMLP, x0: np.ndarray):
    """Half-space description of the AIP at x0.

    Returns (W_aip, b_aip, signs) such that the AIP is
        { x : signs[i] * (W_aip[i] @ x + b_aip[i]) >= 0  for all i }.
    Each row corresponds to one ReLU; the active path is encoded in `signs`.
    """
    rows_W, rows_b, signs = [], [], []
    for J, a, ell in streaming_jacobian(net, x0):
        # a = J x0 + c, so the affine function is a_i(x) = J[i]·x + (a_i - J[i]·x0).
        c = a - J @ x0
        for i in range(J.shape[0]):
            rows_W.append(J[i])
            rows_b.append(c[i])
            signs.append(1.0 if a[i] > 0.0 else -1.0)
    return np.array(rows_W), np.array(rows_b), np.array(signs)


def escape_radius(net: ReLUMLP, x0: np.ndarray, norm: str = "l2",
                  profile: bool = False):
    """Exact escape radius r(x0).

    r = min_i |a_i(x0)| / ||w_i||_*  where w_i = ∂ a_i / ∂ x.
    Dual norms: l2 -> l2, linf -> l1, l1 -> linf.

    Returns (radius, info) with info = (binding_layer, binding_unit, binding_w_norm).
    When ``profile=True``, ``info`` also contains "per_layer", "total_s" and
    "peak_bytes" aggregate fields.
    """
    import time
    import tracemalloc
    if norm == "l2":
        dual_p = 2
    elif norm == "linf":
        dual_p = 1
    elif norm == "l1":
        dual_p = np.inf
    else:
        raise ValueError(f"unsupported norm: {norm}")

    started_tracing = False
    if profile and not tracemalloc.is_tracing():
        tracemalloc.start()
        started_tracing = True
    t_start = time.perf_counter() if profile else None

    best = (np.inf, -1, -1, np.nan)
    per_layer = [] if profile else None
    iterator = streaming_jacobian(net, x0, profile=profile)
    for item in iterator:
        if profile:
            J, a, ell, prof_step = item
            per_layer.append(prof_step)
        else:
            J, a, ell = item
        # row-wise dual norms
        row_norms = np.linalg.norm(J, ord=dual_p, axis=1)
        # Guard: a unit with all-zero gradient is unreachable in input space;
        # treat its ratio as +inf so it cannot be the binding constraint.
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(row_norms > 0, np.abs(a) / row_norms, np.inf)
        i = int(np.argmin(ratios))
        if ratios[i] < best[0]:
            best = (float(ratios[i]), ell, i, float(row_norms[i]))
    radius, layer, unit, w_norm = best
    info = {"binding_layer": layer, "binding_unit": unit,
            "binding_w_norm": w_norm}
    if profile:
        cur, peak = tracemalloc.get_traced_memory()
        info["per_layer"] = per_layer
        info["total_s"] = time.perf_counter() - t_start
        info["peak_bytes"] = int(peak)
        info["current_bytes"] = int(cur)
        if started_tracing:
            tracemalloc.stop()
    return radius, info


# ---------------------------------------------------------------------------
# Brute-force oracle: random-direction binary search to the first activation
# flip. Minimum over directions is an upper bound on r(x0), converging to it
# as n_directions → ∞.
# ---------------------------------------------------------------------------

def _first_flip_along(net: ReLUMLP, x0: np.ndarray, d: np.ndarray,
                      sigma0: list[np.ndarray], t_max: float, tol: float) -> Optional[float]:
    """Binary-search the smallest t in (0, t_max] where σ(x0 + t·d) ≠ σ0,
    or None if no flip in that range.
    """
    def flipped(t):
        sig = net.activation_pattern(x0 + t * d)
        return any(not np.array_equal(s, s0) for s, s0 in zip(sig, sigma0))

    if not flipped(t_max):
        return None
    lo, hi = 0.0, t_max
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if flipped(mid):
            hi = mid
        else:
            lo = mid
    return hi


def bruteforce_escape_radius(net: ReLUMLP, x0: np.ndarray, norm: str = "l2",
                             n_directions: int = 256, seed: int = 0,
                             t_max: float = 10.0, tol: float = 1e-9):
    """Random-direction binary search. For l2, sample directions uniformly on
    the unit sphere; for linf, sample sign vectors. Returns the minimum flip
    distance in the chosen norm.
    """
    rng = np.random.default_rng(seed)
    n = x0.size
    sigma0 = net.activation_pattern(x0)

    best = np.inf
    best_dir = None
    for _ in range(n_directions):
        if norm == "l2":
            d = rng.standard_normal(n)
            d /= np.linalg.norm(d) + 1e-30                # ||d||_2 = 1
        else:
            raise ValueError(f"unsupported norm: {norm}")
        t = _first_flip_along(net, x0, d, sigma0, t_max, tol)
        if t is not None and t < best:
            best, best_dir = t, d
    return best, best_dir