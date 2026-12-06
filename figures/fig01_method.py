#!/usr/bin/env python
"""Figure 1 — method overview on a 2D ReLU MLP (self-contained schematic).

Trains a small ReLU MLP on `make_moons`, then for a fixed input x0 shows the
chamber tessellation, the AIP polygon, and the L2 escape-radius circle.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figures"))

from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier

import aip_core as core
from style import COLUMN_WIDTH, PALETTE, setup, save

# Deeper accent colors for this figure only (style.PALETTE stays untouched
# so the method-comparison figures keep their assignments).
AIP_C = "#1b7837"    # deep green
RAD_C = "#b2182b"    # deep red


def aip_polygon(net, x0, bbox):
    W, b, signs = core.aip_constraints(net, x0)
    xmin, xmax, ymin, ymax = bbox
    poly = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
    for w_row, b_scalar, s in zip(W, b, signs):
        poly = clip_halfplane(poly, s * w_row, s * b_scalar)
        if len(poly) == 0:
            return poly
    return poly


def clip_halfplane(poly, w, b):
    if len(poly) == 0:
        return poly
    out = []
    n = len(poly)
    for i in range(n):
        a = poly[i]
        c = poly[(i + 1) % n]
        sa = w @ a + b
        sc = w @ c + b
        if sa >= 0:
            out.append(a)
            if sc < 0:
                t = sa / (sa - sc)
                out.append(a + t * (c - a))
        else:
            if sc >= 0:
                t = sa / (sa - sc)
                out.append(a + t * (c - a))
                out.append(c)
    return np.array(out) if out else np.empty((0, 2))


def nearest_face_point(net, x0):
    W, b, signs = core.aip_constraints(net, x0)
    best = (np.inf, None)
    for w_row, b_scalar, s in zip(W, b, signs):
        wn = np.linalg.norm(s * w_row)
        if wn > 1e-12:
            d = abs(s * (w_row @ x0 + b_scalar)) / wn
            if d < best[0]:
                best = (d, x0 - d * (s * w_row) / wn)
    return best[1]


def main():
    setup()
    X, y = make_moons(n_samples=400, noise=0.18, random_state=0)
    X = (X - X.mean(0)) / X.std(0)
    mlp = MLPClassifier(hidden_layer_sizes=(4, 3), activation="relu",
                        random_state=1, max_iter=4000, alpha=1e-3)
    mlp.fit(X, y)
    net = core.ReLUMLP.from_sklearn(mlp)

    radii, preds = [], []
    for p in X:
        preds.append(net.forward(p).item())
        radii.append(core.escape_radius(net, p, norm="l2")[0])
    radii, preds = np.array(radii), np.array(preds)
    mask = (preds < 0) & (radii > 0.35)
    cand = np.where(mask)[0]
    # Among eligible candidates, prefer a point slightly above the axis
    # midline: restrict to y in [-0.1, 0.4], then take the largest radius so
    # the circle spans toward the left AIP boundary.
    band = cand[(X[cand, 1] > -0.1) & (X[cand, 1] < 0.4)]
    # Keep only candidates whose nearest AIP face is on the LEFT, so the
    # radius circle visually touches the polygon's left boundary.
    def _nearest_is_left(p):
        W, b, signs = core.aip_constraints(net, p)
        best_d, best_nx = np.inf, 0.0
        for w_row, b_scalar, s in zip(W, b, signs):
            wn = np.linalg.norm(s * w_row)
            if wn > 1e-12:
                d = abs(s * (w_row @ p + b_scalar)) / wn
                if d < best_d:
                    best_d = d
                    best_nx = (s * w_row / wn)[0]
        return best_nx > 0.7  # face lies opposite the normal, i.e. to the LEFT
    left = np.array([c for c in band if _nearest_is_left(X[c])], dtype=int)
    if len(left):
        band = left
    if len(band):
        cand = band
    x0 = X[cand[int(np.argmax(radii[cand]))]]
    r, _ = core.escape_radius(net, x0, norm="l2")
    print(f"  fig01: x0={np.round(x0, 3)}  r={r:.3f}")

    aip_poly = aip_polygon(net, x0, bbox=(-2.5, 2.5, -2.5, 2.5))

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH * 1.05, COLUMN_WIDTH * 1.05))
    grid_n = 1400
    xs = np.linspace(-2.5, 2.5, grid_n)
    ys = np.linspace(-2.5, 2.5, grid_n)
    XX, YY = np.meshgrid(xs, ys)
    # Editorial pastel-wash palette: each hue is mixed 45% toward white for an
    # airy, Nature-style field, while the AIP/radius accents stay deep and
    # saturated on top. Adjacent chambers separate cleanly; grayscale-safe.
    # Blues-only palette with widely spaced lightness steps: a small set of
    # clearly separable blue shades (near-white ice to deep slate) cycled so
    # adjacent chambers always differ by a visible lightness jump.
    base_colors = [
        "#1F4E79",  # deepest navy-slate
        "#D6E6F4",  # near-white ice
        "#6FA8DC",  # mid sky blue
        "#0B2E4F",  # deep navy
        "#9DC3E6",  # light powder
        "#3D77B0",  # medium steel
        "#EAF3FB",  # palest glacial
        "#2E6DA4",  # strong azure-slate
        "#B9D7EE",  # pale cornflower
        "#5B93C7",  # clear mid blue
        "#16385C",  # dark prussian
        "#7FB2E0",  # soft bright sky
    ]

    def _wash(hex_color, f=0.10):
        r, g, b = matplotlib.colors.to_rgb(hex_color)
        return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)

    chamber_cmap = matplotlib.colors.ListedColormap([_wash(c) for c in base_colors])

    # Vectorized chamber-id field: evaluate activation patterns for all grid
    # points at once, then hash each pattern to a chamber id.
    pts = np.stack([XX.ravel(), YY.ravel()], axis=0)  # (2, N)
    h_layer = pts
    ids = np.zeros(pts.shape[1], dtype=np.int64)
    powers = np.power(3, np.arange(net.n_relus) % 40)
    col = 0
    for ell in range(net.n_layers - 1):
        a = net.weights[ell] @ h_layer + net.biases[ell][:, None]
        mask = a > 0.0
        for j in range(mask.shape[0]):
            ids += mask[j].astype(np.int64) * powers[col]
            col += 1
        h_layer = np.where(mask, a, 0.0)
    ids %= 23
    ids = ids.reshape(XX.shape)
    ax.imshow(ids.reshape(XX.shape), extent=(xs[0], xs[-1], ys[0], ys[-1]),
              origin="lower", cmap=chamber_cmap, alpha=1.0, interpolation="nearest",
              aspect="equal")

    if len(aip_poly):
        ax.add_patch(Polygon(aip_poly, closed=True,
                             facecolor=(*matplotlib.colors.to_rgb(AIP_C), 0.13),
                             edgecolor=AIP_C, linewidth=2.2,
                             linestyle="--", label=r"AIP $\mathcal{P}(x_0)$"))
    ax.add_patch(Circle(x0, r, fill=True,
                        facecolor=(*matplotlib.colors.to_rgb(RAD_C), 0.15),
                        edgecolor=RAD_C, linewidth=2.2,
                        label=r"$r(x_0)$"))
    ax.plot(*x0, "o", color="black", markersize=8, zorder=10)
    ax.text(x0[0] + 0.12, x0[1] + 0.12, r"$x_0$", fontsize=9, zorder=10,
            fontweight="bold")

    x_face = nearest_face_point(net, x0)
    if x_face is not None:
        ax.annotate("", xy=x_face, xytext=x0,
                    arrowprops=dict(arrowstyle="-|>", color=RAD_C,
                                    lw=1.5, shrinkA=4, shrinkB=2))
        mid = 0.5 * (x0 + x_face)
        ax.text(mid[0] + 0.22, mid[1] - 0.20, r"$r(x_0)$",
                fontsize=8, color=RAD_C, fontweight="bold", zorder=10,
                ha="center", va="top")

    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_xlabel(r"$x^{(1)}$")
    ax.set_ylabel(r"$x^{(2)}$")
    ax.legend(loc="upper left", fontsize=7, frameon=True, framealpha=0.92,
              edgecolor="#444", borderpad=0.4)
    ax.set_aspect("equal")
    fig.tight_layout(pad=0.3)
    save(fig, "fig01_method")


if __name__ == "__main__":
    main()