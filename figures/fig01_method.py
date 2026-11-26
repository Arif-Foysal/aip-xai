#!/usr/bin/env python
"""Figure 1 — method overview on a 2D ReLU MLP (self-contained schematic).

Trains a small ReLU MLP on `make_moons`, then for a fixed input x0 shows the
chamber tessellation, the AIP polygon, and the L2 escape-radius circle.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figures"))

from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier

import aip_core as core
from style import COLUMN_WIDTH, PALETTE, setup, save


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
    mask = (preds < 0) & (radii > 0.14)
    x0 = X[np.where(mask)[0][int(np.argmax(radii[mask]))]]
    r, _ = core.escape_radius(net, x0, norm="l2")
    print(f"  fig01: x0={np.round(x0, 3)}  r={r:.3f}")

    aip_poly = aip_polygon(net, x0, bbox=(-2.5, 2.5, -2.5, 2.5))

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH * 1.05, COLUMN_WIDTH * 1.05))
    grid_n = 300
    xs = np.linspace(-2.5, 2.5, grid_n)
    ys = np.linspace(-2.5, 2.5, grid_n)
    XX, YY = np.meshgrid(xs, ys)
    pts = np.stack([XX.ravel(), YY.ravel()], axis=1)
    ids = np.zeros(pts.shape[0], dtype=np.int64)
    for kk, p in enumerate(pts):
        flat = np.concatenate([m.astype(np.int8) for m in net.activation_pattern(np.atleast_1d(np.asarray(p, dtype=float)))])
        ids[kk] = int(np.dot(flat, np.power(3, np.arange(flat.size) % 40))) % 23
    ax.imshow(ids.reshape(XX.shape), extent=(xs[0], xs[-1], ys[0], ys[-1]),
              origin="lower", cmap="Set3", alpha=0.70, interpolation="nearest",
              aspect="equal")

    if len(aip_poly):
        ax.add_patch(Polygon(aip_poly, closed=True, facecolor=PALETTE["aip"],
                             alpha=0.25, edgecolor=PALETTE["aip"], linewidth=2.2,
                             linestyle="--", label=r"AIP $\mathcal{P}(x_0)$"))
    ax.add_patch(Circle(x0, r, fill=True, facecolor=PALETTE["radius"], alpha=0.18,
                        edgecolor=PALETTE["radius"], linewidth=2.2,
                        label=r"$r(x_0)$"))
    ax.plot(*x0, "o", color="black", markersize=8, zorder=10)
    ax.text(x0[0] + 0.12, x0[1] + 0.12, r"$x_0$", fontsize=9, zorder=10,
            fontweight="bold")

    x_face = nearest_face_point(net, x0)
    if x_face is not None:
        ax.annotate("", xy=x_face, xytext=x0,
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["radius"],
                                    lw=1.5, shrinkA=4, shrinkB=2))
        mid = 0.5 * (x0 + x_face)
        ax.text(mid[0] + 0.06, mid[1] - 0.18, r"$r(x_0)$",
                fontsize=8, color=PALETTE["radius"], fontweight="bold", zorder=10)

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