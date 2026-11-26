#!/usr/bin/env python
"""Audit-flow figure (paper Fig. 3, fig:audit) — AIP-constrained attribution audit (Algorithm 2, alg:audit),
drawn with TikZ and compiled to a standalone vector PDF.

Schematic mirrors Algorithm 2 (alg:audit): (1) the AIP P(x0) is defined by its
N half-space constraints and the escape radius r(x0) is computed by the
streaming pass, then the reference attribution A(x0) is evaluated;
(2) perturbations are sampled at levels eta along unit directions u, scaled to
eta * r(x0), with per-point containment in P(x0) verified; (3) the ranking
metric Jaccard@3 reports agreement with A(x0). A small geometric inset shows
the eta semantics (eta <= 0.9 contained in the AIP-contained ball; eta = 2 may
exit P(x0)). The measured E2 configuration comes from
results/e2_adult_stability.json.

Pipeline: this script writes manuscript/figs/fig14_audit_flow.tex
(a `standalone` document), then compiles it with tectonic to
fig14_audit_flow.pdf (and a 300-dpi PNG preview), which the manuscript
includes via \\includegraphics.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
from style import load_results

FIGS = ROOT.parent / "manuscript" / "figs"
TEX = FIGS / "fig14_audit_flow.tex"

_TEMPLATE = r"""\documentclass[tikz,border=3pt]{standalone}
\usetikzlibrary{positioning}
\definecolor{cInFill}{HTML}{C6DEF5}
\definecolor{cIn}{HTML}{1C6FB0}
\definecolor{cAcFill}{HTML}{BFE1C2}
\definecolor{cAc}{HTML}{2B8550}
\definecolor{cRdFill}{HTML}{F4C6C1}
\definecolor{cRd}{HTML}{B83A2D}
\definecolor{cJcFill}{HTML}{C0E4CE}
\definecolor{cJc}{HTML}{2F9A5B}
\definecolor{cMnFill}{HTML}{FBE4AF}
\definecolor{cMn}{HTML}{CF9A2A}
\def\subl#1{{\scriptsize\itshape\color{black!55}#1}}
\begin{document}
\begin{tikzpicture}[
  font=\footnotesize,
  n/.style={draw, line width=1.1pt, rounded corners=1.5pt, inner sep=2.5pt,
            text centered, align=center, text=black},
  ibx/.style={n, fill=cInFill, draw=cIn},
  ac/.style={n, fill=cAcFill, draw=cAc},
  rd/.style={n, fill=cRdFill, draw=cRd},
  jc/.style={n, fill=cJcFill, draw=cJc},
  mn/.style={n, fill=cMnFill, draw=cMn},
  lbl/.style={font=\scriptsize\itshape, color=black!55},
  inset/.style={draw=cIn, dashed, line width=0.9pt, rounded corners=2pt,
                inner sep=4pt},
]

  % ====================== 1. Audit setup ======================
  \node[ibx] (X0) {$x_0$\\[0.5pt]{\subl{input}}};
  \node[ac,  right=7mm of X0] (P)
        {$\mathcal{P}(x_0)$\\[0.5pt]{\subl{$N$ half-space constraints, Def. 1}}};
  \node[rd,  right=7mm of P] (R)
        {$r(x_0)=\min_i |a_i|/\|w_i\|$\\[0.5pt]{\subl{escape radius, Alg. 1}}};
  \node[jc,  right=9mm of R] (A0)
        {$A(x_0)$\\[0.5pt]{\subl{reference attribution}}};

  % ====================== 2. Perturbation loop ======================
  \node[mn,  below=14mm of X0] (ETA)
        {$\eta\in\{0.1,\,0.5,\,0.9,\,2,\,5\}$\\[0.5pt]{\subl{perturbation levels}}};
  \node[ibx, right=7mm of ETA] (U)
        {$u \in S^{n-1}$\\[0.5pt]{\subl{unit directions}}};
  \node[ibx, right=7mm of U] (X)
        {$x = x_0 + \eta\, r(x_0)\, u$\\[0.5pt]{\subl{scaled perturbation}}};
  \node[jc,  right=7mm of X] (CK)
        {verify $x \in \mathcal{P}(x_0)$\\[0.5pt]{\subl{containment, Def. 1}}};
  \node[jc,  right=9mm of CK] (AX)
        {$A(x)$\\[0.5pt]{\subl{evaluate explainer}}};

  % ====================== 3. Evaluation ======================
  \node[inset, below=16mm of ETA] (INS) {%
    \begin{tikzpicture}[font=\scriptsize]
      \coordinate (x0) at (0,0);
      \coordinate (wall) at (-1.62,-0.72);
      \coordinate (pin) at (1.0,-0.70);
      \coordinate (pout) at (2.15,0.55);
      \fill[cAcFill, opacity=0.30]
            (-2.0,-0.8) -- (0.1,-1.5) -- (1.9,-0.6) -- (2.2,0.8)
            -- (0.3,1.6) -- (-1.8,1.1) -- cycle;
      \draw[cAc, line width=1.0pt]
            (-2.0,-0.8) -- (0.1,-1.5) -- (1.9,-0.6) -- (2.2,0.8)
            -- (0.3,1.6) -- (-1.8,1.1) -- cycle;
      \draw[cIn, dashed, line width=0.9pt] (0,0) circle (1.44);
      \draw[cRd, dashed, line width=0.9pt] (x0) -- (wall);
      \node[lbl, above right=1.5mm and -10pt of x0] {$\mathcal{P}(x_0)$};
      \node[lbl, anchor=north, text width=2.4cm, align=center]
            at (0,-1.98) {$B(x_0, 0.9\,r)$};
      \node[lbl, below left=1mm and -2mm of wall] {$r(x_0)$};
      \fill[cAc] (x0) circle (1.3pt);
      \fill[cAc] (pin) circle (1.4pt);
      \draw[cAc, line width=0.9pt] (pin) -- (x0);
      \node[lbl, right=3pt of pin] {$\eta{=}0.9$: $x{\in}\mathcal{P}$};
      \draw[cRd, dashed, line width=0.9pt] (x0) -- (pout);
      \fill[cRd] (pout) circle (1.6pt);
      \draw[cRd, thick] (2.10,0.50) -- (2.20,0.60) (2.20,0.50) -- (2.10,0.60);
      \node[lbl, right=3pt of pout] {$\eta{=}2$: $x{\notin}\mathcal{P}$};
    \end{tikzpicture}};
  \node[mn, below=16mm of X] (J)
        {$J_3=\frac{|T_3(A(x_0))\cap T_3(A(x))|}{|T_3(A(x_0))\cup T_3(A(x))|}$
         \\[0.5pt]{\subl{ranking agreement}}};
  \node[mn, right=7mm of J] (REP)
        {mean Jaccard@3\\ per level\\[0.5pt]{\subl{report}}};

  % ---- row titles ----
  \node[anchor=south west, font=\scriptsize\itshape, text=black!70] at
      ([yshift=2.5mm]X0.north west)
      {1. Audit setup: AIP constraints, escape radius, reference attribution};
  \node[anchor=south west, font=\scriptsize\itshape, text=black!70] at
      ([yshift=2.5mm]ETA.north west)
      {2. Perturbation loop: scaled directions with per-point containment verification};
  \node[anchor=south west, font=\scriptsize\itshape, text=black!70] at
      ([yshift=2.5mm]INS.north west)
      {3. Evaluation: geometric scale and the ranking metric};

  % ---- solid data-flow arrows ----
  \draw[->, thick] (X0) -- (P);
  \draw[->, thick] (P)  -- (R);
  \draw[->, thick] (R)  -- (A0);
  \draw[->, thick] (ETA) -- (U);
  \draw[->, thick] (U)  -- (X);
  \draw[->, thick] (X)  -- (CK);
  \draw[->, thick] (CK) -- (AX);
  \draw[->, thick] (J)  -- (REP);

  % ---- dashed data dependencies: scale and constraints feed the loop ----
  \draw[dashed, ->, thick, color=cRd] (R.south)  -- (X.north);
  \draw[dashed, ->, thick, color=cAc] (P.south)  -- (CK.north);
  % ---- dashed: evaluated attribution feeds the metric ----
  \draw[dashed, ->, thick, color=cJc] (AX.south) -- (J.north);
  % ---- dashed: unconstrained levels map onto the geometric inset ----
  \draw[dashed, ->, thick, color=cRd] (CK.south east) to[out=240,in=90] (INS.north east);

  % ---- measured E2 configuration caption ----
  \node[anchor=north west, font=\scriptsize, text=black!55] at
      ([yshift=-10.5mm]J.south west)
      {Adult audit (E2): $N=__NP__$ points \;|\, $__KD__$ directions/point/level
       \;|\, $\eta\in\{__EF__\}$};

\end{tikzpicture}
\end{document}
"""


def build_tex(e2: dict) -> str:
    cfg = e2["config"]
    ef = ", ".join(f"{e:g}" for e in cfg["epsilon_fracs"])
    return (
        _TEMPLATE
        .replace("__NP__", str(cfg["n_points"]))
        .replace("__KD__", str(cfg["k_dirs"]))
        .replace("__EF__", ef)
    )


def main():
    e2 = load_results("e2_adult_stability.json")
    TEX.write_text(build_tex(e2), encoding="utf-8")
    subprocess.run(["tectonic", TEX.name], check=True, cwd=FIGS)
    png = FIGS / "fig14_audit_flow.png"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile",
         str(FIGS / "fig14_audit_flow.pdf"), str(png.with_suffix(""))],
        check=True)
    print("  saved -> manuscript/figs/fig14_audit_flow.pdf/.png/.tex")


if __name__ == "__main__":
    main()