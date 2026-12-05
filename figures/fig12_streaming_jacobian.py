#!/usr/bin/env python
"""Figure 12 — layerwise data flow of the streaming escape-radius pass, drawn
with TikZ and compiled to a standalone vector PDF.

Schematic mirrors Algorithm 1 (alg:streaming): pre-activations flow forward while the input
Jacobian is accumulated; a running minimum of |a_i|/||w_i|| yields r(x0).
The diagram is drawn for an arbitrary depth L (the `...` columns stand for any
intermediate layers). Runtimes come from results/misc_metrics.json.

Pipeline: this script writes manuscript/figs/fig12_streaming_jacobian.tex
(a `standalone` document), then compiles it with tectonic to
fig12_streaming_jacobian.pdf (and a 300-dpi PNG preview), which the
manuscript includes via \\includegraphics.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
from style import load_results

FIGS = REPO / "manuscript" / "figs"
TEX = FIGS / "fig12_streaming_jacobian.tex"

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
  el/.style={text centered, text=black!50, font=\Large},
]

  % ---- forward-pass row: pre-activations and ReLU masks ----
  \node[ibx] (X0) {$x_0$\\[0.5pt]{\scriptsize\itshape\color{black!55}input}};
  \node[ac, right=7mm of X0] (A1) {$(a^{(1)},D^{(1)})$\\[0.5pt]{\scriptsize\itshape\color{black!55}activations, ReLU masks}};
  \node[el,  right=4mm of A1] (EA) {$\cdots$};
  \node[ac,  right=8mm of EA] (AL) {$(a^{(L-1)},D^{(L-1)})$\\[0.5pt]{\scriptsize\itshape\color{black!55}hidden activations, ReLU masks}};
  \node[rd,  right=9mm of AL] (R) {$r(x_0)=\min_i|a_i|/\|w_i\|_*$\\[0.5pt]{\scriptsize\itshape\color{black!55}nearest AIP wall}};

  % ---- Jacobian-recurrence row ----
  \node[ibx, below=14mm of X0] (J0) {$J^{(1)}=W^{(1)}$\\[0.5pt]{\scriptsize\itshape\color{black!55}input Jacobian}};
  \node[jc,  right=7mm of J0] (J1) {$J^{(1)}$\\[0.5pt]{\scriptsize\itshape\color{black!55}layer-1 Jacobian}};
  \node[el,  right=4mm of J1] (EJ) {$\cdots$};
  \node[jc,  right=8mm of EJ] (JL) {$J^{(L-1)}$\\[0.5pt]{\scriptsize\itshape\color{black!55}last hidden-layer Jacobian}};
  \node[mn,  right=9mm of JL] (M) {$O(w_{\max}n)$\\[0.5pt]{\scriptsize\itshape\color{black!55}streaming memory}};

  % ---- row titles ----
  \node[anchor=south west, font=\scriptsize\itshape, text=black!70] at
      ([yshift=2.5mm]X0.north west)
      {1. Forward pass: pre-activations $a$ and ReLU masks $D$ at every layer};
  \node[anchor=north west, font=\scriptsize\itshape, text=black!70] at
      ([yshift=-4mm]J0.south west)
      {2. Jacobian recurrence: $J^{(\ell+1)}=W^{(\ell+1)}D^{(\ell)}J^{(\ell)}$ for {$\ell=1,\dots,L-1$}};

  % ---- solid arrows ----
  \draw[->, thick] (X0) -- (A1);
  \draw[->, thick] (A1) -- (EA);
  \draw[->, thick] (EA) -- (AL);
  \draw[->, thick] (AL) -- (R);
  \draw[->, thick] (J0) -- (J1);
  \draw[->, thick] (J1) -- (EJ);
  \draw[->, thick] (EJ) -- (JL);
  \draw[->, thick] (JL) -- (M);

  % ---- dashed data dependency: (a,D) feed the recurrence ----
  \draw[dashed, ->, thick, color=cAc] (A1.south) -- (J1.north);
  \draw[dashed, ->, thick, color=cAc] (AL.south) -- (JL.north);

  % ---- measured runtime caption (from results/misc_metrics.json) ----
  \node[anchor=north west, font=\scriptsize, text=black!55] at
      ([yshift=-10.5mm]J0.south west)
      {profiling run: streaming __DT__\,ms \;|\, autograd __AT__\,ms \;|\, peak working set
       __KB__\,kB \;|\, matches one autograd pass to __GM__};

\end{tikzpicture}
\end{document}
"""


def build_tex(misc: dict) -> str:
    return (
        _TEMPLATE
        .replace("__DT__", f"{misc['streaming_ms_med']:.3f}")
        .replace("__AT__", f"{misc['autograd_ms_med']:.3f}")
        .replace("__KB__", f"{misc['peak_mem_bytes'] / 1e3:.0f}")
        .replace("__GM__", f"{misc['grad_match_max_abs']:.1e}")
    )


def main():
    misc = load_results("misc_metrics.json")["runtime"]
    TEX.write_text(build_tex(misc), encoding="utf-8")
    subprocess.run(["tectonic", TEX.name], check=True, cwd=FIGS)
    png = FIGS / "fig12_streaming_jacobian.png"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile",
         str(FIGS / "fig12_streaming_jacobian.pdf"), str(png.with_suffix(""))],
        check=True)
    print("  saved -> manuscript/figs/fig12_streaming_jacobian.pdf/.png/.tex")


if __name__ == "__main__":
    main()