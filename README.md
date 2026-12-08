# A Geometric Framework for Measuring Feature-Ranking Stability of Local Explanation Methods in Shallow Neural Networks — Companion Code

This repository contains the source code for the manuscript **"A Geometric Framework for
Measuring Feature-Ranking Stability of Local Explanation Methods in Shallow Neural Networks"**
(under review, IEEE Access, submission Access-2026-51377).

The manuscript introduces the **Attribution Invariance Polytope (AIP)**: for every trained ReLU
network and every input, the framework computes

- an **attribution vector** — any method's output, plus the exact logit-gradient
  reference,
- the **AIP** — the closed-form cell of the activation-boundary arrangement on
  which *all* local linear models coincide,
- the **escape radius** `r(x0)` — the exact distance to the nearest activation
  boundary, from an O(W·n)-memory streaming Jacobian pass, and
- a certified **local Lipschitz constant** of the attribution on the AIP.

![Audit data flow: perturbations are scaled by the escape radius, tested for AIP containment, and the perturbed attribution is compared with the reference attribution to report ranking agreement.](docs/img/fig02_audit_flow.png)

The escape radius itself is computed in a single streaming pass: layer-wise
pre-activations and ReLU masks are propagated forward while the input Jacobian
is updated layer by layer, accumulating the minimum normalized boundary
distance without ever constructing the full polytope.

![Streaming escape-radius computation: the input Jacobian is updated layer by layer using the recorded ReLU masks, with O(W·n) memory.](docs/img/fig03_streaming_jacobian.png)

Perturbations confined to the AIP leave the network's local affine representation
unchanged, so any attribution variation observed inside it is attributable to the
explainer rather than to the model.

![The AIP and escape radius: the green dashed polygon is the attribution invariance polytope P(x0); the red circle of radius r(x0) is the largest ball around x0 guaranteed to remain inside it. Background shading shows the network's activation regions.](docs/img/fig01_method.png)

The paper's two central results, both reproduced
by this package:

1. **The certified reference is exact.** The streaming-gradient attribution is
   provably constant on the AIP; the audit recovers Jaccard@3 = 1.00 at every
   AIP-contained perturbation level, and the escape radius matches a brute-force
   boundary search in all 20 synthetic cases.

   ![E1 validation: streaming radius vs. an independent numerical oracle (left, identity with 5% band) and the distribution of the relative error (right, maximum 19.6%).](docs/img/fig04_e1_validation.png)

2. **Post-hoc explainers are not.** Under AIP-contained perturbations (the shaded
   band below), LIME and
   KernelSHAP change their top-3 features, and the paper's controls (Section IV-C)
   decompose the residual KernelSHAP instability into an estimator component —
   removable by disabling feature selection and raising the coalition budget — and
   a definition component, which no budget removes.

   ![E2 results: (a) mean Jaccard@3 vs. normalized perturbation radius on Adult — the streaming gradient holds 1.00 inside the AIP (shaded), post-hoc methods do not; (b) KernelSHAP's median relative error vs. the exact Shapley value decreases with coalition budget and then plateaus.](docs/img/fig06_e2_stability.png)

`verify.py` re-checks **177 manuscript claims** — every number in the paper is
asserted against the archived result files, with its manuscript location cited
in the output. 145 claims are encoded in `paper_values.json`; the remainder are
checked inline by `verify.py` against the same JSONs.


## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py            # full suite, then verify.py: expect "177/177 claims passed"
python verify.py             # re-check claims against existing results/*.json
```

Individual experiments can be run and verified separately, e.g.

```bash
python experiments/e1_synthetic_radius.py && python verify.py e1
python experiments/e3f_multiseed_e3c.py && python verify.py e3f_multiseed
python experiments/e3d_facet_magnitude.py && python verify.py e3d_facet
```

`python run_all.py --smoke` runs a minutes-fast reduced configuration for
checking the plumbing. Its reduced point counts do not meet the table
tolerances, so run the full suite for the numbers.


## Use as a library

The engine is `aip_core.py` — numpy-only, no framework lock-in. Drop it next to any trained sklearn MLP:

```python
from aip_core import ReLUMLP, escape_radius, aip_constraints
import numpy as np

net = ReLUMLP.from_sklearn(mlp)          # any MLPClassifier (or raw weights)
x0 = X_test[0]

r, info = escape_radius(net, x0, norm="l2")   # exact distance to the nearest
                                              # activation boundary
W, b, signs = aip_constraints(net, x0)        # the AIP as half-spaces:
                                              # P(x0) = {x : signs*(W x + b) >= 0}
```

Every point within `r(x0)` of `x0` provably keeps the same logit-gradient
attribution (Theorems 1–2); `aip_constraints` returns the polytope itself —
per-ReLU half-spaces with the active path in `signs` — for sampling certified
perturbations or checking containment (`np.all(signs * (W @ x + b) >= 0)`).

## Claim verification without a full rerun

The archived `results/*.json` produced by the paper's executed experimental runs ship with
the repository, so `python verify.py` alone re-checks all 177 claims in
seconds. Delete `results/` (or run the experiments) to regenerate everything
from scratch.

## Layout

```
aip_core.py              numpy-only engine: ReLUMLP, streaming Jacobian, AIP,
                         escape radius, Theorems 1-2 machinery
experiments/
  e1_synthetic_radius.py E1  radius vs. brute-force oracle (20 nets; Fig. 4)
  e2_adult_stability.py  E2  within-AIP stability + bootstrap CIs (Adult;
                             Fig. 5, Fig. 6(a))
  e2_smoothgrad_containment.py  SmoothGrad noise-containment diagnostic (E2)
  e3_mechanisms.py       E3a/b  KernelSHAP definition-vs-estimator controls
                         (Section IV-C; Fig. 6(b) budget data)
  adult_radii_full.py    escape radii for the full Adult test split
                         (Table 7 Adult column; sigma_bar = mean per-feature std)
  e3_replication.py      E3c  two-cohort protocol, 4 datasets (Table 8)
  e3b_budget_e3c.py      E3b' cross-dataset KernelSHAP budget sweep
  e3d_facet_magnitude.py E3d  polytope extent (t(u)), facet sampling,
                         magnitude-aware metrics, self-noise floors,
                         finite-difference facet check, sigmoid curvature
  e3e_logit_target_e3c.py E3e logit-target control (Table 5)
  e3e_prob_target_e3c.py E3e  matched probability-target baseline
  e3e_logit_utils.py     shared metrics/logit explainers for E3e
  e3f_multiseed_e3c.py   E3f  5-seed replication (Table 6)
  e3f_multiseed_grad.py  E3f extension: IG and SmoothGrad across seeds
  e3f_adult_103col.py    Adult 103-column sensitivity check (E3f)
  lime_selfnoise_500.py  LIME self-noise floor (500 resamples)
  misc_metrics.py        runtimes, memory, radius scale (Table 7),
                         coalition budgets
verify.py                claim checker: every assertion cites its manuscript location
paper_values.json        the encoded claims with expected values and tolerances
data/adult_model/        archived Adult MLP bundle (weights, X_test, y_test, radii)
data/artifacts/          archived models + per-test-point escape radii for all
                         four datasets (used by E3e/E3f and Tables 6-8)
data/raw/                the raw CSVs (byte-identical provenance, CHECKSUMS.md5;
                         Diabetes = Diabetes 130-US, 20,000-row fixed subsample)
figures/                 manuscript figure reproducers (figures/run_all.py)
provenance/              archived one-off verification scripts backing selected
                         manuscript claims (see provenance/README.md)
```

### Figure map

`python figures/run_all.py` regenerates the manuscript figures into
`../manuscript/figs/`, in compiled-PDF order (the figures embedded above are
regenerated by `fig01_method.py`, `fig14_audit_flow.py`,
`fig12_streaming_jacobian.py`, `fig02_e1.py`, and `fig03_e2.py`):

| Paper figure | Script | Content |
|---|---|---|
| Fig. 1 | `figures/fig01_method.py` | AIP, escape radius, and activation regions |
| Fig. 2 | `figures/fig14_audit_flow.py` | AIP-constrained audit data flow |
| Fig. 3 | `figures/fig12_streaming_jacobian.py` | Streaming escape-radius computation |
| Fig. 4 | `figures/fig02_e1.py` | E1: streaming vs. brute-force radius |
| Fig. 5 | `figures/fig09_ci_stability.py` | Bootstrap CIs of mean Jaccard@3 |
| Fig. 6 | `figures/fig03_e2.py` | E2 stability curves and KernelSHAP budget sweep |

The audit-flow vector graphic (`aip_audit.pdf`, also Fig. 2's companion asset)
is produced alongside these scripts. Two additional figure scripts,
`figures/fig13_aip_histograms.py` and `figures/fig11_cohort_design.py`,
generate diagnostics that are not part of the compiled manuscript's six
figures.

## Running the experiments

`run_all.py` executes, in dependency order: E1 → Table 7 Adult radii →
E3c replication → E3b' budget sweep → E3d → E3e logit target → E3e matched
probability baseline → E3f multi-seed → E3a/b mechanisms → E2 →
runtimes/budgets, then `verify.py`. Each experiment writes JSON to `results/`;
`verify.py` resolves every claim against those files and exits 0 only when all
pass.

## Citation

The manuscript is currently under review. If you use this code for your research,
please refer to the manuscript:

```bibtex
@unpublished{nayem2026geometric,
  title   = {A Geometric Framework for Measuring Feature-Ranking Stability of Local Explanation Methods in Shallow Neural Networks},
  author  = {Nayem, Md. Arif Faysal and Ahmmed, Suman and Ohidujjaman},
  note    = {Under review, IEEE Access (submission Access-2026-51377)},
  year    = {2026}
}
```
