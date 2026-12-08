# Measuring How Reliable Feature Explanations Really Are — Companion Code

This repository contains the source code for the manuscript **"A Geometric Framework for
Measuring Feature-Ranking Stability of Local Explanation Methods in Shallow Neural Networks"**
(under review, IEEE Access, submission Access-2026-51377).

## Why this code exists

When a machine-learning model predicts, say, whether a loan application should be
approved, explanation tools such as LIME, KernelSHAP, Integrated Gradients, and
SmoothGrad attach an importance score to every input feature: income mattered this
much, age mattered that much. A natural expectation is that these scores should be
reproducible. If the application is perturbed trivially — a rounding difference in
one field — the explanation should not suddenly name different top features.

Yet they often do. And when a ranking changes, two very different things could be
happening:

1. the **model** changed its behavior — the input crossed a boundary where a neuron
   switches on or off, so the model genuinely computes something different; or
2. the **explanation tool** changed its output — due to its internal randomness,
   sampling choices, or reference data, even though the model did not change at all.

Most existing evaluations cannot tell these two cases apart, because they perturb
inputs without controlling whether the model's local behavior changed. This
repository implements a framework that can.

## The idea in one picture

A ReLU neural network divides its input space into regions. Within any one region,
every neuron's on/off pattern is fixed, and the network provably computes one fixed
linear function. The framework calls the region around the point being explained
the **Attribution Invariance Polytope (AIP)**, and the distance from that point to
the nearest region boundary the **escape radius**.

![The AIP and escape radius: the green dashed polygon is the attribution invariance polytope P(x0); the red circle of radius r(x0) is the largest ball around x0 guaranteed to remain inside it. Background shading shows the network's activation regions.](docs/img/fig01_method.png)

The AIP gives the audit its control condition. Any perturbation that stays inside
the red circle is *guaranteed* not to change the model's local behavior — the
model provably computes the same linear function at every such point. So if an
explanation method still changes its feature ranking under those provably harmless
perturbations, that variation belongs to the **method**, not the model. That single
geometric fact turns explanation stability from a confounded observation into a
controlled measurement.

## How the audit works

For each input to be explained, the framework computes the escape radius exactly —
in one streaming pass over the network that never builds the full polytope — then
perturbs the input along random directions scaled to fractions of that radius,
checks that each perturbed point stays inside the AIP, and compares each
explanation method's feature ranking at the perturbed point against its ranking at
the original point. Agreement is reported with the Jaccard overlap of the top-3
features.

![Audit data flow: perturbations are scaled by the escape radius, tested for AIP containment, and the perturbed attribution is compared with the reference attribution to report ranking agreement.](docs/img/fig02_audit_flow.png)

![Streaming escape-radius computation: the input Jacobian is updated layer by layer using the recorded ReLU masks, with O(W·n) memory.](docs/img/fig03_streaming_jacobian.png)

Because the model's gradient is provably constant inside the AIP, it serves as a
built-in reference: an explainer whose output should be stable can be measured
against it.

## What the experiments show

**1. The reference is exact.** The gradient-based audit recovers identical rankings
(Jaccard@3 = 1.00) at every perturbation level inside the AIP, and the computed
escape radius matches an independent brute-force boundary search in all 20
synthetic test cases.

![E1 validation: streaming radius vs. an independent numerical oracle (left, identity with 5% band) and the distribution of the relative error (right, maximum 19.6%).](docs/img/fig04_e1_validation.png)

**2. Sampling-based explainers are not — and the framework says why.** Under
perturbations that provably cannot change the model, LIME and KernelSHAP still
change their top-3 features (shaded band in panel (a) below). The framework's
controls then trace this instability to identifiable sources: confining LIME's
sampling region to the AIP largely repairs it, while KernelSHAP's residual
instability decomposes into an estimator part — removed by disabling its feature
selection and raising its sampling budget — and a definition part that no budget
removes.

![E2 results: (a) mean Jaccard@3 vs. normalized perturbation radius on Adult — the streaming gradient holds 1.00 inside the AIP (shaded), post-hoc methods do not; (b) KernelSHAP's median relative error vs. the exact Shapley value decreases with coalition budget and then plateaus.](docs/img/fig06_e2_stability.png)

Every number behind these statements is machine-checked: `verify.py` re-derives
**177 claims** from the archived result files and cites the manuscript location of
each one in its output.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python verify.py             # seconds: re-check all 177 claims against the
                             # archived results shipped in this repository
python run_all.py            # hours: rerun every experiment from scratch,
                             # then verify; expect "177/177 claims passed"
python run_all.py --smoke    # minutes: reduced pipeline to check the plumbing
```

Individual experiments can be run and verified separately:

```bash
python experiments/e1_synthetic_radius.py && python verify.py e1
python experiments/e3f_multiseed_e3c.py && python verify.py e3f_multiseed
python experiments/e3d_facet_magnitude.py && python verify.py e3d_facet
```

The smoke configuration uses reduced point counts that do not meet the paper's
table tolerances; run the full suite for publishable numbers. The archived
results in `results/` were produced by the paper's executed runs, so
`python verify.py` alone is enough to confirm every claim without rerunning
anything.

## Use as a library

The engine is `aip_core.py` — numpy-only, no framework lock-in. Drop it next to
any trained scikit-learn MLP:

```python
from aip_core import ReLUMLP, escape_radius, aip_constraints

net = ReLUMLP.from_sklearn(mlp)          # any MLPClassifier (or raw weights)
x0 = X_test[0]

r, info = escape_radius(net, x0, norm="l2")   # exact distance to the nearest
                                              # activation boundary
W, b, signs = aip_constraints(net, x0)        # the AIP as half-spaces:
                                              # P(x0) = {x : signs*(W x + b) >= 0}
```

Every point within `r(x0)` of `x0` provably keeps the same logit-gradient
attribution (Theorems 1–2 in the manuscript); `aip_constraints` returns the
polytope itself, for sampling certified perturbations or checking containment
(`np.all(signs * (W @ x + b) >= 0)`).

## What is in this repository

| Path | What it is |
|---|---|
| `aip_core.py` | The engine: network wrapper, streaming Jacobian, AIP half-spaces, exact escape radius |
| `experiments/` | One script per experiment; each writes a JSON to `results/` (details below) |
| `verify.py` | The claim checker: 177 assertions, each citing its manuscript location |
| `paper_values.json` | The 145 encoded claims with expected values and tolerances |
| `results/` | Archived outputs of the paper's executed runs |
| `data/` | Archived trained models, per-input escape radii, and the raw CSVs with checksums |
| `figures/` | Scripts that regenerate every manuscript figure |
| `provenance/` | Archived one-off verification scripts backing selected claims |

### The experiments

| Script | Experiment | What it establishes |
|---|---|---|
| `e1_synthetic_radius.py` | E1 | Escape radius vs. brute-force oracle, 20 networks (Fig. 4) |
| `e2_adult_stability.py` | E2 | Stability under AIP-contained perturbations with bootstrap CIs (Figs. 5–6) |
| `e2_smoothgrad_containment.py` | E2 | SmoothGrad noise-containment diagnostic |
| `e3_mechanisms.py` | E3a/b | KernelSHAP definition-vs-estimator controls (Section IV-C) |
| `e3_replication.py` | E3c | Two-cohort comparison across 4 datasets (Table 8) |
| `e3b_budget_e3c.py` | E3b′ | Cross-dataset KernelSHAP budget sweep |
| `e3d_facet_magnitude.py` | E3d | Polytope extent, magnitude-aware metrics, self-noise floors |
| `e3e_logit_target_e3c.py` | E3e | Logit-target control (Table 5) |
| `e3e_prob_target_e3c.py` | E3e | Matched probability-target baseline |
| `e3f_multiseed_e3c.py` | E3f | Replication across 5 retrained models (Table 6) |
| `e3f_multiseed_grad.py` | E3f | Gradient-family replication across seeds |
| `e3f_adult_103col.py` | E3f | Adult feature-count sensitivity check |
| `lime_selfnoise_500.py` | — | LIME self-noise floor, 500 resamples |
| `adult_radii_full.py` | — | Escape radii for the full Adult test split (Table 7) |
| `misc_metrics.py` | — | Runtimes, memory, radius scale, coalition budgets |

Supporting modules: `experiments/common.py` (shared explainers and metrics),
`experiments/e3e_logit_utils.py` (shared E3e utilities).

### Figures

`python figures/run_all.py` regenerates all six manuscript figures into
`../manuscript/figs/`:

| Paper figure | Script | Content |
|---|---|---|
| Fig. 1 | `figures/fig01_method.py` | AIP, escape radius, and activation regions |
| Fig. 2 | `figures/fig14_audit_flow.py` | Audit data flow |
| Fig. 3 | `figures/fig12_streaming_jacobian.py` | Streaming escape-radius computation |
| Fig. 4 | `figures/fig02_e1.py` | Streaming vs. brute-force radius |
| Fig. 5 | `figures/fig09_ci_stability.py` | Bootstrap confidence intervals |
| Fig. 6 | `figures/fig03_e2.py` | Stability curves and KernelSHAP budget sweep |

Two further scripts, `figures/fig13_aip_histograms.py` and
`figures/fig11_cohort_design.py`, produce diagnostic plots that are not part of
the manuscript's six figures.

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
