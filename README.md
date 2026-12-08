# A Geometric Framework for Measuring Feature-Ranking Stability of Local Explanation Methods in Shallow Neural Networks: Companion Code

This repository contains the source code for the manuscript **"A Geometric Framework for
Measuring Feature-Ranking Stability of Local Explanation Methods in Shallow Neural Networks"**
(under review, IEEE Access, submission Access-2026-51377).

## Motivation

Local explanation methods such as LIME, KernelSHAP, Integrated Gradients, and
SmoothGrad attach an importance score to every input feature of a trained model.
These scores are expected to be reproducible: a trivially small perturbation of the
input should not reorder the features that the method reports as most important.
In practice, feature rankings often change substantially under such perturbations,
even when the model's prediction remains unchanged.

When a ranking changes, two distinct causes are possible. The model's local
behavior may have changed: the perturbed input crossed a boundary at which a
neuron's activation switches, so the network computes a different local function.
Alternatively, the explanation method itself may have varied its output through
internal randomness, sampling choices, or reference data, while the model remained
unchanged. Most existing stability evaluations perturb inputs without controlling
whether the model's local behavior has changed, and therefore cannot distinguish
these two causes.

This repository implements the framework proposed in the manuscript, which
separates them by construction.

## The Attribution Invariance Polytope

A ReLU network partitions its input space into polyhedral regions. Within any one
region, every neuron's activation state is fixed, and the network provably computes
a single fixed affine function. The framework designates the region surrounding the
point under explanation as the **Attribution Invariance Polytope (AIP)**, and the
distance from that point to the nearest region boundary as the **escape radius**
`r(x0)`.

<p align="center">
  <img src="docs/img/fig01_method.png" alt="Figure 1. The attribution invariance polytope P(x0) (green dashed polygon) and the escape radius r(x0) (red circle), the largest ball centered at x0 that is guaranteed to remain inside the polytope. Background shading indicates the network's activation regions." width="520">
</p>
<p align="center"><em>Figure 1. The attribution invariance polytope and the escape radius.</em></p>

The AIP supplies the audit's control condition. Any perturbation that remains
inside the circle of radius `r(x0)` is guaranteed not to alter the model's local
behavior: the network computes the same affine function at every such point.
Consequently, if an explanation method changes its feature ranking under a
perturbation that provably cannot change the model, that variation is attributable
to the method rather than to the model. This single geometric property converts
explanation stability from a confounded observation into a controlled measurement.

## Audit procedure

For each input under audit, the framework computes the escape radius exactly and
then perturbs the input along random directions scaled to fractions of that
radius. Each perturbed point is tested for containment in the AIP, and each
explanation method's feature ranking at the perturbed point is compared with its
ranking at the original point; agreement is quantified by the Jaccard overlap of
the top-3 features.

<p align="center">
  <img src="docs/img/fig02_audit_flow.png" alt="Figure 2. Data flow of the AIP-constrained audit: perturbations are scaled by the escape radius, tested for AIP containment, and the perturbed attribution is compared with the reference attribution to report agreement." width="420">
</p>
<p align="center"><em>Figure 2. Data flow of the AIP-constrained audit.</em></p>

The escape radius is computed in a single streaming pass over the network:
pre-activations and ReLU masks are propagated forward while the input Jacobian is
updated layer by layer, accumulating the minimum normalized boundary distance
without constructing the full polytope. Because the model's gradient is provably
constant inside the AIP, it serves as an exact reference against which the
stability of sampling-based methods can be measured.

<p align="center">
  <img src="docs/img/fig03_streaming_jacobian.png" alt="Figure 3. Streaming escape-radius computation: the input Jacobian is updated layer by layer using the recorded ReLU masks, requiring O(W·n) memory." width="640">
</p>
<p align="center"><em>Figure 3. Streaming computation of the escape radius.</em></p>

## Empirical findings

**The certified reference is exact.** The gradient-based audit recovers identical
rankings (Jaccard@3 = 1.00) at every perturbation level inside the AIP, and the
computed escape radius matches an independent brute-force boundary search in all
20 synthetic test cases.

<p align="center">
  <img src="docs/img/fig04_e1_validation.png" alt="Figure 4. Validation of the streaming radius against an independent numerical oracle: left, streaming radius versus oracle with the identity line and a 5 percent band; right, distribution of the relative error, with maximum 19.6 percent." width="640">
</p>
<p align="center"><em>Figure 4. Validation of the streaming escape radius against an independent oracle.</em></p>

**Sampling-based explainers are not exact, and the framework identifies why.**
Under perturbations that provably cannot change the model, LIME and KernelSHAP
nonetheless change their top-3 features (shaded band in Figure 6(a)). The
framework's controls trace this instability to identifiable sources: confining
LIME's sampling region to the AIP largely removes it, whereas KernelSHAP's
residual instability decomposes into an estimator component, which is removed by
disabling feature selection and raising the sampling budget, and a definition
component, which no budget removes.

<p align="center">
  <img src="docs/img/fig06_e2_stability.png" alt="Figure 6. Left: mean Jaccard@3 versus normalized perturbation radius on Adult; the streaming gradient holds 1.00 inside the AIP (shaded band) while post-hoc methods do not. Right: KernelSHAP's median relative error with respect to the exact Shapley value decreases with coalition budget and then plateaus." width="640">
</p>
<p align="center"><em>Figure 6. Stability under AIP-contained perturbations and the KernelSHAP budget sweep.</em></p>

Every number supporting these statements is machine-checked: `verify.py` re-derives
**177 claims** from the archived result files, citing the manuscript location of
each claim in its output.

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

The smoke configuration uses reduced point counts that do not meet the
manuscript's table tolerances; the full suite should be used for the reported
numbers. The archived results in `results/` were produced by the manuscript's
executed runs, so `python verify.py` alone suffices to confirm every claim
without rerunning any experiment.

## Use as a library

The engine, `aip_core.py`, is numpy-only and independent of any deep-learning
framework. It operates on any trained scikit-learn MLP:

```python
from aip_core import ReLUMLP, escape_radius, aip_constraints

net = ReLUMLP.from_sklearn(mlp)          # any MLPClassifier (or raw weights)
x0 = X_test[0]

r, info = escape_radius(net, x0, norm="l2")   # exact distance to the nearest
                                              # activation boundary
W, b, signs = aip_constraints(net, x0)        # the AIP as half-spaces:
                                              # P(x0) = {x : signs*(W x + b) >= 0}
```

Every point within `r(x0)` of `x0` provably retains the same logit-gradient
attribution (Theorems 1–2 in the manuscript); `aip_constraints` returns the
polytope itself, for sampling certified perturbations or checking containment
(`np.all(signs * (W @ x + b) >= 0)`).

## Repository contents

| Path | Description |
|---|---|
| `aip_core.py` | Engine: network wrapper, streaming Jacobian, AIP half-spaces, exact escape radius |
| `experiments/` | One script per experiment; each writes a JSON to `results/` (see table below) |
| `verify.py` | Claim checker: 177 assertions, each citing its manuscript location |
| `paper_values.json` | The 145 encoded claims with expected values and tolerances |
| `results/` | Archived outputs of the manuscript's executed runs |
| `data/` | Archived trained models, per-input escape radii, and raw CSVs with checksums |
| `figures/` | Scripts that regenerate all manuscript figures |
| `provenance/` | Archived verification scripts backing selected claims |

### Experiments

| Script | Experiment | Purpose |
|---|---|---|
| `e1_synthetic_radius.py` | E1 | Escape radius versus brute-force oracle, 20 networks (Fig. 4) |
| `e2_adult_stability.py` | E2 | Stability under AIP-contained perturbations with bootstrap CIs (Figs. 5–6) |
| `e2_smoothgrad_containment.py` | E2 | SmoothGrad noise-containment diagnostic |
| `e3_mechanisms.py` | E3a/b | KernelSHAP definition-versus-estimator controls (Section IV-C) |
| `e3_replication.py` | E3c | Two-cohort comparison across four datasets (Table 8) |
| `e3b_budget_e3c.py` | E3b′ | Cross-dataset KernelSHAP budget sweep |
| `e3d_facet_magnitude.py` | E3d | Polytope extent, magnitude-aware metrics, self-noise floors |
| `e3e_logit_target_e3c.py` | E3e | Logit-target control (Table 5) |
| `e3e_prob_target_e3c.py` | E3e | Matched probability-target baseline |
| `e3f_multiseed_e3c.py` | E3f | Replication across five retrained models (Table 6) |
| `e3f_multiseed_grad.py` | E3f | Gradient-family replication across seeds |
| `e3f_adult_103col.py` | E3f | Adult feature-count sensitivity check |
| `lime_selfnoise_500.py` | E2 support | LIME self-noise floor, 500 resamples |
| `adult_radii_full.py` | E1 support | Escape radii for the full Adult test split (Table 7) |
| `misc_metrics.py` | Supporting | Runtimes, memory, radius scale, coalition budgets |

Supporting modules: `experiments/common.py` (shared explainers and metrics) and
`experiments/e3e_logit_utils.py` (shared E3e utilities). The `figures/` directory
additionally contains `fig13_aip_histograms.py` and `fig11_cohort_design.py`,
which produce diagnostic plots that are not part of the manuscript's six figures.
Running `python figures/run_all.py` regenerates all six manuscript figures.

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
