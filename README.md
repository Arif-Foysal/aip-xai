# Attribute Invariance Polytope (AIP) - A Benchmark for Analyzing Local Explanation Stability Under Perturbations Where the Logit-Gradient is Constant

This repository contains the source code for the IEEE Access manuscript **"A Geometric Framework for
Measuring Feature-Ranking Stability of Local Explanation Methods in Shallow Neural Networks"**

For every trained ReLU network and every input, the method computes

- an **attribution vector** — any method's output, plus the exact logit-gradient
  reference,
- the **Attribution Invariance Polytope (AIP)** — the closed-form cell of the
  activation-boundary arrangement on which *all* local linear models coincide,
- the **escape radius** `r(x0)` — the exact distance to the nearest explanation
  change, from an O(W·n)-memory streaming Jacobian pass, and
- a certified **local Lipschitz constant** of the attribution on the AIP.

The paper's two headline findings, both reproduced by this package:

1. **The certified reference is exact.** The streaming-gradient attribution is
   provably constant on the AIP; the audit recovers Jaccard@3 = 1.00 at every
   perturbation radius, and the escape radius matches a brute-force boundary
   search in all 20 synthetic cases.
2. **Post-hoc explainers are not.** Under AIP-constrained perturbations, LIME
   and KernelSHAP change their top-3 features at radii two orders of magnitude
   below the certified escape radius — and confining their sampling regions to
   the AIP removes most of that instability.

`verify.py` re-derives **154 manuscript claims** from freshly executed
experiments — every number in the paper is checked against a rerun, and
`python verify.py` alone re-checks the archived results in seconds.


## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py            # full suite, then verify.py: expect "154/154 claims passed"
python verify.py             # re-check claims against existing results/*.json
```

Individual experiments can be run and verified separately, e.g.

```bash
python experiments/e1_synthetic_radius.py && python verify.py e1
python experiments/e3f_multiseed_e3c.py && python verify.py e3f_multiseed
python experiments/e3d_facet_magnitude.py && python verify.py e3d_facet
```

`SMOKE=1 python run_all.py` runs a minutes-fast smoke configuration for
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
                                              # explanation change
W, b, signs = aip_constraints(net, x0)        # the AIP as half-spaces:
                                              # P(x0) = {x : signs*(W x + b) >= 0}
```

Every point within `r(x0)` of `x0` provably keeps the same logit-gradient
attribution (Theorems 1–2); `aip_constraints` returns the polytope itself —
per-ReLU half-spaces with the active path in `signs` — for sampling certified
perturbations or checking containment (`np.all(signs * (W @ x + b) >= 0)`).

## Claim verification without a full rerun

The archived `results/*.json` produced by the paper's executed experimental runs ship with
the repository, so `python verify.py` alone re-checks all 154 claims in
seconds. Delete `results/` (or run the experiments) to regenerate everything
from scratch.

## Layout

```
aip_core.py              numpy-only engine: ReLUMLP, streaming Jacobian, AIP,
                         escape radius, Theorems 1-2 machinery
experiments/
  e1_synthetic_radius.py E1  radius vs. brute-force oracle (20 nets)
  e2_adult_stability.py  E2  within-AIP stability + bootstrap CIs (Adult)
  e3_mechanisms.py       E3a/b  KernelSHAP definition-vs-estimator controls
  adult_radii_full.py    escape radii for the full Adult test split (Table 5
                         Adult column; sigma_bar = mean per-feature std)
  e3_replication.py      E3c  two-cohort protocol, 4 datasets (Table 6)
  e3b_budget_e3c.py      E3b' cross-dataset KernelSHAP budget sweep
  e3d_facet_magnitude.py E3d  polytope extent (t(u)), facet sampling,
                         magnitude-aware metrics, self-noise floors,
                         finite-difference facet check, sigmoid curvature
  e3e_logit_target_e3c.py E3e logit-target control (rules out the sigmoid)
  e3e_prob_target_e3c.py E3e  matched probability-target baseline
  e3f_multiseed_e3c.py   E3f  5-seed replication (stability across retraining)
  e3e_logit_utils.py     shared metrics/logit explainers for E3e
  misc_metrics.py        runtimes, memory, radius scale, coalition budgets
verify.py                claim checker: every assertion cites its manuscript location
paper_values.json        the claims with expected values and tolerances
data/adult_model/        archived Adult MLP bundle (weights, X_test, y_test, radii)
data/artifacts/          archived models + per-test-point escape radii for all
                         four datasets (used by E3e/E3f and Table 7)
data/raw/                the raw CSVs (byte-identical provenance, CHECKSUMS.md5)
figures/                 manuscript figure reproducers (figures/run_all.py)
docs/README.original.md  step-by-step rebuild tutorial (from the pre-release package)
```

## Running the experiments

`run_all.py` executes, in dependency order: E1 → E3c replication → E3b'
budget sweep → E3e logit target → E3e matched probability baseline → E3f
multi-seed → E3a/b mechanisms → E2 → runtimes/ budgets, then `verify.py`. Each experiment writes JSON to `results/`; `verify.py` resolves
every claim against those files and exits 0 only when all pass.

## Citation

If you use this code for your research, please cite the manuscript:

```bibtex
@article{nayem2026benchmark,
  title   = {A Geometric Framework for Measuring Feature-Ranking Stability of Local Explanation Methods in Shallow Neural Networks},
  author  = {Nayem, Md. Arif Faysal and Ahmmed, Suman and Ohidujjaman},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Access-2026-51377}
}
```
