# tropical-xai — Benchmark Code for *A Benchmark Approach Using Local Explanation for Shallow Neural Networks*

Companion code for the IEEE Access manuscript **"A Benchmark Approach Using
Local Explanation for Shallow Neural Networks"** (Access-2026-51377).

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

`verify.py` re-derives **94 manuscript claims** from freshly executed
experiments — every number in the paper is checked against a rerun, and
`python verify.py` alone re-checks the archived results in seconds.

## Use as a library

The engine is `aip_core.py` — numpy-only, no framework lock-in. Drop it
next to any trained sklearn MLP:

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

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py            # full suite, then verify.py: expect "94/94 claims passed"
python verify.py             # re-check claims against existing results/*.json
```

Full run: ~1 h on a laptop (CPU only; no GPU). Individual experiments can be
run and verified separately, e.g.

```bash
python experiments/e1_synthetic_radius.py && python verify.py e1
python experiments/e3f_multiseed.py && python verify.py e3f_multiseed
```

`SMOKE=1 python run_all.py` runs a minutes-fast smoke configuration for
checking the plumbing. Its reduced point counts do not meet the table
tolerances, so run the full suite for the numbers.

## Claim verification without a full rerun

The archived `results/*.json` produced by the paper's executed runs ship with
the repository, so `python verify.py` alone re-checks all 94 claims in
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
  e3_replication.py      E3c  two-cohort protocol, 4 datasets (Table 8)
  e3e_logit_target.py    E3e  logit-target control (rules out the sigmoid)
  e3f_multiseed.py       E3f  5-seed replication (stability across retraining)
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

`run_all.py` executes, in dependency order: E1 → E3c replication → E3e logit
target → E3f multi-seed → E3a/b mechanisms → E2 → runtimes/ budgets, then
`verify.py`. Each experiment writes JSON to `results/`; `verify.py` resolves
every claim against those files and exits 0 only when all pass.

Runtime notes: E1 is minutes; E2/E3a–c are ~10 min each on a laptop; E3e is
~40 min; E3f (4 datasets × 5 seeds × 40 points) is the heaviest at several
hours. All are single-process, CPU-only, and seed-pinned — outputs are
deterministic modulo SHAP/LIME sampling jitter within the claims' tolerances.

## Figures

```bash
python figures/run_all.py              # all 8 (matplotlib; two need tectonic + pdftoppm)
python figures/run_all.py --only=fig04 # one figure, by manuscript figure number
```

## Data provenance

All raw CSVs are the byte-identical UCI/ProPublica files behind the paper's
models (md5s in `data/raw/CHECKSUMS.md5`). Two model provenances are used,
both disclosed in the manuscript:

- **`data/adult_model/` + `data/artifacts/`** — the archived models whose
  numbers Tables 7–8 and the E3e/E3f controls report. The large test matrices
  are not shipped: they are a pure deterministic function of `data/raw/`
  (stratified 75/25 split at seed 42, fit-on-train preprocessing) and are
  regenerated byte-identically at run time — every experiment gates on
  reproducing the archived test accuracy before explaining.
- **`e3_replication.py`** — reproduces the executed Kaggle kernels behind
  Table 8: Adult from `data/adult_model/`, and COMPAS/German/Diabetes
  retrained fresh with the package spec (German uses the Kaggle CSV variant,
  Diabetes the 20k-row phase-4 preparation). Its shipped results are exactly
  the kernels' outputs.

`verify.py` checks reproduce the shipped `results/*.json` — seed-42 models
reproduce the archived test accuracies exactly (Adult 0.8508, COMPAS 0.6785,
German Credit 0.7240, Diabetes 0.8885).

## Citation

If you use this code, please cite the manuscript:

```bibtex
@article{nayem2026benchmark,
  title   = {A Benchmark Approach Using Local Explanation for Shallow Neural Networks},
  author  = {Nayem, Md. Arif Faysal and Ahmmed, Suman and Ohidujjaman},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Access-2026-51377}
}
```

Code archive DOI (Zenodo): `10.5281/zenodo.XXXXXXX` — inserted upon acceptance.
