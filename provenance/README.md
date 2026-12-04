# Provenance

Archived one-off verification scripts from the prior revision working directory
(`~/Research/AIP/results/revision_experiments/`) whose results back manuscript
claims but which were not part of the main experiment pipeline. Copies are
verbatim; the JSON is the unmodified output of the script's run.

## kshap_reverification.py / kshap_reverification_results.json

KernelSHAP re-verification battery on the trained Adult model (104 features,
60 test points, seed 42). Backs:

- Manuscript Sec. IV-C2, control (ii) "Estimator convergence": from-scratch
  weighted-least-squares KernelSHAP (no feature selection), same in-polytope
  background, 10,000 coalitions -> median relative error to the closed-form
  Shapley value `A_large_budget_relerr_med = 7.3e-11`
  (manuscript: $7.3\times10^{-11}$). Top-3 agreement with the closed form is
  1.0 (`A_large_budget_jaccard3_med`).
- Cross-validation of the manual WLS implementation against the library's WLS
  path (`shap.KernelExplainer`, `l1_reg=False`): median Jaccard@3 = 1.0
  (`CV_manual_vs_lib_wls_jaccard3_med`).
- Shapley-Taylor interaction magnitude `G_shapley_taylor_max_interaction <=
  9.5e-10` (cited in the response letter).
- Mechanism separation: default `l1_reg` feature selection vs plain WLS
  variance (`A2_*`, `B*`, `D*`, `E*`, `F*` keys).

Reproduce: run from this directory with the prior repo's `src` on `PYTHONPATH`
and `artifacts/adult_model.joblib` present; the script is self-contained
otherwise.
