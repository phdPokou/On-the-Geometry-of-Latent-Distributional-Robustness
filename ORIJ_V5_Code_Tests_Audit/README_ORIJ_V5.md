# ORIJ Section 5 V5 — Auditable Finite-Scenario Latent KL-CVaR

## Scope and scientific status

This is a NEW numerical engine aligned with the mathematics in the revised Sections 2–4. It is **not a reproduction** of the previous V4b empirical figures, and it does **not** implement Bånkestad et al.'s full Variational Elliptical Process (VEP). Its default training method is a labelled `lognormal_radial_proxy_NOT_VEP`, which fits a mixture of lognormal distributions to Mahalanobis radial scores. This continuous fitted proxy need not satisfy the exponential moment assumption of Section 2. The **finite discrete measure** generated from it does satisfy that assumption, and every reported robust optimization is centred on this discrete measure.

For a genuine external VEP fitted independently on EACH training sample, use `--external-scales` with a CSV containing `dgp,seed,xi`. It must contain at least `M` latent draws per DGP/seed. Fitting and normalization of the external VEP are **not** performed by this script. Structural estimates of mean and dispersion are still fitted in the script, so consistency with the external VEP structural fit must be checked before using such inputs in the manuscript.

### Installation (Windows PowerShell)

Place the files `orij_section5_v5_auditable.py` and `test_orij_v5.py` in one working directory. Python 3.10+ is recommended.

```powershell
python -m pip install numpy scipy pandas matplotlib pytest
python .\orij_section5_v5_auditable.py --self-test
python -m pytest -q .\test_orij_v5.py
```

### Smoke run: two seeds, five DGPs

```powershell
python -X utf8 -u .\orij_section5_v5_auditable.py `
  --profile smoke `
  --strict --checkpoint `
  --output .\ORIJ_V5_SMOKE
```

### Full synthetic protocol: 30 seeds, 800/400/5000 observations, 12 assets

```powershell
python -X utf8 -u .\orij_section5_v5_auditable.py `
  --profile full `
  --checkpoint `
  --strict `
  --output .\ORIJ_V5_FULL
```

The full profile uses M=16,384 reference scenarios, and a nested M grid from 128 to 16,384. It is a CPU/SciPy implementation, **not** an accelerated GPU solver. Its runtime has not been benchmarked on a full 30-seed run. To continue an interrupted checkpoint run, use the **identical arguments** plus `--resume`:

```powershell
python -X utf8 -u .\orij_section5_v5_auditable.py `
  --profile full --checkpoint --strict --resume `
  --output .\ORIJ_V5_FULL
```

Changing the protocol on resume is refused. No silent skipping of incomplete DGP/seed blocks is allowed.

### Rebuild the figures and summary tables WITHOUT rerunning simulations

```powershell
python .\orij_section5_v5_auditable.py --rebuild --output .\ORIJ_V5_FULL
```

The rebuild reads the saved raw CSVs. Edit the plotting functions to change aesthetics and rerun `--rebuild`, without repeating expensive statistical estimation or optimization.

## Core mathematical objects

The standardized conditional excess function is

\[g(a,\xi)=\mathbb E[(\sqrt\xi Z-a)_+].\]

For a stored reference `nu_M=sum_j w_j delta_xi_j`, the code evaluates the **discrete** robust coefficient

\[\kappa=\sup_{p:D_{KL}(p\Vert w)\le\varepsilon}\mathrm{CVaR}_\beta(\sqrt{\Xi_p}Z).\]

The implementation separately computes:

- A feasible KL-adversarial weight vector `p`, giving `kappa_lower`.
- A finite entropic dual value, giving `kappa_upper`.
- A convex portfolio solution at `kappa_upper` with a Frank–Wolfe supporting-hyperplane lower bound.
- A **global interval** `[portfolio_global_lower, portfolio_global_upper]` on the true optimal value under the unknown `kappa` within its certified bracket, valid when the portfolio solution is feasible.

`--strict` terminates with an error if any row has an uncertified scalar coefficient, infeasible allocation, or global gap beyond the specified portfolio tolerance. The uncertainties are NUMERICAL errors for this finite measure, not statistical confidence intervals.

For `epsilon=0`, the nominal mixture CVaR is evaluated directly. At radii exceeding the finite-support saturation threshold, the maximum latent scale gives the exact saturated value. All CVaR calculations use the Rockafellar–Uryasev definition, including fractional empirical tail mass.

## Data saved by each run

| Directory | Files | Purpose |
|---|---|---|
| `config/` | `protocol.json`, `environment.json`, `manifest.json` | Exact experiment protocol, versions, script hash and file hashes |
| `scenarios/` | `*_observations.npz`, `*_fit.json`, `*.csv.gz`, `*_adversarial.npz` | Train/validation/test observations, fitted structural parameters, ALL scenario scales and adversarial probability vectors |
| `csv/` | `fig_q1_initialization_stability.csv` | Scalar solver trajectories (NOT the previous 600-iteration portfolio solver) |
| `csv/` | `fig_saa_convergence.csv` | Frozen-reference scenario-size comparisons; not a continuum convergence theorem |
| `csv/` | `fig_benchmark_comparison.csv` | Paired benchmark test metrics, one row per method and seed |
| `csv/` | `fig_radius_diagnostics.csv`, `fig_radius_allocations.csv` | Values, KL weights, calibration CVaR, allocations for every radius |
| `csv/` | `fig_mean_misspecification_ablation.csv` | Comparisons under mean contamination/crisis; **not** the old mean-only/joint-ambiguity ablation |
| `csv/` | `tab_numerical_certificates_raw.csv` | Per-solve scalar and global-portfolio optimality gaps |
| `csv/` | `tab_radius_selection_raw.csv`, `tab_benchmark_weights_raw.csv` | Selected radius and every benchmark allocation |
| `tables/` | `tab_*.csv` | Aggregate means, standard deviations and counts; full provenance from raw rows |
| `figures/` | six PNG and six PDF figures | Regenerable from saved CSVs |

**Important:** The six generated figures are NEW diagnostics with temporary numbering. They are not guaranteed to match the paper's historical Figures 1–6 or `Part TH.ipynb` outputs. Figures relying on observable-space KL-DRO, Wasserstein-DRO, or mean-only/joint mean-scale DRO require separately verified implementations before reusing old comparisons or captions.

## Interpretational safeguards

1. The synthetic DGPs use the same parameter seed for each named environment to support paired comparisons. Training, validation and test blocks are disjoint by index. The simulation uses independent synthetic observations; the real-data rolling exercise is not implemented here.
2. The test metric `test_cvar_linear` uses losses `-Y @ x`. It is **not** the return of a rebalanced portfolio constructed from individual asset log returns. No Sharpe or wealth series is inferred from log scores.
3. The `lognormal_radial_proxy_NOT_VEP` is NOT evidence of actual VEP performance. The estimator in V4b is a different training implementation; results from V5 will not reproduce V4b even with identical seeds.
4. Benchmark comparisons in V5 include equal weighting, minimum variance, the empirical-CVaR linear program and discrete latent KL-DRO. They DO NOT yet provide the original observable-space KL and Wasserstein benchmark results.
5. For V5 full publication claims, independently audit the estimator, rebuild missing benchmark methods, rerun all experimental blocks and update Sections 5–6 and the captions from the **new** CSVs.
6. If a certificate fails, do not omit that seed or silently replace the value. Keep its status and report the failure.

## Technical tests

```powershell
python -m pytest -q .\test_orij_v5.py
```

The tests cover fractional CVaR, conditional normal excess losses and derivatives, comparison with an independent constrained KL primal solver, robust coefficient monotonicity/saturation, the global portfolio lower bound and exact finite empirical-CVaR LP.
