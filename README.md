# On the Geometry of Latent Distributional Robustness

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/GPU-CUDA%20Supported-76B900?logo=nvidia&logoColor=white)
![Reproducibility](https://img.shields.io/badge/Reproducibility-Reproducible-success)
![Research](https://img.shields.io/badge/Research-Peer--Review%20Companion-blueviolet)


**Companion repository for:** *On the Geometry of Latent Distributional Robustness: A Variational Elliptical Approach to Portfolio Tail Risk*

This repository accompanies a study of portfolio Conditional Value-at-Risk (CVaR) when distributional ambiguity is imposed on a **latent mixing measure** while the conditional observation model remains fixed. It separates the mathematical formulation, a finite-scenario numerical implementation, and a historical rolling-window application.

The current Section 5 implementation is an auditable **CPU-based NumPy/SciPy engine**. It is not a GPU/PyTorch implementation of the full variational elliptical estimator, and its new synthetic outputs must not be identified with figures obtained from an earlier experimental pipeline without reconciliation.

## 1. Theoretical framework (Sections 2–3)

### 1.1. Conditional model and reference distribution

Let the asset-return vector have the conditional Gaussian scale-mixture representation

$$
Y=\mu+\sqrt{\Xi}\,AZ,\qquad Z\sim\mathcal N(0,I_d),\quad AA^\top=\Sigma,\quad \Xi\sim q,
$$

where the conditional location $\mu$ and dispersion matrix $\Sigma$ remain fixed as the mixing law $q$ varies. The induced return law is determined by the Gaussian observation kernel and the distribution of the nonnegative latent scale $\Xi$.

For a **specified reference law** $\nu$, the latent Kullback–Leibler ambiguity set is

$$
\mathcal Q_\varepsilon(\nu) = \{q\ll\nu \mid D_{\mathrm{KL}}(q\Vert\nu)\le\varepsilon\}.
$$

The reference $\nu$ can be a fitted continuous mixing law or a realized finite empirical measure of latent scenarios. These are **different optimization problems**. Neither reference is assumed to equal the unknown data-generating distribution.

The method does **not** provide unrestricted robustness to changes in conditional means, covariance shape, or the observation kernel.

### 1.2. Worst-case CVaR and exact variational representation

For the maintained **linear portfolio loss** $L_x=-x^\top Y$, consider

$$
\mathcal R_{\beta,\varepsilon}^{\nu}(x) = \sup_{q\in\mathcal Q_\varepsilon(\nu)} \mathrm{CVaR}_{\beta}^{P_q}(L_x).
$$

Define the conditional standardized excess loss

$$
g(a,\xi)=\mathbb E[(\sqrt{\xi}\,Z_1-a)_+], \qquad Z_1\sim\mathcal N(0,1).
$$

Under the assumptions stated in the manuscript, including compact convex portfolio feasibility and a **positive exponential moment of $\sqrt{\Xi}$ under $\nu$**, the minimax interchange and entropic duality yield an equality of optimal values:

$$
\kappa_{\beta,\varepsilon}^{\nu} = \inf_{a\in\mathbb R,\,\rho>0} \left(a + \frac{\rho}{1-\beta} \left[\varepsilon + \log\mathbb E_{\nu}\left(\exp\left(\frac{g(a,\Xi)}{\rho}\right)\right)\right]\right).
$$

The infimum need not be attained at a strictly positive dual multiplier. For a continuous reference, the expectation may still require numerical integration; the variational identity does not make that integral a finite sum.

### 1.3. Portfolio geometry and convex allocation

The fixed Gaussian scale-mixture kernel gives

$$
\mathcal R_{\beta,\varepsilon}^{\nu}(x) = -\mu^\top x + \kappa_{\beta,\varepsilon}^{\nu}\sqrt{x^\top\Sigma x}.
$$

The risk coefficient is independent of the portfolio allocation. It is nonnegative, nondecreasing and concave as a function of the KL radius under the stated assumptions. With a nonempty compact polyhedral feasible set, allocation reduces to a **second-order cone program**:

$$
\min_{x,t}\;-\mu^\top x+\kappa_{\beta,\varepsilon}^{\nu}t \quad\text{subject to}\quad \|\Sigma^{1/2}x\|_2\le t,\;x\in\mathcal X.
$$

Thus the numerical procedure separates evaluation of the scalar robust coefficient from portfolio allocation.

### 1.4. Finite latent references and limitations

For stored nonnegative scenarios $\xi^{(1)},\ldots,\xi^{(M)}$, the fixed empirical reference is

$$
\nu_M=\frac1M\sum_{j=1}^{M}\delta_{\xi^{(j)}}.
$$

Replacing the reference expectation by a finite average is **exact for the realized discrete reference** $\nu_M$. It is not, on its own, a convergence guarantee for the optimized value or portfolio under a continuous fitted law.
For stored nonnegative scenarios $\xi^{(1)},\ldots,\xi^{(M)}$, the fixed empirical reference is

$$
\nu_M=\frac1M\sum_{j=1}^{M}\delta_{\xi^{(j)}}.
$$

Replacing the reference expectation by a finite average is **exact for the realized discrete reference** $\nu_M$. It is not, on its own, a convergence guarantee for the optimized value or portfolio under a continuous fitted law.

A nondegenerate continuous lognormal mixing law does not satisfy the required positive exponential-moment condition. Indeed, the manuscript establishes that its worst-case standardized CVaR is infinite at every strictly positive KL radius. Finite empirical reference measures do satisfy the integrability requirement automatically, but changing the reference changes the robust problem.

## 2. Computational implementation (Sections 4–5)

The current executable is `orij_section5_v5_auditable.py` (V5 with V5.1 atomic-checkpoint recovery). It evaluates finite-reference latent KL-CVaR and solves the associated convex allocation problem.

The default latent estimation step fits a **three-component lognormal mixture to Mahalanobis radial proxies**. This is explicitly **not** a complete Variational Elliptical Process (VEP) fit. An optional file of externally estimated latent scenarios can be supplied, but the script neither trains an external VEP nor checks that an independently estimated covariance matrix is consistently normalized with those scenarios.

For a finite reference, the numerical routine records a feasible KL-adversarial distribution and an entropic dual value, producing lower and upper bounds for the scalar coefficient. It also records portfolio feasibility and an objective bracket based on a supporting-hyperplane lower bound. These are **numerical, tolerance-dependent diagnostics**, not statistical confidence intervals or exact-arithmetic proof certificates.

The implementation treats the zero-radius nominal case and the finite-support saturation regime separately. The empirical CVaR comparator uses the Rockafellar–Uryasev fractional-tail definition. Benchmark methods available in this Section 5 engine are equal weight, minimum variance, empirical CVaR, and discrete latent KL. **Observable-space KL and Wasserstein baselines from earlier figures are not implemented by this script.**

### 2.1. Synthetic protocol

| Setting | Full profile |
|---|---|
| Synthetic environments | Gaussian; Student-t; variance contamination; mean contamination; crisis regime |
| Matched random seeds | 30 |
| Samples per seed | 800 training; 400 validation; 5,000 test |
| Portfolio dimension | 12 assets |
| Allocation constraints | Fully invested; nonnegative weights; maximum asset weight 0.35 |
| Risk level | CVaR at 95% |
| Frozen reference | 16,384 latent scenarios |
| KL radius grid | `0, 0.005, 0.01, 0.02, 0.05, 0.10` |
| Scenario-size diagnostics | `128, 256, 512, 1024, 2048, 4096, 8192, 16384` |

The mean-contamination and crisis-regime environments include departures from the maintained fixed-location kernel. All test results concern the **linear loss $-x^\top Y$**, not the compounded wealth return of a dynamically rebalanced portfolio. Test observations are not used to fit the latent proxy or select the robustness radius.

## 3. Installation and quick verification

The Section 5 engine requires **Python 3.10 or later** (Python 3.11+ recommended), NumPy, SciPy, Pandas, Matplotlib and Pytest. **PyTorch and CUDA are not required** for this executable.

In the repository root, ensure that the following files are present:

```text
orij_section5_v5_auditable.py
test_orij_v5.py
test_orij_v51_checkpoint.py
README.md
```

If the downloaded script contains a filename suffix such as `(2)`, rename it to `orij_section5_v5_auditable.py` before running the commands below. Use a **PowerShell terminal** for the commands with backtick continuations.

### Windows PowerShell: create an environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy scipy pandas matplotlib pytest
```

If Python 3.11 is not installed, replace `py -3.11` with a locally installed Python 3.10+ executable. Record the installed package versions for reproducibility.

### Verify the mathematical routines and checkpoint recovery

```powershell
python -X utf8 -u .\orij_section5_v5_auditable.py --self-test
python -m pytest -q .\test_orij_v5.py .\test_orij_v51_checkpoint.py
```

Expected outcomes are the `SELFTEST PASS` message and successful Pytest completion. These are implementation checks, not a substitute for an independent full numerical replication.

## 4. Run Section 5 experiments

### 4.1. Short smoke run

```powershell
python -X utf8 -u .\orij_section5_v5_auditable.py `
  --profile smoke `
  --checkpoint `
  --strict `
  --output .\ORIJ_V5_SMOKE
```

This profile uses two seeds, five environments, 350/160/1,500 training/validation/test observations, eight assets and 512 reference scenarios. It checks execution and output generation; it is **not** the publication experiment.

### 4.2. Full run: 30 seeds and five environments

Start a **new** output directory with the full protocol:

```powershell
python -X utf8 -u .\orij_section5_v5_auditable.py `
  --profile full `
  --checkpoint `
  --strict `
  --output .\ORIJ_V5_FULL
```

`--checkpoint` writes individual completed seed/environment blocks atomically. `--strict` rejects the run if the recorded numerical certification failures exceed the script's thresholds. The program still uses floating-point arithmetic; successful completion does not imply exact-arithmetic certification.

### 4.3. Resume an interrupted full run

Run with the **same profile, parameters and output directory**, adding `--resume`:

```powershell
python -X utf8 -u .\orij_section5_v5_auditable.py `
  --profile full `
  --checkpoint `
  --resume `
  --strict `
  --output .\ORIJ_V5_FULL
```

The resume operation verifies the stored protocol, accepts complete atomic checkpoints, and can import **complete** older CSV checkpoint blocks. It does not deliberately reuse incomplete seed/environment blocks. `RESUME SKIP` indicates a verified recovered block and is not an error.

For illustration, if 77 of the 150 seed/environment blocks have already been recovered, the program reports **73 remaining blocks**. The actual number depends on the output directory's saved state. Do not alter the protocol or delete checkpoint files during resume.

### 4.4. Rebuild figures and tables without rerunning simulations

After a completed experiment and with its raw CSV files present:

```powershell
python -X utf8 -u .\orij_section5_v5_auditable.py `
  --rebuild `
  --output .\ORIJ_V5_FULL
```

`--rebuild` regenerates supported tables and figures from saved CSV data. It does not refit models or rerun the simulation. It requires a specific set of raw CSV files; having only `manifest.json` is not sufficient.

### 4.5. Optional external latent scenarios

An external scenario file must include columns `dgp`, `seed`, and `xi`, with at least the specified `M` nonnegative finite scenarios for each seed/environment pair. It is not a replacement for the fitted structural parameters unless their consistency is separately established.

```powershell
python -X utf8 -u .\orij_section5_v5_auditable.py `
  --profile full `
  --checkpoint `
  --strict `
  --external-scales .\external_scales.csv `
  --output .\ORIJ_V5_EXTERNAL
```

This is a **different input protocol**. Do not resume the default radial-proxy run with external latent scales, or the external run with default scales.

### 4.6. Relevant command-line options

| Option | Meaning |
|---|---|
| `--profile smoke` / `--profile full` | Select short or complete synthetic protocol |
| `--checkpoint` | Save completed blocks for interruption recovery |
| `--resume` | Recover completed blocks under the same stored protocol |
| `--strict` | Raise an error on recorded numerical certification failures |
| `--rebuild` | Recreate supported outputs from existing raw CSV files |
| `--output PATH` | Set the experiment output directory |
| `--external-scales FILE` | Supply separately estimated, labelled latent scenarios |
| `--scalar-tol`, `--portfolio-tol` | Set numerical acceptance tolerances |
| `--no-figures` | Skip figure generation in the main simulation run |
| `--help` | Display all available options |

## 5. Output files and numerical audit trail

A completed Section 5 run writes a structured output directory:

```text
ORIJ_V5_FULL/
├── config/
│   ├── protocol.json
│   ├── environment.json
│   └── manifest.json
├── checkpoints/
│   └── block_seedNNNNNN_environment.json
├── scenarios/
│   ├── *_observations.npz
│   ├── *_fit.json
│   ├── *.csv.gz
│   └── *_adversarial.npz
├── csv/
│   ├── fig_benchmark_comparison.csv
│   ├── fig_radius_diagnostics.csv
│   ├── fig_radius_allocations.csv
│   ├── fig_saa_convergence.csv
│   ├── fig_q1_initialization_stability.csv
│   ├── fig_mean_misspecification_ablation.csv
│   ├── tab_numerical_certificates_raw.csv
│   ├── tab_radius_selection_raw.csv
│   └── tab_benchmark_weights_raw.csv
├── tables/
│   └── tab_*.csv
├── figures/
│   └── fig*.png / fig*.pdf
└── logs/
```

The program records a script SHA-256 hash, protocol, software environment and hashes of generated artifacts in `config/`. The manifest reports completion status and the count of recorded certificate failures. Inspect `tables/tab_certificate_failures.csv` and the raw certificate CSV before reporting numerical accuracy.

The six Section 5 diagnostic figures generated by V5 have **their own figure names and content**. They do not automatically reproduce, replace, or validate the manuscript's previously generated figures. Changes to the numerical results require corresponding changes to the manuscript's tables, captions and interpretation.

A supplied completed-run manifest records `status: completed`, 30 seeds and zero reported solver-certification failures for one execution. That metadata describes **the recorded run only**; independent reproduction requires its saved inputs, checkpoints, raw CSVs and matching script version.

## 6. Empirical application (Section 6 — existing workflow unchanged)

The empirical backtest implements a fixed-length rolling-window portfolio construction protocol.

At each rebalancing date:

1. the estimation window is updated;
2. the latent statistical model is estimated;
3. ambiguity radii are calibrated using validation data only;
4. portfolio weights are optimized;
5. the resulting portfolio is held over the subsequent holding period.

The implementation follows a strict chronological protocol and does not use future observations during estimation or calibration.

The existing empirical entry point, **if provided in the repository**, remains:

```powershell
python -X utf8 -u .\rolling_empirical_backtest.py
```

The empirical evaluation produces portfolio weights, portfolio returns, cumulative performance, validation diagnostics, calibrated ambiguity radii, optimization diagnostics and performance metrics.

**Scope of this README update:** the Section 6 description and entry point above are retained from the existing project documentation. The empirical script and required historical data were **not supplied in the present Section 5 code package**; consequently, its command, chronological filtering, accounting conventions and published Section 6 results have not been independently verified by the Section 5 tests. This README does not claim that V5 reproduces Section 6 or its observable-space comparator methods.

## 7. Interpretation and reproducibility boundaries

The numerical evidence is conditional on the specified latent reference, fixed conditional kernel, chosen calibration grid and finite-scenario optimization tolerances. The Gaussian scale-mixture assumption need not hold for every synthetic stress environment. Comparisons across scenario sizes describe sensitivity relative to a frozen finite reference; they do not establish convergence of optimized portfolios under a continuous lognormal reference.

For a reproducible audit, preserve the exact script, protocol JSON, random seeds, scenario files, checkpoint files, raw CSVs, manifests and any separately maintained historical input files. Report failed numerical certificates rather than deleting the affected observations or silently substituting outputs.

The code is supplied as a research companion and is not investment advice or a general-purpose asset-management system.
