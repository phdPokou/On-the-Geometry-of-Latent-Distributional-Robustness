# On the Geometry of Latent Distributional Robustness

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/GPU-CUDA%20Supported-76B900?logo=nvidia&logoColor=white)
![Reproducibility](https://img.shields.io/badge/Reproducibility-Reproducible-success)
![Research](https://img.shields.io/badge/Research-Peer--Review%20Companion-blueviolet)


This repository contains the reference implementation accompanying the manuscript

> **On the Geometry of Latent Distributional Robustness: A Variational Elliptical Approach to Portfolio Tail Risk**

The repository provides the complete experimental framework used in the paper, including

- synthetic numerical experiments,
- rolling out-of-sample empirical portfolio evaluation,
- automatic generation of publication-ready figures,
- automatic generation of publication-ready tables,
- CSV files underlying every reported figure,
- reproducible experiment configuration and logging.

The implementation is designed for reproducible computational experiments and supports both CPU and GPU execution through PyTorch.

---

# Repository Structure

```
.
├── simulation_section5.py
├── rolling_empirical_backtest.py
├── Results_Section5/
├── Results_Rolling_Backtest/
└── README.md
```

---

# Scientific Scope

The repository implements the computational methodology developed in the accompanying manuscript.

The proposed framework studies distributionally robust portfolio optimization under a latent statistical representation in which

- the conditional observation mechanism is maintained,
- ambiguity is introduced exclusively through the latent probability measure,
- portfolio decisions are obtained by minimizing worst-case Conditional Value-at-Risk.

The repository includes

- latent statistical estimation,
- ambiguity-radius calibration,
- exact variational optimization,
- synthetic numerical validation,
- rolling empirical portfolio construction.

---

# Numerical Experiments (Section 5)

The simulation engine reproduces all controlled numerical experiments reported in Section 5.

These experiments investigate

- optimization stability,
- sensitivity to initialization,
- convergence of the latent sample-average approximation,
- ambiguity-radius calibration,
- benchmark comparisons,
- robustness under several synthetic distributional environments,
- ablation analyses.

All figures and tables are generated automatically.

The implementation also exports the underlying CSV files used to generate every reported figure.

---

# Empirical Application (Section 6)

The empirical backtest implements a fixed-length rolling-window portfolio construction protocol.

At each rebalancing date

1. the estimation window is updated,
2. the latent statistical model is estimated,
3. ambiguity radii are calibrated using validation data only,
4. portfolio weights are optimized,
5. the resulting portfolio is held over the subsequent holding period.

The implementation follows a strict chronological protocol and does not use future observations during estimation or calibration.

---

# Reproducibility

Each experiment automatically records

- configuration parameters,
- random seeds,
- software versions,
- hardware information,
- execution logs,
- generated figures,
- generated tables.

This design facilitates independent reproduction of all reported computational results.

---

# Requirements

The implementation relies primarily on

- Python 3.11+
- NumPy
- SciPy
- Pandas
- Matplotlib
- PyTorch

GPU acceleration is automatically used when CUDA is available.

---

# Running the Numerical Experiments

```
python simulation_section5.py
```

The generated outputs include

```
config/
csv/
tables/
figures/
logs/
```

---

# Running the Empirical Backtest

```
python rolling_empirical_backtest.py
```

The empirical evaluation produces

- portfolio weights,
- portfolio returns,
- cumulative performance,
- validation diagnostics,
- calibrated ambiguity radii,
- optimization diagnostics,
- performance metrics.

---

# Output

The repository exports

- publication-quality figures,
- publication-quality tables,
- CSV files used to generate each figure,
- experiment configuration,
- execution logs.

These outputs are intended to facilitate reproducibility and independent verification of the reported experiments.

---

# Notes

This repository is provided for research reproducibility.

It accompanies the associated scientific manuscript and is not intended to constitute a general-purpose portfolio optimization library.

The implementation is designed to reproduce the computational experiments described in the paper under the stated modeling assumptions.
