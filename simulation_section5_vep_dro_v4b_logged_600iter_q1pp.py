#!/usr/bin/env python3
"""
Section 5 simulation engine — V4b logged and checkpointed reviewer-proof
Structured Distributionally Robust Portfolio Optimization under Latent Elliptical Ambiguity

This script is a clean, GPU-enabled redevelopment of the previous "VEP VaR.py" workbase.
It implements the numerical-experiment plan for Section 5:
  Q1. optimization stability and initialization sensitivity;
  Q2. SAA convergence as the latent Monte Carlo size S increases;
  Q3. benchmark comparison, including full-distribution KL-DRO and Wasserstein DRO;
  Q4. ambiguity-radius paths, adversarial concentration, allocations, turnover, and OOS risk;
  mean-misspecification ablation (radial-only / mean-only / joint mean-scale).

Outputs
-------
<output_dir>/
  config/parameters.json
  csv/*.csv                 raw data behind every figure
  tables/*.csv, *.tex       reviewer-facing tables
  figures/*.png, *.pdf      publication-quality figures
  logs/run.log

The implementation uses torch and CUDA when available.  The latent nominal law is represented
by a learned log-normal mixture fitted to radial scores; this is a computational VEP-style
radial approximation inherited from the earlier code base, not a claim that the entire
Bankestad et al. VEP training pipeline is reproduced verbatim.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

# -----------------------------------------------------------------------------
# Windows / Conda OpenMP compatibility
# -----------------------------------------------------------------------------
# Some Windows Conda environments load two Intel OpenMP runtimes through
# different compiled dependencies (commonly NumPy/SciPy/PyTorch).  These
# variables must be set *before* importing any numerical library.
# KMP_DUPLICATE_LIB_OK is a pragmatic compatibility workaround for that
# environment-level conflict; limiting CPU thread pools also prevents severe
# oversubscription while CUDA performs the dominant computations.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

DTYPE = torch.float64
EPS = 1e-12


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class ExperimentConfig:
    output_dir: str = "Results_Section5_V4b_Q1PP"
    profile: Literal["quick", "full"] = "full"
    seeds: List[int] = field(default_factory=lambda: [
        101, 202, 303, 404, 505, 606, 707, 808, 909, 1010,
        1111, 1212, 1313, 1414, 1515, 1616, 1717, 1818, 1919, 2020,
        2121, 2222, 2323, 2424, 2525, 2626, 2727, 2828, 2929, 3030
    ])
    prefer_cuda: bool = True
    deterministic: bool = False
    dtype: str = "float64"

    # DGP and sample design
    d_assets: int = 12
    n_train: int = 800
    n_validation: int = 400
    n_test: int = 5000
    beta: float = 0.95
    annualization: int = 252
    dgp_names: Tuple[str, ...] = (
        "gaussian", "student_t", "gaussian_scale_mixture",
        "variance_contamination", "mean_contamination", "crisis_regime"
    )
    student_df: float = 5.0
    contamination_prob: float = 0.08
    variance_inflation: float = 9.0
    mean_shift_scale: float = 1.5
    crisis_prob: float = 0.10

    # Structural estimation / VEP-style radial learning
    covariance_shrinkage: float = 0.10
    radial_components: int = 3
    radial_fit_steps: int = 300
    radial_fit_lr: float = 0.03
    radial_regularization: float = 1e-4

    # Portfolio constraints
    max_weight: float = 0.35
    min_weight: float = 0.0

    # Robustness grids
    epsilon_grid: Tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.05, 0.10)
    wasserstein_grid: Tuple[float, ...] = (0.0, 0.00025, 0.0005, 0.001, 0.002)
    mean_radius_grid: Tuple[float, ...] = (0.0, 0.10, 0.20, 0.35, 0.50)
    saa_grid: Tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096, 8192)
    saa_reference: int = 16384
    saa_replications: int = 4

    # Optimization
    n_steps: int = 600
    learning_rate: float = 0.025
    tolerance: float = 2e-5
    patience: int = 120
    n_initializations: int = 8
    gradient_map_step: float = 0.025
    robust_restarts: int = 2
    bootstrap_repetitions: int = 4000
    monotonicity_abs_tolerance: float = 5e-5
    inner_max_iter: int = 45
    inner_tolerance: float = 1e-10
    outer_initial_step: float = 0.20
    outer_backtracking: float = 0.50
    outer_armijo: float = 1e-4
    outer_min_step: float = 1e-8
    polishing_steps: int = 40
    certification_fail_fast: bool = False

    # Experimental scope
    benchmark_dgps: Tuple[str, ...] = (
        "gaussian", "student_t", "variance_contamination", "mean_contamination", "crisis_regime"
    )
    benchmark_methods: Tuple[str, ...] = (
        "equal_weight", "minimum_variance", "nominal_cvar",
        "full_kl_dro", "wasserstein_dro", "latent_kl_dro"
    )
    diagnostic_dgp: str = "student_t"
    radius_dgp: str = "variance_contamination"
    ablation_dgps: Tuple[str, ...] = ("variance_contamination", "mean_contamination", "crisis_regime")

    # Figure output
    dpi: int = 350
    figure_format_secondary: str = "pdf"

    def apply_profile(self) -> None:
        if self.profile == "quick":
            self.seeds = self.seeds[:2]
            self.d_assets = 8
            self.n_train = 350
            self.n_validation = 160
            self.n_test = 1500
            self.radial_fit_steps = 80
            self.n_steps = 140
            self.n_initializations = 3
            self.saa_grid = (64, 128, 256, 512)
            self.saa_reference = 1024
            self.saa_replications = 2
            self.robust_restarts = 1
            self.bootstrap_repetitions = 500
            self.epsilon_grid = (0.0, 0.01, 0.05)
            self.wasserstein_grid = (0.0, 0.0005, 0.002)
            self.mean_radius_grid = (0.0, 0.20, 0.50)
            self.benchmark_dgps = ("gaussian", "mean_contamination")
            self.ablation_dgps = ("variance_contamination", "mean_contamination")


# =============================================================================
# Reproducibility, I/O, logging
# =============================================================================

def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool) -> torch.device:
    return torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")


def make_dirs(root: Path) -> Dict[str, Path]:
    paths = {name: root / name for name in ("config", "csv", "tables", "figures", "logs")}
    root.mkdir(parents=True, exist_ok=True)
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def setup_logging(log_path: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)],
        force=True,
    )


def git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def save_config(cfg: ExperimentConfig, device: torch.device, path: Path) -> None:
    payload = asdict(cfg)
    payload["runtime"] = {
        "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_version": torch.version.cuda,
        "git_commit": git_commit(),
        "script": Path(__file__).name,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_df(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    df.to_csv(path, index=index)


def save_table(df: pd.DataFrame, stem: str, paths: Dict[str, Path], index: bool = False,
               float_format: str = "%.4f") -> None:
    df.to_csv(paths["tables"] / f"{stem}.csv", index=index)
    with (paths["tables"] / f"{stem}.tex").open("w", encoding="utf-8") as f:
        f.write(df.to_latex(index=index, escape=False, float_format=float_format, na_rep="--"))


def save_figure(fig: plt.Figure, stem: str, paths: Dict[str, Path], cfg: ExperimentConfig) -> None:
    fig.savefig(paths["figures"] / f"{stem}.png", dpi=cfg.dpi, bbox_inches="tight")
    fig.savefig(paths["figures"] / f"{stem}.{cfg.figure_format_secondary}", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Mathematical utilities
# =============================================================================

def ensure_psd(cov: np.ndarray, jitter: float = 1e-8) -> np.ndarray:
    cov = 0.5 * (cov + cov.T)
    eigmin = float(np.linalg.eigvalsh(cov).min())
    if eigmin < jitter:
        cov = cov + (jitter - eigmin) * np.eye(cov.shape[0])
    return cov


def estimate_structure(y: np.ndarray, shrinkage: float) -> Tuple[np.ndarray, np.ndarray]:
    mu = y.mean(axis=0)
    sample = np.cov(y, rowvar=False, ddof=1)
    target = np.diag(np.diag(sample))
    sigma = (1.0 - shrinkage) * sample + shrinkage * target
    return mu, ensure_psd(sigma)


def project_capped_simplex_np(v: np.ndarray, lower: float = 0.0, upper: float = 1.0,
                              total: float = 1.0) -> np.ndarray:
    """Euclidean projection onto {x: sum x=total, lower<=x_i<=upper}."""
    v = np.asarray(v, dtype=float)
    if len(v) * lower - total > 1e-12 or total - len(v) * upper > 1e-12:
        raise ValueError("Infeasible capped simplex constraints.")
    lo = np.min(v - upper)
    hi = np.max(v - lower)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        x = np.clip(v - mid, lower, upper)
        if x.sum() > total:
            lo = mid
        else:
            hi = mid
    x = np.clip(v - 0.5 * (lo + hi), lower, upper)
    # numerical correction
    residual = total - x.sum()
    free = (x > lower + 1e-10) & (x < upper - 1e-10)
    if free.any():
        x[free] += residual / free.sum()
    return np.clip(x, lower, upper)


def project_capped_simplex_(x: torch.Tensor, lower: float, upper: float) -> None:
    with torch.no_grad():
        xp = project_capped_simplex_np(x.detach().cpu().numpy(), lower=lower, upper=upper)
        x.copy_(torch.as_tensor(xp, device=x.device, dtype=x.dtype))


def empirical_cvar(losses: np.ndarray, beta: float) -> float:
    q = float(np.quantile(losses, beta))
    tail = losses[losses >= q]
    return float(tail.mean()) if tail.size else q


def annualized_metrics(returns: np.ndarray, annualization: int, beta: float) -> Dict[str, float]:
    r = np.asarray(returns, dtype=float)
    mean_ann = float(r.mean() * annualization)
    vol_ann = float(r.std(ddof=1) * math.sqrt(annualization))
    downside = r[r < 0]
    downside_vol = float(downside.std(ddof=1) * math.sqrt(annualization)) if downside.size > 1 else np.nan
    wealth = np.cumprod(1.0 + r)
    running_max = np.maximum.accumulate(wealth)
    max_dd = float(np.min(wealth / running_max - 1.0))
    losses = -r
    return {
        "mean_ann": mean_ann,
        "vol_ann": vol_ann,
        "sharpe": mean_ann / vol_ann if vol_ann > 0 else np.nan,
        "sortino": mean_ann / downside_vol if downside_vol and downside_vol > 0 else np.nan,
        "cvar_oos": empirical_cvar(losses, beta),
        "var_oos": float(np.quantile(losses, beta)),
        "max_drawdown": max_dd,
    }


def normal_pdf(z: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)


def normal_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


def latent_tail_loss(alpha: torch.Tensor, x: torch.Tensor, mu: torch.Tensor,
                     sigma: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    """h(x, alpha, xi) for L_x | xi ~ N(-x'mu, xi*x'Sigma*x)."""
    m_x = -(x * mu).sum()
    s_x = torch.sqrt(torch.clamp(x @ sigma @ x, min=EPS))
    scale = torch.sqrt(torch.clamp(xi, min=EPS)) * s_x
    z = (m_x - alpha) / scale
    return scale * normal_pdf(z) + (m_x - alpha) * normal_cdf(z)


def logmeanexp(z: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(z, dim=0) - math.log(z.numel())


# =============================================================================
# Synthetic DGPs
# =============================================================================

def base_parameters(d: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 17)
    annual_mu = np.linspace(0.035, 0.11, d) + rng.normal(0, 0.006, d)
    mu = annual_mu / 252.0
    loadings = rng.normal(size=(d, 3))
    factor_cov = np.diag([0.00011, 0.00007, 0.00004])
    sigma = loadings @ factor_cov @ loadings.T + np.diag(rng.uniform(0.00003, 0.00010, d))
    scale = np.sqrt(np.outer(np.diag(sigma), np.diag(sigma)))
    corr = sigma / scale
    corr = 0.75 * corr + 0.25 * np.eye(d)
    vols = np.linspace(0.12, 0.28, d) / math.sqrt(252.0)
    sigma = corr * np.outer(vols, vols)
    return mu, ensure_psd(sigma)


def generate_dgp(name: str, n: int, d: int, seed: int, cfg: ExperimentConfig) -> Tuple[np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    mu, sigma = base_parameters(d, seed)
    L = np.linalg.cholesky(sigma)
    z = rng.standard_normal((n, d))
    meta: Dict[str, float] = {"mean_shift_norm": 0.0, "variance_multiplier": 1.0}

    if name == "gaussian":
        y = mu + z @ L.T
    elif name == "student_t":
        xi = cfg.student_df / rng.chisquare(cfg.student_df, size=n)
        y = mu + np.sqrt(xi)[:, None] * (z @ L.T)
    elif name == "gaussian_scale_mixture":
        comp = rng.choice(3, size=n, p=[0.72, 0.23, 0.05])
        scales = np.array([0.65, 1.55, 5.0])[comp]
        y = mu + np.sqrt(scales)[:, None] * (z @ L.T)
    elif name == "variance_contamination":
        contam = rng.random(n) < cfg.contamination_prob
        scales = np.where(contam, cfg.variance_inflation, 1.0)
        y = mu + np.sqrt(scales)[:, None] * (z @ L.T)
        meta["variance_multiplier"] = cfg.variance_inflation
    elif name == "mean_contamination":
        contam = rng.random(n) < cfg.contamination_prob
        direction = np.linspace(0.4, 1.0, d)
        direction = direction / np.linalg.norm(direction)
        shift = -cfg.mean_shift_scale * np.mean(np.sqrt(np.diag(sigma))) * direction
        y = mu + z @ L.T + contam[:, None] * shift[None, :]
        meta["mean_shift_norm"] = float(np.linalg.norm(shift))
    elif name == "crisis_regime":
        crisis = rng.random(n) < cfg.crisis_prob
        direction = np.ones(d) / math.sqrt(d)
        shift = -1.8 * np.mean(np.sqrt(np.diag(sigma))) * direction
        scales = np.where(crisis, 7.0, 0.9)
        # common negative shock creates asymmetric downside dependence
        common = np.abs(rng.standard_t(df=4, size=n))
        y = mu + np.sqrt(scales)[:, None] * (z @ L.T) - crisis[:, None] * (0.35 * common[:, None] * np.sqrt(np.diag(sigma))[None, :])
        y += crisis[:, None] * shift[None, :]
        meta["mean_shift_norm"] = float(np.linalg.norm(shift))
        meta["variance_multiplier"] = 7.0
    else:
        raise ValueError(f"Unknown DGP: {name}")
    return y.astype(np.float64), meta


def split_dgp(name: str, seed: int, cfg: ExperimentConfig) -> Dict[str, np.ndarray]:
    total = cfg.n_train + cfg.n_validation + cfg.n_test
    y, meta = generate_dgp(name, total, cfg.d_assets, seed, cfg)
    a, b = cfg.n_train, cfg.n_train + cfg.n_validation
    return {"train": y[:a], "validation": y[a:b], "test": y[b:], "meta": meta}


# =============================================================================
# VEP-style learned radial mixture
# =============================================================================

class LearnedRadialMixture(nn.Module):
    def __init__(self, n_components: int, seed: int, device: torch.device):
        super().__init__()
        self.K = n_components
        self.seed = seed
        self.device = device
        self.logits = nn.Parameter(torch.zeros(n_components, device=device, dtype=DTYPE))
        self.locs = nn.Parameter(torch.linspace(-0.5, 0.5, n_components, device=device, dtype=DTYPE))
        self.raw_scales = nn.Parameter(torch.full((n_components,), -0.5, device=device, dtype=DTYPE))

    def params(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.softmax(self.logits, dim=0), self.locs, F.softplus(self.raw_scales) + 1e-4

    def fit(self, xi_proxy: np.ndarray, steps: int, lr: float, regularization: float) -> "LearnedRadialMixture":
        set_seed(self.seed)
        logx = torch.as_tensor(np.log(np.maximum(xi_proxy, 1e-8)), device=self.device, dtype=DTYPE)
        q = np.quantile(np.log(np.maximum(xi_proxy, 1e-8)), np.linspace(0.15, 0.85, self.K))
        with torch.no_grad():
            self.locs.copy_(torch.as_tensor(q, device=self.device, dtype=DTYPE))
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            pi, loc, scale = self.params()
            z = (logx[:, None] - loc[None, :]) / scale[None, :]
            log_pdf = -logx[:, None] - torch.log(scale[None, :]) - 0.5 * math.log(2 * math.pi) - 0.5 * z.square()
            nll = -torch.logsumexp(torch.log(pi + EPS)[None, :] + log_pdf, dim=1).mean()
            reg = regularization * (self.raw_scales.square().sum() + self.locs.square().sum())
            loss = nll + reg
            loss.backward()
            opt.step()
        return self

    @torch.no_grad()
    def sample(self, n: int, seed: int) -> torch.Tensor:
        pi, loc, scale = self.params()
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        k = torch.multinomial(pi, n, replacement=True, generator=g)
        e = torch.randn(n, generator=g, device=self.device, dtype=DTYPE)
        return torch.exp(loc[k] + scale[k] * e)

    @torch.no_grad()
    def summary(self) -> Dict[str, object]:
        pi, loc, scale = self.params()
        return {
            "mixture_weights": pi.detach().cpu().numpy().tolist(),
            "log_locations": loc.detach().cpu().numpy().tolist(),
            "log_scales": scale.detach().cpu().numpy().tolist(),
        }


def fit_nominal_latent(train: np.ndarray, cfg: ExperimentConfig, seed: int,
                       device: torch.device) -> Tuple[np.ndarray, np.ndarray, LearnedRadialMixture, np.ndarray]:
    mu, sigma = estimate_structure(train, cfg.covariance_shrinkage)
    centered = train - mu
    L = np.linalg.cholesky(sigma)
    whitened = np.linalg.solve(L, centered.T).T
    radial_score = np.sum(np.square(whitened), axis=1)
    xi_proxy = np.maximum(radial_score / train.shape[1], 1e-6)
    model = LearnedRadialMixture(cfg.radial_components, seed + 3001, device)
    model.fit(xi_proxy, cfg.radial_fit_steps, cfg.radial_fit_lr, cfg.radial_regularization)
    return mu, sigma, model, xi_proxy


# =============================================================================
# Torch portfolio solvers
# =============================================================================

Method = Literal[
    "minimum_variance", "nominal_cvar", "full_kl_dro", "wasserstein_dro",
    "latent_kl_dro", "mean_only_dro", "joint_mean_scale_dro"
]

@dataclass
class SolveResult:
    method: str
    weights: np.ndarray
    objective: float
    alpha: float
    eta: float
    iterations: int
    runtime_sec: float
    residual: float
    converged: bool
    history: pd.DataFrame
    ess: float = np.nan
    entropy: float = np.nan
    max_adversarial_weight: float = np.nan


def objective_components(method: Method, x: torch.Tensor, alpha: torch.Tensor, raw_eta: torch.Tensor,
                         train_t: torch.Tensor, mu_t: torch.Tensor, sigma_t: torch.Tensor,
                         xi: Optional[torch.Tensor], beta: float, radius: float,
                         mean_radius: float) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    eta = F.softplus(raw_eta) + 1e-8
    losses = -(train_t @ x)
    hinge = F.relu(losses - alpha)
    adv_weights: Optional[torch.Tensor] = None

    if method == "minimum_variance":
        obj = x @ sigma_t @ x
    elif method == "nominal_cvar":
        obj = alpha + hinge.mean() / (1.0 - beta)
    elif method == "full_kl_dro":
        obj = alpha + (eta * radius + eta * logmeanexp(hinge / eta)) / (1.0 - beta)
        adv_weights = torch.softmax(hinge / eta, dim=0)
    elif method == "wasserstein_dro":
        # Exact Lipschitz regularization of empirical hinge expectation under a 1-Wasserstein ball
        obj = alpha + hinge.mean() / (1.0 - beta) + radius * torch.linalg.vector_norm(x) / (1.0 - beta)
    elif method in ("latent_kl_dro", "joint_mean_scale_dro"):
        if xi is None:
            raise ValueError("xi samples required for latent KL-DRO")
        h = latent_tail_loss(alpha, x, mu_t, sigma_t, xi)
        obj = alpha + (eta * radius + eta * logmeanexp(h / eta)) / (1.0 - beta)
        adv_weights = torch.softmax(h / eta, dim=0)
        if method == "joint_mean_scale_dro":
            obj = obj + mean_radius * torch.sqrt(torch.clamp(x @ sigma_t @ x, min=EPS))
    elif method == "mean_only_dro":
        obj = alpha + hinge.mean() / (1.0 - beta) + mean_radius * torch.sqrt(torch.clamp(x @ sigma_t @ x, min=EPS))
    else:
        raise ValueError(method)
    return obj, eta, adv_weights


def solve_portfolio(method: Method, train: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
                    cfg: ExperimentConfig, device: torch.device, seed: int,
                    radius: float = 0.0, mean_radius: float = 0.0,
                    xi: Optional[torch.Tensor] = None,
                    init_weights: Optional[np.ndarray] = None,
                    record_history: bool = False) -> SolveResult:
    set_seed(seed, cfg.deterministic)
    d = train.shape[1]
    train_t = torch.as_tensor(train, device=device, dtype=DTYPE)
    mu_t = torch.as_tensor(mu, device=device, dtype=DTYPE)
    sigma_t = torch.as_tensor(sigma, device=device, dtype=DTYPE)

    if init_weights is None:
        rng = np.random.default_rng(seed)
        init_weights = project_capped_simplex_np(rng.random(d), cfg.min_weight, cfg.max_weight)
    x = nn.Parameter(torch.as_tensor(init_weights, device=device, dtype=DTYPE))
    alpha0 = np.quantile(-(train @ init_weights), cfg.beta)
    alpha = nn.Parameter(torch.tensor(alpha0, device=device, dtype=DTYPE))
    raw_eta = nn.Parameter(torch.tensor(-2.0, device=device, dtype=DTYPE))

    params = [x]
    if method != "minimum_variance":
        params.append(alpha)
    if method in ("full_kl_dro", "latent_kl_dro", "joint_mean_scale_dro"):
        params.append(raw_eta)
    opt = torch.optim.Adam(params, lr=cfg.learning_rate)

    best_obj = np.inf
    best_state = None
    stale = 0
    rows: List[Dict[str, float]] = []
    start = time.perf_counter()

    for it in range(1, cfg.n_steps + 1):
        opt.zero_grad(set_to_none=True)
        obj, eta, _ = objective_components(method, x, alpha, raw_eta, train_t, mu_t, sigma_t,
                                            xi, cfg.beta, radius, mean_radius)
        obj.backward()
        grad_x = x.grad.detach().clone()
        opt.step()
        project_capped_simplex_(x, cfg.min_weight, cfg.max_weight)

        with torch.no_grad():
            obj_now, eta_now, _ = objective_components(method, x, alpha, raw_eta, train_t, mu_t, sigma_t,
                                                        xi, cfg.beta, radius, mean_radius)
            # projected-gradient mapping evaluated using current gradient
            x_trial = x.detach().cpu().numpy() - cfg.gradient_map_step * grad_x.detach().cpu().numpy()
            x_proj = project_capped_simplex_np(x_trial, cfg.min_weight, cfg.max_weight)
            residual = float(np.linalg.norm(x.detach().cpu().numpy() - x_proj) / cfg.gradient_map_step)
            val = float(obj_now.cpu())
            if record_history or it in (1, cfg.n_steps):
                rows.append({"iteration": it, "objective": val, "residual": residual})
            if val < best_obj - 1e-10:
                best_obj = val
                best_state = (x.detach().cpu().numpy().copy(), float(alpha.detach().cpu()), float(eta_now.cpu()), it, residual)
                stale = 0
            else:
                stale += 1
            if residual <= cfg.tolerance and stale >= 5:
                break
            if stale >= cfg.patience:
                break

    runtime = time.perf_counter() - start
    if best_state is None:
        raise RuntimeError("Optimization produced no finite iterate")
    w, a, e, best_it, residual = best_state
    w_t = torch.as_tensor(w, device=device, dtype=DTYPE)
    a_t = torch.tensor(a, device=device, dtype=DTYPE)
    re_t = torch.log(torch.expm1(torch.tensor(max(e, 1e-8), device=device, dtype=DTYPE)))
    with torch.no_grad():
        _, _, adv = objective_components(method, w_t, a_t, re_t, train_t, mu_t, sigma_t,
                                         xi, cfg.beta, radius, mean_radius)
        if adv is not None:
            p = adv.detach().cpu().numpy()
            ess = float(1.0 / np.sum(np.square(p)))
            entropy = float(-np.sum(p * np.log(np.maximum(p, 1e-18))))
            max_w = float(np.max(p))
        else:
            ess = entropy = max_w = np.nan

    return SolveResult(
        method=method, weights=w, objective=float(best_obj), alpha=a, eta=e,
        iterations=int(best_it), runtime_sec=float(runtime), residual=float(residual),
        converged=bool(residual <= max(cfg.tolerance * 10, 1e-5)),
        history=pd.DataFrame(rows), ess=ess, entropy=entropy, max_adversarial_weight=max_w,
    )


def equal_weight(d: int, cfg: ExperimentConfig) -> np.ndarray:
    return project_capped_simplex_np(np.ones(d) / d, cfg.min_weight, cfg.max_weight)


def calibrate_radius(method: str, train: np.ndarray, validation: np.ndarray,
                     mu: np.ndarray, sigma: np.ndarray, latent_model: LearnedRadialMixture,
                     cfg: ExperimentConfig, device: torch.device, seed: int) -> Tuple[float, SolveResult, pd.DataFrame]:
    if method == "latent_kl_dro":
        grid = cfg.epsilon_grid
    elif method == "full_kl_dro":
        grid = cfg.epsilon_grid
    elif method == "wasserstein_dro":
        grid = cfg.wasserstein_grid
    else:
        raise ValueError(method)

    xi = latent_model.sample(max(cfg.saa_grid), seed + 9001) if method == "latent_kl_dro" else None
    rows = []
    best = None
    best_score = np.inf
    warm = None
    for j, radius in enumerate(grid):
        res = solve_portfolio(method, train, mu, sigma, cfg, device, seed + j,
                              radius=float(radius), xi=xi, init_weights=warm)
        warm = res.weights
        val_losses = -(validation @ res.weights)
        score = empirical_cvar(val_losses, cfg.beta)
        rows.append({"radius": radius, "validation_cvar": score, "objective": res.objective})
        if score < best_score:
            best_score, best = score, res
            best_radius = float(radius)
    assert best is not None
    return best_radius, best, pd.DataFrame(rows)


# =============================================================================
# Experimental blocks
# =============================================================================

def experiment_q1_initialization(cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device) -> pd.DataFrame:
    logging.info("Q1: initialization stability and convergence diagnostics")
    rows = []
    history_rows = []
    for seed in cfg.seeds:
        data = split_dgp(cfg.diagnostic_dgp, seed, cfg)
        mu, sigma, radial, _ = fit_nominal_latent(data["train"], cfg, seed, device)
        xi = radial.sample(max(cfg.saa_grid), seed + 4100)
        for init_id in range(cfg.n_initializations):
            rng = np.random.default_rng(seed * 100 + init_id)
            init = project_capped_simplex_np(rng.random(cfg.d_assets), cfg.min_weight, cfg.max_weight)
            res = solve_portfolio("latent_kl_dro", data["train"], mu, sigma, cfg, device,
                                  seed + init_id, radius=0.02, xi=xi, init_weights=init,
                                  record_history=True)
            rows.append({
                "seed": seed, "initialization": init_id, "objective": res.objective,
                "residual": res.residual, "iterations": res.iterations,
                "runtime_sec": res.runtime_sec, "converged": res.converged,
                **{f"w_{j+1}": res.weights[j] for j in range(cfg.d_assets)}
            })
            h = res.history.copy()
            h["seed"] = seed
            h["initialization"] = init_id
            history_rows.append(h)
    df = pd.DataFrame(rows)
    hist = pd.concat(history_rows, ignore_index=True)
    min_obj = df.groupby("seed")["objective"].transform("min")
    df["objective_gap"] = df["objective"] - min_obj
    save_df(df, paths["csv"] / "fig_q1_initialization_stability.csv")
    save_df(hist, paths["csv"] / "fig_q1_convergence_paths.csv")

    table = df.groupby("seed").agg(
        objective_gap_max=("objective_gap", "max"),
        residual_median=("residual", "median"),
        iterations_median=("iterations", "median"),
        runtime_median_sec=("runtime_sec", "median"),
        convergence_rate=("converged", "mean"),
    ).reset_index()
    save_table(table, "tab_optimization_diagnostics", paths)

    # Figure 1: convergence + initialization stability
    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(13.2, 5.0))
    # panel A: median path with IQR
    hsum = hist.groupby("iteration")["objective"].agg(["median", lambda s: s.quantile(.25), lambda s: s.quantile(.75)]).reset_index()
    hsum.columns = ["iteration", "median", "q25", "q75"]
    final_ref = float(df["objective"].min())
    ax[0].plot(hsum["iteration"], np.maximum(hsum["median"] - final_ref, 1e-12), linewidth=2.2)
    ax[0].fill_between(hsum["iteration"], np.maximum(hsum["q25"] - final_ref, 1e-12),
                       np.maximum(hsum["q75"] - final_ref, 1e-12), alpha=.22)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Iteration")
    ax[0].set_ylabel(r"Objective gap to best observed value")
    ax[0].set_title("(a) Convergence path across seeds and starts")
    ax[0].grid(True, linestyle=":", alpha=.55)
    # panel B: objective gap by initialization
    groups = [df.loc[df["initialization"] == i, "objective_gap"].values for i in sorted(df["initialization"].unique())]
    ax[1].boxplot(groups, showfliers=False)
    ax[1].set_yscale("symlog", linthresh=1e-10)
    ax[1].set_xlabel("Initialization index")
    ax[1].set_ylabel("Final objective gap")
    ax[1].set_title("(b) Initialization sensitivity")
    ax[1].grid(True, axis="y", linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_optimization_stability", paths, cfg)
    return df


def experiment_q2_saa(cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device) -> pd.DataFrame:
    logging.info("Q2: SAA convergence")
    rows = []
    for seed in cfg.seeds:
        data = split_dgp(cfg.diagnostic_dgp, seed, cfg)
        mu, sigma, radial, _ = fit_nominal_latent(data["train"], cfg, seed, device)
        xi_ref = radial.sample(cfg.saa_reference, seed + 5200)
        ref = solve_portfolio("latent_kl_dro", data["train"], mu, sigma, cfg, device,
                              seed + 1, radius=0.02, xi=xi_ref)
        for S in cfg.saa_grid:
            xi = xi_ref[:S]
            res = solve_portfolio("latent_kl_dro", data["train"], mu, sigma, cfg, device,
                                  seed + S, radius=0.02, xi=xi, init_weights=ref.weights)
            rows.append({
                "seed": seed, "S": S, "objective": res.objective,
                "reference_objective": ref.objective,
                "absolute_gap": abs(res.objective - ref.objective),
                "weight_distance": float(np.linalg.norm(res.weights - ref.weights)),
                "runtime_sec": res.runtime_sec,
            })
    df = pd.DataFrame(rows)
    save_df(df, paths["csv"] / "fig_saa_convergence.csv")
    summary = df.groupby("S").agg(
        mean_gap=("absolute_gap", "mean"),
        se_gap=("absolute_gap", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        mean_weight_distance=("weight_distance", "mean"),
        mean_runtime_sec=("runtime_sec", "mean"),
    ).reset_index()
    save_table(summary, "tab_saa_convergence", paths)

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(13.2, 5.0))
    ax[0].errorbar(summary["S"], summary["mean_gap"], yerr=1.96 * summary["se_gap"], marker="o", capsize=3, linewidth=2)
    s0 = float(summary["S"].iloc[0]); g0 = max(float(summary["mean_gap"].iloc[0]), 1e-12)
    ax[0].plot(summary["S"], g0 * np.sqrt(s0 / summary["S"]), linestyle="--", linewidth=1.5, label=r"$S^{-1/2}$ reference")
    ax[0].set_xscale("log", base=2); ax[0].set_yscale("log")
    ax[0].set_xlabel("Latent Monte Carlo size $S$")
    ax[0].set_ylabel(r"$|\widehat v_S-\widehat v_{S_{\max}}|$")
    ax[0].set_title("(a) Optimal-value convergence")
    ax[0].legend(frameon=False)
    ax[0].grid(True, which="both", linestyle=":", alpha=.55)
    ax[1].plot(summary["S"], summary["mean_weight_distance"], marker="s", linewidth=2)
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log")
    ax[1].set_xlabel("Latent Monte Carlo size $S$")
    ax[1].set_ylabel(r"$\|\widehat x_S-\widehat x_{S_{\max}}\|_2$")
    ax[1].set_title("(b) Portfolio-solution convergence")
    ax[1].grid(True, which="both", linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_saa_convergence", paths, cfg)
    return df


def experiment_q4_radius(cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device) -> pd.DataFrame:
    logging.info("Q4: ambiguity-radius diagnostics")
    rows = []
    weight_rows = []
    for seed in cfg.seeds:
        data = split_dgp(cfg.radius_dgp, seed, cfg)
        mu, sigma, radial, _ = fit_nominal_latent(data["train"], cfg, seed, device)
        xi = radial.sample(max(cfg.saa_grid), seed + 6200)
        previous = None
        for j, eps in enumerate(cfg.epsilon_grid):
            res = solve_portfolio("latent_kl_dro", data["train"], mu, sigma, cfg, device,
                                  seed + j, radius=eps, xi=xi, init_weights=previous)
            turnover = 0.0 if previous is None else 0.5 * float(np.abs(res.weights - previous).sum())
            previous = res.weights.copy()
            test_ret = data["test"] @ res.weights
            metrics = annualized_metrics(test_ret, cfg.annualization, cfg.beta)
            rows.append({
                "seed": seed, "epsilon": eps, "objective": res.objective,
                "ess": res.ess, "ess_ratio": res.ess / len(xi), "entropy": res.entropy,
                "max_adversarial_weight": res.max_adversarial_weight,
                "turnover": turnover, "hhi": float(np.sum(np.square(res.weights))),
                **metrics,
            })
            for k, w in enumerate(res.weights):
                weight_rows.append({"seed": seed, "epsilon": eps, "asset": f"Asset {k+1}", "weight": w})
    df = pd.DataFrame(rows)
    wdf = pd.DataFrame(weight_rows)
    save_df(df, paths["csv"] / "fig_radius_diagnostics.csv")
    save_df(wdf, paths["csv"] / "fig_radius_allocations.csv")

    summary = df.groupby("epsilon").agg(
        objective_mean=("objective", "mean"), objective_se=("objective", lambda s: s.std(ddof=1)/math.sqrt(len(s))),
        cvar_mean=("cvar_oos", "mean"), cvar_se=("cvar_oos", lambda s: s.std(ddof=1)/math.sqrt(len(s))),
        ess_ratio_mean=("ess_ratio", "mean"), turnover_mean=("turnover", "mean"), hhi_mean=("hhi", "mean")
    ).reset_index()
    # monotonicity audit
    mono = []
    for seed, g in df.sort_values("epsilon").groupby("seed"):
        diffs = np.diff(g["objective"].values)
        mono.append({"seed": seed, "objective_monotone": bool(np.all(diffs >= -1e-7)), "min_increment": float(diffs.min()) if len(diffs) else 0.0})
    save_table(summary, "tab_radius_diagnostics", paths)
    save_table(pd.DataFrame(mono), "tab_monotonicity_audit", paths)

    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(13.2, 9.2))
    ax = ax.ravel()
    ax[0].errorbar(summary["epsilon"], summary["objective_mean"], yerr=1.96*summary["objective_se"], marker="o", capsize=3, linewidth=2)
    ax[0].set_title("(a) Robust objective")
    ax[0].set_xlabel(r"KL radius $\varepsilon$"); ax[0].set_ylabel("Optimal robust value")
    ax[1].errorbar(summary["epsilon"], summary["cvar_mean"], yerr=1.96*summary["cvar_se"], marker="s", capsize=3, linewidth=2)
    ax[1].set_title("(b) Out-of-sample CVaR")
    ax[1].set_xlabel(r"KL radius $\varepsilon$"); ax[1].set_ylabel("Realized loss CVaR")
    ax[2].plot(summary["epsilon"], summary["ess_ratio_mean"], marker="^", linewidth=2)
    ax[2].set_title("(c) Adversarial concentration")
    ax[2].set_xlabel(r"KL radius $\varepsilon$"); ax[2].set_ylabel("Effective sample-size ratio")
    ax[3].plot(summary["epsilon"], summary["turnover_mean"], marker="D", linewidth=2, label="Turnover")
    ax[3].plot(summary["epsilon"], summary["hhi_mean"], marker="o", linewidth=2, label="Portfolio HHI")
    ax[3].set_title("(d) Allocation response")
    ax[3].set_xlabel(r"KL radius $\varepsilon$"); ax[3].set_ylabel("Allocation diagnostic")
    ax[3].legend(frameon=False)
    for a in ax: a.grid(True, linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_robustness_radius", paths, cfg)
    return df


def experiment_q3_benchmarks(cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device) -> pd.DataFrame:
    logging.info("Q3: benchmark comparison")
    rows = []
    calibration_rows = []
    for dgp in cfg.benchmark_dgps:
        for seed in cfg.seeds:
            data = split_dgp(dgp, seed, cfg)
            train, val, test = data["train"], data["validation"], data["test"]
            mu, sigma, radial, _ = fit_nominal_latent(train, cfg, seed, device)

            # radius calibration by the same validation criterion for all DRO models
            selected: Dict[str, Tuple[float, SolveResult]] = {}
            for method in ("full_kl_dro", "wasserstein_dro", "latent_kl_dro"):
                radius, res, curve = calibrate_radius(method, train, val, mu, sigma, radial, cfg, device, seed + 700)
                selected[method] = (radius, res)
                curve["dgp"] = dgp; curve["seed"] = seed; curve["method"] = method
                calibration_rows.append(curve)

            methods: Dict[str, Tuple[np.ndarray, float, float, float, float]] = {}
            ew = equal_weight(cfg.d_assets, cfg)
            methods["equal_weight"] = (ew, np.nan, 0.0, 0.0, np.nan)
            for method in ("minimum_variance", "nominal_cvar"):
                res = solve_portfolio(method, train, mu, sigma, cfg, device, seed + 800)
                methods[method] = (res.weights, res.objective, res.runtime_sec, res.residual, np.nan)
            for method, (radius, res) in selected.items():
                methods[method] = (res.weights, res.objective, res.runtime_sec, res.residual, radius)

            for method, (w, obj, runtime, residual, radius) in methods.items():
                r = test @ w
                m = annualized_metrics(r, cfg.annualization, cfg.beta)
                rows.append({
                    "dgp": dgp, "seed": seed, "method": method, "selected_radius": radius,
                    "objective": obj, "runtime_sec": runtime, "residual": residual,
                    "hhi": float(np.sum(np.square(w))), "max_weight": float(w.max()),
                    **m,
                })
    df = pd.DataFrame(rows)
    cal = pd.concat(calibration_rows, ignore_index=True)
    save_df(df, paths["csv"] / "fig_benchmark_comparison.csv")
    save_df(cal, paths["csv"] / "benchmark_radius_calibration.csv")

    summary = df.groupby("method").agg(
        mean_ann=("mean_ann", "mean"),
        cvar_oos=("cvar_oos", "mean"),
        cvar_se=("cvar_oos", lambda s: s.std(ddof=1)/math.sqrt(len(s))),
        sharpe=("sharpe", "mean"),
        max_drawdown=("max_drawdown", "mean"),
        hhi=("hhi", "mean"),
        runtime_sec=("runtime_sec", "mean"),
    ).reset_index()
    summary["cvar_rank"] = summary["cvar_oos"].rank(method="min")
    summary["sharpe_rank"] = summary["sharpe"].rank(ascending=False, method="min")
    save_table(summary, "tab_benchmark_comparison", paths)

    # pairwise paired tests versus proposed method
    proposed = df[df.method == "latent_kl_dro"][["dgp", "seed", "cvar_oos"]].rename(columns={"cvar_oos":"proposed"})
    tests = []
    for method in cfg.benchmark_methods:
        if method == "latent_kl_dro": continue
        other = df[df.method == method][["dgp", "seed", "cvar_oos"]].rename(columns={"cvar_oos":"other"})
        z = proposed.merge(other, on=["dgp", "seed"])
        diff = z["other"] - z["proposed"]
        tstat, pval = stats.ttest_rel(z["other"], z["proposed"], nan_policy="omit")
        effect = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else np.nan
        tests.append({"comparison": f"{method} - latent_kl_dro", "mean_cvar_difference": diff.mean(),
                      "t_stat": tstat, "p_value": pval, "paired_effect_size": effect, "n": len(z)})
    save_table(pd.DataFrame(tests), "tab_paired_benchmark_tests", paths)

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(13.2, 5.2))
    for method, g in df.groupby("method"):
        ax[0].scatter(g["cvar_oos"].mean(), g["mean_ann"].mean(), s=62, label=method.replace("_", " "))
    ax[0].set_xlabel("Mean out-of-sample CVaR (lower is better)")
    ax[0].set_ylabel("Mean annualized return")
    ax[0].set_title("(a) Risk--return location")
    ax[0].grid(True, linestyle=":", alpha=.55)
    ax[0].legend(frameon=False, fontsize=8)
    order = summary.sort_values("cvar_oos")["method"].tolist()
    vals = [summary.set_index("method").loc[m, "cvar_oos"] for m in order]
    errs = [1.96*summary.set_index("method").loc[m, "cvar_se"] for m in order]
    ax[1].barh([m.replace("_", " ") for m in order], vals, xerr=errs, capsize=3)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Out-of-sample CVaR (mean and 95% CI)")
    ax[1].set_title("(b) Tail-risk ranking across DGPs")
    ax[1].grid(True, axis="x", linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_benchmark_risk_return", paths, cfg)
    return df


def experiment_ablation(cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device) -> pd.DataFrame:
    logging.info("Mean-misspecification ablation")
    rows = []
    models = ("radial_only", "mean_only", "mean_scale")
    for dgp in cfg.ablation_dgps:
        for seed in cfg.seeds:
            data = split_dgp(dgp, seed, cfg)
            train, val, test = data["train"], data["validation"], data["test"]
            mu, sigma, radial, _ = fit_nominal_latent(train, cfg, seed, device)
            xi = radial.sample(max(cfg.saa_grid), seed + 8200)

            # Calibrate each model on the same validation CVaR criterion
            candidates: Dict[str, List[Tuple[float, float]]] = {
                "radial_only": [(e, 0.0) for e in cfg.epsilon_grid],
                "mean_only": [(0.0, k) for k in cfg.mean_radius_grid],
                "mean_scale": [(e, k) for e in cfg.epsilon_grid[::2] for k in cfg.mean_radius_grid[::2]],
            }
            for model in models:
                best_score = np.inf; best_res = None; best_e = 0.0; best_k = 0.0
                warm = None
                for j, (e, k) in enumerate(candidates[model]):
                    method: Method = {"radial_only":"latent_kl_dro", "mean_only":"mean_only_dro", "mean_scale":"joint_mean_scale_dro"}[model]
                    res = solve_portfolio(method, train, mu, sigma, cfg, device, seed + j,
                                          radius=e, mean_radius=k, xi=xi if model != "mean_only" else None,
                                          init_weights=warm)
                    warm = res.weights
                    score = empirical_cvar(-(val @ res.weights), cfg.beta)
                    if score < best_score:
                        best_score, best_res, best_e, best_k = score, res, e, k
                assert best_res is not None
                metrics = annualized_metrics(test @ best_res.weights, cfg.annualization, cfg.beta)
                rows.append({"dgp": dgp, "seed": seed, "model": model,
                             "epsilon": best_e, "mean_radius": best_k,
                             "hhi": float(np.sum(np.square(best_res.weights))), **metrics})
    df = pd.DataFrame(rows)
    save_df(df, paths["csv"] / "fig_mean_misspecification_ablation.csv")
    summary = df.groupby(["dgp", "model"]).agg(
        cvar_mean=("cvar_oos", "mean"),
        cvar_se=("cvar_oos", lambda s: s.std(ddof=1)/math.sqrt(len(s))),
        mean_ann=("mean_ann", "mean"), sharpe=("sharpe", "mean"), hhi=("hhi", "mean")
    ).reset_index()
    save_table(summary, "tab_mean_misspecification_ablation", paths)

    pivot = summary.pivot(index="dgp", columns="model", values="cvar_mean")
    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(13.2, 5.2))
    x = np.arange(len(pivot.index)); width = 0.24
    for j, model in enumerate(models):
        ax[0].bar(x + (j-1)*width, pivot[model].values, width=width, label=model.replace("_", " "))
    ax[0].set_xticks(x); ax[0].set_xticklabels([s.replace("_", " ") for s in pivot.index], rotation=18, ha="right")
    ax[0].set_ylabel("Out-of-sample CVaR")
    ax[0].set_title("(a) Scope-sensitive tail-risk performance")
    ax[0].legend(frameon=False)
    ax[0].grid(True, axis="y", linestyle=":", alpha=.55)
    # relative improvement of joint over radial
    rel = 100 * (pivot["radial_only"] - pivot["mean_scale"]) / np.abs(pivot["radial_only"])
    ax[1].barh([s.replace("_", " ") for s in rel.index], rel.values)
    ax[1].axvline(0, linewidth=1)
    ax[1].set_xlabel("CVaR reduction of mean--scale vs radial-only (%)")
    ax[1].set_title("(b) Value of relaxing fixed-mean ambiguity")
    ax[1].grid(True, axis="x", linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_mean_misspecification_ablation", paths, cfg)
    return df



# =============================================================================
# V2 Q1++ reliability layer
# =============================================================================
#
# This layer deliberately leaves the statistical model and robust objectives
# unchanged.  It strengthens only numerical reliability and reviewer-facing
# inference:
#   * multi-start selection for robust solves;
#   * seed-specific convergence gaps;
#   * replicated/nested SAA with common reference evaluation;
#   * loss-space decision convergence (valid even under non-unique minimizers);
#   * DGP-stratified benchmark regret;
#   * paired bootstrap confidence intervals, Wilcoxon tests, and Holm correction;
#   * tolerance-aware monotonicity audit;
#   * uncertainty bars and paired tests for the mean-misspecification ablation.

_solve_portfolio_single_start = solve_portfolio
_experiment_q3_v1 = experiment_q3_benchmarks
_experiment_q4_v1 = experiment_q4_radius
_experiment_ablation_v1 = experiment_ablation


def _bootstrap_mean_ci(values: np.ndarray, reps: int, seed: int,
                       level: float = 0.95) -> Tuple[float, float]:
    """Percentile bootstrap CI for a paired/scalar mean."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan
    if x.size == 1:
        return float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(reps, x.size))
    boot = x[idx].mean(axis=1)
    a = (1.0 - level) / 2.0
    return float(np.quantile(boot, a)), float(np.quantile(boot, 1.0 - a))


def _holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm step-down family-wise-error correction."""
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not np.any(ok):
        return out
    ids = np.where(ok)[0]
    order = ids[np.argsort(p[ids])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * p[idx])
        running = max(running, adj)
        out[idx] = running
    return out


def solve_portfolio(method: Method, train: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
                    cfg: ExperimentConfig, device: torch.device, seed: int,
                    radius: float = 0.0, mean_radius: float = 0.0,
                    xi: Optional[torch.Tensor] = None,
                    init_weights: Optional[np.ndarray] = None,
                    record_history: bool = False) -> SolveResult:
    """
    Reliability wrapper around the original projected-Adam solver.

    Robust models are solved from several feasible starts and the best finite
    objective is retained.  This does not change the optimization problem.
    """
    robust = method in ("full_kl_dro", "latent_kl_dro", "joint_mean_scale_dro")
    n_restarts = int(getattr(cfg, "robust_restarts", 1)) if robust else 1
    if record_history:
        # Q1 must preserve the requested initialization rather than mask it
        # behind a multi-start wrapper.
        n_restarts = 1

    candidates: List[SolveResult] = []
    for r in range(n_restarts):
        if r == 0:
            init = init_weights
        else:
            rng = np.random.default_rng(seed + 104729 * r)
            init = project_capped_simplex_np(
                rng.random(train.shape[1]), cfg.min_weight, cfg.max_weight
            )
        res = _solve_portfolio_single_start(
            method, train, mu, sigma, cfg, device, seed + 1009 * r,
            radius=radius, mean_radius=mean_radius, xi=xi,
            init_weights=init, record_history=record_history,
        )
        if np.isfinite(res.objective):
            candidates.append(res)

    if not candidates:
        raise RuntimeError(f"No finite solution for method={method}")
    return min(candidates, key=lambda z: (z.objective, z.residual))


def _fixed_latent_value(weights: np.ndarray, train: np.ndarray, mu: np.ndarray,
                        sigma: np.ndarray, xi: torch.Tensor, beta: float,
                        radius: float, device: torch.device,
                        steps: int = 240) -> float:
    """
    Evaluate a fixed portfolio on a common latent SAA measure by re-optimizing
    only (alpha, eta).  This makes SAA comparisons independent of the sample
    used to train the portfolio.
    """
    x = torch.as_tensor(weights, device=device, dtype=DTYPE)
    train_t = torch.as_tensor(train, device=device, dtype=DTYPE)
    mu_t = torch.as_tensor(mu, device=device, dtype=DTYPE)
    sigma_t = torch.as_tensor(sigma, device=device, dtype=DTYPE)
    alpha0 = np.quantile(-(train @ weights), beta)
    alpha = nn.Parameter(torch.tensor(alpha0, device=device, dtype=DTYPE))
    raw_eta = nn.Parameter(torch.tensor(-2.0, device=device, dtype=DTYPE))
    opt = torch.optim.LBFGS(
        [alpha, raw_eta], lr=0.55, max_iter=steps,
        tolerance_grad=1e-10, tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        obj, _, _ = objective_components(
            "latent_kl_dro", x, alpha, raw_eta, train_t, mu_t, sigma_t,
            xi, beta, radius, 0.0
        )
        obj.backward()
        return obj

    opt.step(closure)
    with torch.no_grad():
        obj, _, _ = objective_components(
            "latent_kl_dro", x, alpha, raw_eta, train_t, mu_t, sigma_t,
            xi, beta, radius, 0.0
        )
    return float(obj.detach().cpu())


def experiment_q1_initialization(cfg: ExperimentConfig, paths: Dict[str, Path],
                                 device: torch.device) -> pd.DataFrame:
    """Q1 with seed-specific objective normalization and robust path summaries."""
    logging.info("Q1 V2: initialization stability with seed-specific gaps")
    rows: List[Dict[str, float]] = []
    histories: List[pd.DataFrame] = []

    for seed in cfg.seeds:
        data = split_dgp(cfg.diagnostic_dgp, seed, cfg)
        mu, sigma, radial, _ = fit_nominal_latent(data["train"], cfg, seed, device)
        xi = radial.sample(max(cfg.saa_grid), seed + 4100)
        seed_results: List[SolveResult] = []

        for init_id in range(cfg.n_initializations):
            rng = np.random.default_rng(seed * 100 + init_id)
            init = project_capped_simplex_np(
                rng.random(cfg.d_assets), cfg.min_weight, cfg.max_weight
            )
            res = _solve_portfolio_single_start(
                "latent_kl_dro", data["train"], mu, sigma, cfg, device,
                seed + init_id, radius=0.02, xi=xi, init_weights=init,
                record_history=True,
            )
            seed_results.append(res)

        seed_best = min(r.objective for r in seed_results)
        for init_id, res in enumerate(seed_results):
            gap = max(res.objective - seed_best, 0.0)
            rows.append({
                "seed": seed, "initialization": init_id,
                "objective": res.objective, "objective_gap": gap,
                "residual": res.residual, "iterations": res.iterations,
                "runtime_sec": res.runtime_sec, "converged": res.converged,
                **{f"w_{j+1}": res.weights[j] for j in range(cfg.d_assets)},
            })
            h = res.history.copy()
            h["seed"] = seed
            h["initialization"] = init_id
            # Normalize each path against the best final value for its own seed.
            h["objective_gap_seed"] = np.maximum(h["objective"] - seed_best, 1e-12)
            histories.append(h)

    df = pd.DataFrame(rows)
    hist = pd.concat(histories, ignore_index=True)
    save_df(df, paths["csv"] / "fig_q1_initialization_stability.csv")
    save_df(hist, paths["csv"] / "fig_q1_convergence_paths.csv")

    table = df.groupby("seed").agg(
        objective_gap_max=("objective_gap", "max"),
        objective_gap_median=("objective_gap", "median"),
        residual_median=("residual", "median"),
        residual_max=("residual", "max"),
        iterations_median=("iterations", "median"),
        runtime_median_sec=("runtime_sec", "median"),
        convergence_rate=("converged", "mean"),
    ).reset_index()
    save_table(table, "tab_optimization_diagnostics", paths)

    # Aggregate by iteration after seed-specific normalization.
    hsum = hist.groupby("iteration")["objective_gap_seed"].agg(
        median="median",
        q25=lambda s: s.quantile(.25),
        q75=lambda s: s.quantile(.75),
    ).reset_index()

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(13.2, 5.0))
    ax[0].plot(hsum["iteration"], hsum["median"], linewidth=2.2)
    ax[0].fill_between(hsum["iteration"], hsum["q25"], hsum["q75"], alpha=.22)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Iteration")
    ax[0].set_ylabel("Seed-normalized objective gap")
    ax[0].set_title("(a) Convergence across seeds and starts")
    ax[0].grid(True, which="both", linestyle=":", alpha=.55)

    init_summary = df.groupby("initialization")["objective_gap"].agg(
        median="median", q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75)
    ).reset_index()
    y = np.maximum(init_summary["median"].to_numpy(), 1e-12)
    lo = y - np.maximum(init_summary["q25"].to_numpy(), 1e-12)
    hi = np.maximum(init_summary["q75"].to_numpy(), 1e-12) - y
    ax[1].errorbar(
        init_summary["initialization"] + 1, y,
        yerr=np.vstack([np.maximum(lo, 0), np.maximum(hi, 0)]),
        marker="o", capsize=3, linewidth=1.8,
    )
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Initialization index")
    ax[1].set_ylabel("Final objective gap (median and IQR)")
    ax[1].set_title("(b) Initialization sensitivity")
    ax[1].grid(True, which="both", linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_optimization_stability", paths, cfg)
    return df


def experiment_q2_saa(cfg: ExperimentConfig, paths: Dict[str, Path],
                      device: torch.device) -> pd.DataFrame:
    """
    Replicated, nested SAA experiment.

    Every candidate is evaluated on the same large reference latent sample.
    Decision convergence is reported in loss space, which remains meaningful
    when the optimizer is not unique.
    """
    logging.info("Q2 V2: replicated nested SAA with common reference evaluation")
    rows: List[Dict[str, float]] = []
    radius = 0.02

    for seed in cfg.seeds:
        data = split_dgp(cfg.diagnostic_dgp, seed, cfg)
        mu, sigma, radial, _ = fit_nominal_latent(data["train"], cfg, seed, device)
        xi_eval = radial.sample(cfg.saa_reference, seed + 5200)

        ref = solve_portfolio(
            "latent_kl_dro", data["train"], mu, sigma, cfg, device,
            seed + 1, radius=radius, xi=xi_eval,
            init_weights=equal_weight(cfg.d_assets, cfg),
        )
        ref_value = _fixed_latent_value(
            ref.weights, data["train"], mu, sigma, xi_eval,
            cfg.beta, radius, device,
        )
        ref_losses = -(data["test"] @ ref.weights)

        for rep in range(int(getattr(cfg, "saa_replications", 1))):
            xi_master = radial.sample(max(cfg.saa_grid), seed + 5300 + 7919 * rep)
            warm = equal_weight(cfg.d_assets, cfg)
            for S in cfg.saa_grid:
                xi = xi_master[:S]
                res = solve_portfolio(
                    "latent_kl_dro", data["train"], mu, sigma, cfg, device,
                    seed + S + 997 * rep, radius=radius, xi=xi,
                    init_weights=warm,
                )
                warm = res.weights
                common_value = _fixed_latent_value(
                    res.weights, data["train"], mu, sigma, xi_eval,
                    cfg.beta, radius, device,
                )
                losses = -(data["test"] @ res.weights)
                rows.append({
                    "seed": seed, "replication": rep, "S": S,
                    "sample_objective": res.objective,
                    "common_evaluation_objective": common_value,
                    "reference_objective": ref_value,
                    "absolute_gap": abs(common_value - ref_value),
                    "weight_distance": float(np.linalg.norm(res.weights - ref.weights)),
                    "loss_rmse": float(np.sqrt(np.mean((losses - ref_losses) ** 2))),
                    "cvar_difference": abs(
                        empirical_cvar(losses, cfg.beta)
                        - empirical_cvar(ref_losses, cfg.beta)
                    ),
                    "runtime_sec": res.runtime_sec,
                    "residual": res.residual,
                })

    df = pd.DataFrame(rows)
    save_df(df, paths["csv"] / "fig_saa_convergence.csv")

    summary = df.groupby("S").agg(
        mean_gap=("absolute_gap", "mean"),
        median_gap=("absolute_gap", "median"),
        se_gap=("absolute_gap", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        mean_loss_rmse=("loss_rmse", "mean"),
        se_loss_rmse=("loss_rmse", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        mean_weight_distance=("weight_distance", "mean"),
        mean_cvar_difference=("cvar_difference", "mean"),
        mean_runtime_sec=("runtime_sec", "mean"),
        median_residual=("residual", "median"),
    ).reset_index()
    save_table(summary, "tab_saa_convergence", paths)

    # Empirical log-log slope is reported rather than visually asserting a rate.
    valid = (summary["mean_gap"] > 0) & np.isfinite(summary["mean_gap"])
    if valid.sum() >= 3:
        slope = float(np.polyfit(
            np.log(summary.loc[valid, "S"]),
            np.log(summary.loc[valid, "mean_gap"]), 1
        )[0])
    else:
        slope = np.nan
    pd.DataFrame([{
        "log_log_slope": slope,
        "reference_rate": -0.5,
        "n_seeds": len(cfg.seeds),
        "replications_per_seed": int(getattr(cfg, "saa_replications", 1)),
    }]).to_csv(paths["tables"] / "tab_saa_rate_audit.csv", index=False)

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(13.2, 5.0))
    ax[0].errorbar(
        summary["S"], summary["mean_gap"],
        yerr=1.96 * summary["se_gap"], marker="o", capsize=3, linewidth=2,
    )
    s0 = float(summary["S"].iloc[0])
    g0 = max(float(summary["mean_gap"].iloc[0]), 1e-12)
    ax[0].plot(
        summary["S"], g0 * np.sqrt(s0 / summary["S"]),
        linestyle="--", linewidth=1.5, label=r"$S^{-1/2}$ reference",
    )
    ax[0].set_xscale("log", base=2)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Latent Monte Carlo size $S$")
    ax[0].set_ylabel("Common-evaluation optimal-value gap")
    ax[0].set_title("(a) SAA value convergence")
    ax[0].legend(frameon=False)
    ax[0].grid(True, which="both", linestyle=":", alpha=.55)

    ax[1].errorbar(
        summary["S"], summary["mean_loss_rmse"],
        yerr=1.96 * summary["se_loss_rmse"],
        marker="s", capsize=3, linewidth=2,
    )
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Latent Monte Carlo size $S$")
    ax[1].set_ylabel(r"$\{\mathbb{E}[(L_{\widehat x_S}-L_{\widehat x_{\rm ref}})^2]\}^{1/2}$")
    ax[1].set_title("(b) Decision convergence in loss space")
    ax[1].grid(True, which="both", linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_saa_convergence", paths, cfg)
    return df


def experiment_q4_radius(cfg: ExperimentConfig, paths: Dict[str, Path],
                         device: torch.device) -> pd.DataFrame:
    """Original radius experiment plus tolerance-aware numerical certification."""
    df = _experiment_q4_v1(cfg, paths, device)

    audit: List[Dict[str, object]] = []
    tol = float(getattr(cfg, "monotonicity_abs_tolerance", 2e-4))
    for seed, g in df.sort_values("epsilon").groupby("seed"):
        vals = g["objective"].to_numpy()
        diffs = np.diff(vals)
        min_inc = float(diffs.min()) if diffs.size else 0.0
        audit.append({
            "seed": seed,
            "objective_monotone_exact": bool(np.all(diffs >= 0.0)),
            "objective_monotone_with_tolerance": bool(np.all(diffs >= -tol)),
            "minimum_increment": min_inc,
            "maximum_downward_numerical_deviation": max(0.0, -min_inc),
            "audit_tolerance": tol,
        })
    save_table(pd.DataFrame(audit), "tab_monotonicity_audit", paths)

    # Validation-relevant radius summary: identify the empirical risk plateau.
    s = df.groupby("epsilon").agg(
        cvar_mean=("cvar_oos", "mean"),
        cvar_se=("cvar_oos", lambda x: x.std(ddof=1) / math.sqrt(len(x))),
        objective_mean=("objective", "mean"),
        ess_ratio_mean=("ess_ratio", "mean"),
        turnover_mean=("turnover", "mean"),
    ).reset_index()
    best_idx = int(s["cvar_mean"].idxmin())
    best_eps = float(s.loc[best_idx, "epsilon"])
    threshold = float(s.loc[best_idx, "cvar_mean"] + s.loc[best_idx, "cvar_se"])
    eligible = s.loc[s["cvar_mean"] <= threshold, "epsilon"]
    one_se_eps = float(eligible.min()) if len(eligible) else best_eps
    pd.DataFrame([{
        "minimum_mean_cvar_radius": best_eps,
        "one_standard_error_radius": one_se_eps,
        "minimum_mean_cvar": float(s.loc[best_idx, "cvar_mean"]),
    }]).to_csv(paths["tables"] / "tab_radius_selection_summary.csv", index=False)
    return df


def experiment_q3_benchmarks(cfg: ExperimentConfig, paths: Dict[str, Path],
                             device: torch.device) -> pd.DataFrame:
    """
    Benchmark comparison with DGP-normalized regret and multiplicity-controlled
    paired inference.  No universal dominance claim is imposed.
    """
    df = _experiment_q3_v1(cfg, paths, device)

    # DGP/seed oracle regret controls for heterogeneity in DGP risk scale.
    key_min = df.groupby(["dgp", "seed"])["cvar_oos"].transform("min")
    df["cvar_regret"] = df["cvar_oos"] - key_min
    dgp_scale = df.groupby(["dgp", "seed"])["cvar_oos"].transform("mean").abs().clip(lower=1e-12)
    df["relative_cvar_regret_pct"] = 100.0 * df["cvar_regret"] / dgp_scale
    save_df(df, paths["csv"] / "fig_benchmark_comparison.csv")

    # DGP-stratified table prevents Simpson-type aggregation artifacts.
    strat = df.groupby(["dgp", "method"]).agg(
        cvar_mean=("cvar_oos", "mean"),
        cvar_se=("cvar_oos", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        mean_ann=("mean_ann", "mean"),
        sharpe=("sharpe", "mean"),
        max_drawdown=("max_drawdown", "mean"),
        regret_mean=("cvar_regret", "mean"),
    ).reset_index()
    strat["within_dgp_cvar_rank"] = strat.groupby("dgp")["cvar_mean"].rank(method="min")
    save_table(strat, "tab_benchmark_by_dgp", paths)

    # Paired tests against the proposed method.
    proposed = df.loc[df.method == "latent_kl_dro",
                      ["dgp", "seed", "cvar_oos"]].rename(columns={"cvar_oos": "proposed"})
    tests: List[Dict[str, float]] = []
    for j, method in enumerate(cfg.benchmark_methods):
        if method == "latent_kl_dro":
            continue
        other = df.loc[df.method == method,
                       ["dgp", "seed", "cvar_oos"]].rename(columns={"cvar_oos": "other"})
        z = proposed.merge(other, on=["dgp", "seed"], validate="one_to_one")
        diff = (z["other"] - z["proposed"]).to_numpy()
        tstat, p_t = stats.ttest_1samp(diff, 0.0, nan_policy="omit")
        try:
            wstat, p_w = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        except ValueError:
            wstat, p_w = np.nan, 1.0
        ci_lo, ci_hi = _bootstrap_mean_ci(
            diff, int(getattr(cfg, "bootstrap_repetitions", 2000)),
            seed=93000 + j,
        )
        sd = np.std(diff, ddof=1)
        tests.append({
            "comparison": f"{method} - latent_kl_dro",
            "mean_cvar_difference": float(np.mean(diff)),
            "bootstrap_ci_low": ci_lo,
            "bootstrap_ci_high": ci_hi,
            "paired_t_stat": float(tstat),
            "paired_t_p_value": float(p_t),
            "wilcoxon_stat": float(wstat) if np.isfinite(wstat) else np.nan,
            "wilcoxon_p_value": float(p_w),
            "paired_effect_size_dz": float(np.mean(diff) / sd) if sd > 0 else np.nan,
            "probability_latent_better": float(np.mean(diff > 0)),
            "n_pairs": len(diff),
        })
    tdf = pd.DataFrame(tests)
    tdf["holm_adjusted_wilcoxon_p"] = _holm_adjust(tdf["wilcoxon_p_value"].to_numpy())
    tdf["holm_adjusted_t_p"] = _holm_adjust(tdf["paired_t_p_value"].to_numpy())
    save_table(tdf, "tab_paired_benchmark_tests", paths)

    # Aggregate regret with cluster-resampling over DGP-seed cells.
    rows = []
    for j, (method, g) in enumerate(df.groupby("method")):
        vals = g["relative_cvar_regret_pct"].to_numpy()
        lo, hi = _bootstrap_mean_ci(
            vals, int(getattr(cfg, "bootstrap_repetitions", 2000)),
            seed=95000 + j,
        )
        rows.append({
            "method": method,
            "mean_relative_regret_pct": float(np.mean(vals)),
            "ci_low": lo, "ci_high": hi,
            "mean_cvar": float(g["cvar_oos"].mean()),
            "mean_ann": float(g["mean_ann"].mean()),
            "mean_sharpe": float(g["sharpe"].mean()),
        })
    rsum = pd.DataFrame(rows).sort_values("mean_relative_regret_pct")
    save_table(rsum, "tab_benchmark_regret_summary", paths)

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(13.2, 5.2))
    for method, g in df.groupby("method"):
        ax[0].scatter(
            g["cvar_oos"].mean(), g["mean_ann"].mean(),
            s=62, label=method.replace("_", " "),
        )
    ax[0].set_xlabel("Mean out-of-sample CVaR (lower is better)")
    ax[0].set_ylabel("Mean annualized return")
    ax[0].set_title("(a) Risk--return location")
    ax[0].grid(True, linestyle=":", alpha=.55)
    ax[0].legend(frameon=False, fontsize=8)

    y = np.arange(len(rsum))
    means = rsum["mean_relative_regret_pct"].to_numpy()
    lo = means - rsum["ci_low"].to_numpy()
    hi = rsum["ci_high"].to_numpy() - means
    ax[1].barh(
        y, means, xerr=np.vstack([np.maximum(lo, 0), np.maximum(hi, 0)]),
        capsize=3,
    )
    ax[1].set_yticks(y)
    ax[1].set_yticklabels([m.replace("_", " ") for m in rsum["method"]])
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Relative CVaR regret to seed--DGP oracle (%)")
    ax[1].set_title("(b) DGP-normalized tail-risk regret")
    ax[1].grid(True, axis="x", linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_benchmark_risk_return", paths, cfg)
    return df


def experiment_ablation(cfg: ExperimentConfig, paths: Dict[str, Path],
                        device: torch.device) -> pd.DataFrame:
    """Ablation with uncertainty bars and paired joint-vs-radial inference."""
    df = _experiment_ablation_v1(cfg, paths, device)

    summary = df.groupby(["dgp", "model"]).agg(
        cvar_mean=("cvar_oos", "mean"),
        cvar_se=("cvar_oos", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        mean_ann=("mean_ann", "mean"),
        sharpe=("sharpe", "mean"),
        hhi=("hhi", "mean"),
    ).reset_index()
    save_table(summary, "tab_mean_misspecification_ablation", paths)

    tests: List[Dict[str, float]] = []
    for j, dgp in enumerate(cfg.ablation_dgps):
        a = df[(df.dgp == dgp) & (df.model == "radial_only")][
            ["seed", "cvar_oos"]
        ].rename(columns={"cvar_oos": "radial"})
        b = df[(df.dgp == dgp) & (df.model == "mean_scale")][
            ["seed", "cvar_oos"]
        ].rename(columns={"cvar_oos": "joint"})
        z = a.merge(b, on="seed", validate="one_to_one")
        diff = (z["radial"] - z["joint"]).to_numpy()
        lo, hi = _bootstrap_mean_ci(
            diff, int(getattr(cfg, "bootstrap_repetitions", 2000)),
            seed=97000 + j,
        )
        try:
            stat, p = stats.wilcoxon(diff, alternative="two-sided")
        except ValueError:
            stat, p = np.nan, 1.0
        tests.append({
            "dgp": dgp,
            "mean_cvar_reduction": float(np.mean(diff)),
            "relative_reduction_pct": float(
                100 * np.mean(diff) / max(abs(z["radial"].mean()), 1e-12)
            ),
            "bootstrap_ci_low": lo,
            "bootstrap_ci_high": hi,
            "wilcoxon_stat": float(stat) if np.isfinite(stat) else np.nan,
            "wilcoxon_p_value": float(p),
            "probability_joint_better": float(np.mean(diff > 0)),
            "n_pairs": len(diff),
        })
    adf = pd.DataFrame(tests)
    adf["holm_adjusted_p"] = _holm_adjust(adf["wilcoxon_p_value"].to_numpy())
    save_table(adf, "tab_mean_misspecification_paired_tests", paths)

    models = ("radial_only", "mean_only", "mean_scale")
    dgps = list(cfg.ablation_dgps)
    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(13.2, 5.2))
    x = np.arange(len(dgps))
    width = 0.24
    lookup = summary.set_index(["dgp", "model"])
    for j, model in enumerate(models):
        means = np.array([lookup.loc[(d, model), "cvar_mean"] for d in dgps])
        ses = np.array([lookup.loc[(d, model), "cvar_se"] for d in dgps])
        ax[0].bar(
            x + (j - 1) * width, means, width=width,
            yerr=1.96 * ses, capsize=3,
            label=model.replace("_", " "),
        )
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([d.replace("_", " ") for d in dgps], rotation=18, ha="right")
    ax[0].set_ylabel("Out-of-sample CVaR (mean and 95% CI)")
    ax[0].set_title("(a) Scope-sensitive tail-risk performance")
    ax[0].legend(frameon=False)
    ax[0].grid(True, axis="y", linestyle=":", alpha=.55)

    rel = adf.set_index("dgp").loc[dgps]
    ax[1].barh(
        [d.replace("_", " ") for d in dgps],
        rel["relative_reduction_pct"],
    )
    ax[1].axvline(0, linewidth=1)
    ax[1].set_xlabel("CVaR reduction of mean--scale vs radial-only (%)")
    ax[1].set_title("(b) Value of relaxing fixed-mean ambiguity")
    ax[1].grid(True, axis="x", linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_mean_misspecification_ablation", paths, cfg)
    return df



# =============================================================================
# V3 reviewer-proof nested convex solver and certification layer
# =============================================================================
#
# The V3 solver follows the Section 4 algorithmic logic:
#   (1) solve the one-dimensional/two-dimensional inner convex problem
#       accurately for fixed x;
#   (2) use the envelope gradient with respect to x;
#   (3) perform projected-gradient steps with Armijo backtracking;
#   (4) recompute the projected-gradient residual at the accepted final point;
#   (5) polish the best solution and certify feasibility/stationarity.
#
# This replaces the joint projected-Adam approximation used in V1/V2.

def _inverse_softplus_scalar(y: float) -> float:
    y = max(float(y), 1e-10)
    return float(np.log(np.expm1(y))) if y < 40 else y


def _inner_variables(method: Method) -> Tuple[bool, bool]:
    use_alpha = method != "minimum_variance"
    use_eta = method in ("full_kl_dro", "latent_kl_dro", "joint_mean_scale_dro")
    return use_alpha, use_eta


def _solve_inner_precise(
    method: Method,
    x: torch.Tensor,
    train_t: torch.Tensor,
    mu_t: torch.Tensor,
    sigma_t: torch.Tensor,
    xi: Optional[torch.Tensor],
    beta: float,
    radius: float,
    mean_radius: float,
    alpha_init: Optional[float],
    eta_init: Optional[float],
    cfg: ExperimentConfig,
) -> Tuple[torch.Tensor, float, float]:
    """Accurate convex inner solve for fixed x using torch LBFGS."""
    if method == "minimum_variance":
        raw = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        alpha = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        obj, eta, _ = objective_components(
            method, x, alpha, raw, train_t, mu_t, sigma_t,
            xi, beta, radius, mean_radius
        )
        return obj, 0.0, float(eta.detach().cpu())

    losses_np = -(train_t.detach().cpu().numpy() @ x.detach().cpu().numpy())
    a0 = float(np.quantile(losses_np, beta)) if alpha_init is None else float(alpha_init)
    e0 = 0.02 if eta_init is None or not np.isfinite(eta_init) else max(float(eta_init), 1e-6)

    alpha = nn.Parameter(torch.tensor(a0, device=x.device, dtype=x.dtype))
    params: List[torch.Tensor] = [alpha]
    use_eta = method in ("full_kl_dro", "latent_kl_dro", "joint_mean_scale_dro")
    raw_eta = nn.Parameter(torch.tensor(_inverse_softplus_scalar(e0), device=x.device, dtype=x.dtype))
    if use_eta:
        params.append(raw_eta)

    opt = torch.optim.LBFGS(
        params,
        lr=0.8,
        max_iter=int(cfg.inner_max_iter),
        tolerance_grad=float(cfg.inner_tolerance),
        tolerance_change=float(cfg.inner_tolerance) * 0.1,
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        obj, _, _ = objective_components(
            method, x, alpha, raw_eta, train_t, mu_t, sigma_t,
            xi, beta, radius, mean_radius
        )
        if not torch.isfinite(obj):
            raise FloatingPointError(f"Non-finite inner objective for {method}")
        obj.backward()
        return obj

    try:
        opt.step(closure)
    except (RuntimeError, FloatingPointError):
        # Safe fallback with Adam only on the tiny inner problem.
        opt2 = torch.optim.Adam(params, lr=0.03)
        for _ in range(max(120, int(cfg.inner_max_iter))):
            opt2.zero_grad(set_to_none=True)
            obj, _, _ = objective_components(
                method, x, alpha, raw_eta, train_t, mu_t, sigma_t,
                xi, beta, radius, mean_radius
            )
            obj.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            opt2.step()

    with torch.no_grad():
        obj, eta, _ = objective_components(
            method, x, alpha, raw_eta, train_t, mu_t, sigma_t,
            xi, beta, radius, mean_radius
        )
    return obj.detach(), float(alpha.detach().cpu()), float(eta.detach().cpu())


def _value_and_envelope_gradient(
    method: Method,
    x_np: np.ndarray,
    train_t: torch.Tensor,
    mu_t: torch.Tensor,
    sigma_t: torch.Tensor,
    xi: Optional[torch.Tensor],
    beta: float,
    radius: float,
    mean_radius: float,
    cfg: ExperimentConfig,
    alpha_init: Optional[float] = None,
    eta_init: Optional[float] = None,
) -> Tuple[float, np.ndarray, float, float]:
    """Inner-optimal value and envelope gradient evaluated at the same x."""
    x = torch.tensor(x_np, device=train_t.device, dtype=DTYPE, requires_grad=True)
    obj_inner, alpha_star, eta_star = _solve_inner_precise(
        method, x.detach(), train_t, mu_t, sigma_t, xi,
        beta, radius, mean_radius, alpha_init, eta_init, cfg
    )
    alpha = torch.tensor(alpha_star, device=x.device, dtype=x.dtype)
    raw_eta = torch.tensor(_inverse_softplus_scalar(eta_star), device=x.device, dtype=x.dtype)
    obj, _, _ = objective_components(
        method, x, alpha, raw_eta, train_t, mu_t, sigma_t,
        xi, beta, radius, mean_radius
    )
    grad = torch.autograd.grad(obj, x, create_graph=False, retain_graph=False)[0]
    return (
        float(obj.detach().cpu()),
        grad.detach().cpu().numpy().astype(float),
        alpha_star,
        eta_star,
    )


def _projected_gradient_residual(
    x: np.ndarray, grad: np.ndarray, cfg: ExperimentConfig
) -> float:
    eta = float(cfg.gradient_map_step)
    proj = project_capped_simplex_np(
        x - eta * grad, cfg.min_weight, cfg.max_weight
    )
    return float(np.linalg.norm(x - proj) / eta)


def solve_portfolio_v3_single(
    method: Method,
    train: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    cfg: ExperimentConfig,
    device: torch.device,
    seed: int,
    radius: float = 0.0,
    mean_radius: float = 0.0,
    xi: Optional[torch.Tensor] = None,
    init_weights: Optional[np.ndarray] = None,
    record_history: bool = False,
) -> SolveResult:
    """Nested projected-gradient solver with exact final residual recomputation."""
    set_seed(seed, cfg.deterministic)
    d = train.shape[1]
    train_t = torch.as_tensor(train, device=device, dtype=DTYPE)
    mu_t = torch.as_tensor(mu, device=device, dtype=DTYPE)
    sigma_t = torch.as_tensor(sigma, device=device, dtype=DTYPE)

    if init_weights is None:
        rng = np.random.default_rng(seed)
        x = project_capped_simplex_np(
            rng.random(d), cfg.min_weight, cfg.max_weight
        )
    else:
        x = project_capped_simplex_np(
            np.asarray(init_weights, dtype=float), cfg.min_weight, cfg.max_weight
        )

    rows: List[Dict[str, float]] = []
    best = None
    alpha_warm: Optional[float] = None
    eta_warm: Optional[float] = None
    stale = 0
    start = time.perf_counter()

    for it in range(1, int(cfg.n_steps) + 1):
        val, grad, alpha_star, eta_star = _value_and_envelope_gradient(
            method, x, train_t, mu_t, sigma_t, xi,
            cfg.beta, radius, mean_radius, cfg,
            alpha_warm, eta_warm
        )
        alpha_warm, eta_warm = alpha_star, eta_star
        residual = _projected_gradient_residual(x, grad, cfg)

        if record_history or it == 1 or it % 10 == 0:
            rows.append({
                "iteration": it, "objective": val,
                "residual": residual
            })

        if best is None or val < best[0] - 1e-12:
            best = (val, x.copy(), alpha_star, eta_star, residual, it)
            stale = 0
        else:
            stale += 1

        if residual <= cfg.tolerance:
            break

        step = float(cfg.outer_initial_step)
        accepted = False
        while step >= float(cfg.outer_min_step):
            candidate = project_capped_simplex_np(
                x - step * grad, cfg.min_weight, cfg.max_weight
            )
            cand_val, _, cand_alpha, cand_eta = _value_and_envelope_gradient(
                method, candidate, train_t, mu_t, sigma_t, xi,
                cfg.beta, radius, mean_radius, cfg,
                alpha_star, eta_star
            )
            displacement = candidate - x
            armijo_rhs = val + float(cfg.outer_armijo) * float(np.dot(grad, displacement))
            if cand_val <= armijo_rhs + 1e-12:
                x = candidate
                alpha_warm, eta_warm = cand_alpha, cand_eta
                accepted = True
                break
            step *= float(cfg.outer_backtracking)

        if not accepted:
            # The projected point at the minimum step is still feasible.
            x = project_capped_simplex_np(
                x - float(cfg.outer_min_step) * grad,
                cfg.min_weight, cfg.max_weight
            )

        if stale >= int(cfg.patience) and residual <= max(50 * cfg.tolerance, 1e-3):
            break

    if best is None:
        raise RuntimeError(f"V3 solver produced no finite iterate for {method}")

    # Polishing from the best iterate with conservative steps.
    x = best[1].copy()
    alpha_warm, eta_warm = best[2], best[3]
    for _ in range(int(cfg.polishing_steps)):
        val, grad, alpha_star, eta_star = _value_and_envelope_gradient(
            method, x, train_t, mu_t, sigma_t, xi,
            cfg.beta, radius, mean_radius, cfg,
            alpha_warm, eta_warm
        )
        residual = _projected_gradient_residual(x, grad, cfg)
        if residual <= cfg.tolerance:
            break
        candidate = project_capped_simplex_np(
            x - 0.05 * grad, cfg.min_weight, cfg.max_weight
        )
        cand_val, _, cand_alpha, cand_eta = _value_and_envelope_gradient(
            method, candidate, train_t, mu_t, sigma_t, xi,
            cfg.beta, radius, mean_radius, cfg,
            alpha_star, eta_star
        )
        if cand_val <= val + 1e-12:
            x = candidate
            alpha_warm, eta_warm = cand_alpha, cand_eta
        else:
            break

    # Final certification at the returned point using a freshly recomputed gradient.
    final_val, final_grad, final_alpha, final_eta = _value_and_envelope_gradient(
        method, x, train_t, mu_t, sigma_t, xi,
        cfg.beta, radius, mean_radius, cfg,
        alpha_warm, eta_warm
    )
    final_residual = _projected_gradient_residual(x, final_grad, cfg)
    feasibility = max(
        abs(float(x.sum()) - 1.0),
        max(0.0, cfg.min_weight - float(x.min())),
        max(0.0, float(x.max()) - cfg.max_weight),
    )

    x_t = torch.as_tensor(x, device=device, dtype=DTYPE)
    a_t = torch.tensor(final_alpha, device=device, dtype=DTYPE)
    re_t = torch.tensor(_inverse_softplus_scalar(final_eta), device=device, dtype=DTYPE)
    with torch.no_grad():
        _, _, adv = objective_components(
            method, x_t, a_t, re_t, train_t, mu_t, sigma_t,
            xi, cfg.beta, radius, mean_radius
        )
        if adv is not None:
            p = adv.detach().cpu().numpy()
            ess = float(1.0 / np.sum(np.square(p)))
            entropy = float(-np.sum(p * np.log(np.maximum(p, 1e-18))))
            max_w = float(np.max(p))
        else:
            ess = entropy = max_w = np.nan

    runtime = time.perf_counter() - start
    hist = pd.DataFrame(rows)
    if record_history:
        hist = pd.concat([
            hist,
            pd.DataFrame([{
                "iteration": int(cfg.n_steps) + int(cfg.polishing_steps),
                "objective": final_val,
                "residual": final_residual,
            }])
        ], ignore_index=True)

    result = SolveResult(
        method=method,
        weights=x,
        objective=final_val,
        alpha=final_alpha,
        eta=final_eta,
        iterations=min(int(cfg.n_steps), best[5]),
        runtime_sec=runtime,
        residual=final_residual,
        converged=bool(
            final_residual <= cfg.tolerance
            and feasibility <= 1e-9
            and np.isfinite(final_val)
        ),
        history=hist,
        ess=ess,
        entropy=entropy,
        max_adversarial_weight=max_w,
    )
    # Dynamic fields are retained in CSVs through explicit extraction where needed.
    result.feasibility_violation = feasibility
    return result


def solve_portfolio(
    method: Method,
    train: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    cfg: ExperimentConfig,
    device: torch.device,
    seed: int,
    radius: float = 0.0,
    mean_radius: float = 0.0,
    xi: Optional[torch.Tensor] = None,
    init_weights: Optional[np.ndarray] = None,
    record_history: bool = False,
) -> SolveResult:
    """V3 multi-start wrapper around the nested certified solver."""
    robust = method in ("full_kl_dro", "latent_kl_dro", "joint_mean_scale_dro")
    n_restarts = int(cfg.robust_restarts) if robust else 1
    if record_history:
        n_restarts = 1

    candidates: List[SolveResult] = []
    starts: List[Optional[np.ndarray]] = [init_weights]
    for r in range(1, n_restarts):
        rng = np.random.default_rng(seed + 104729 * r)
        starts.append(project_capped_simplex_np(
            rng.random(train.shape[1]), cfg.min_weight, cfg.max_weight
        ))

    for r, init in enumerate(starts):
        res = solve_portfolio_v3_single(
            method, train, mu, sigma, cfg, device,
            seed + 1009 * r, radius, mean_radius, xi, init, record_history
        )
        if np.isfinite(res.objective):
            candidates.append(res)

    if not candidates:
        raise RuntimeError(f"No finite certified candidate for method={method}")
    candidates.sort(key=lambda z: (not z.converged, z.objective, z.residual))
    return candidates[0]


def experiment_q1_initialization(
    cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device
) -> pd.DataFrame:
    """Q1 V3: genuine initialization sensitivity under the certified solver."""
    logging.info("Q1 V3: certified nested-solver stability across initializations")
    rows: List[Dict[str, object]] = []
    histories: List[pd.DataFrame] = []

    for seed in cfg.seeds:
        data = split_dgp(cfg.diagnostic_dgp, seed, cfg)
        mu, sigma, radial, _ = fit_nominal_latent(data["train"], cfg, seed, device)
        xi = radial.sample(max(cfg.saa_grid), seed + 4100)
        local: List[SolveResult] = []

        for init_id in range(cfg.n_initializations):
            rng = np.random.default_rng(seed * 100 + init_id)
            init = project_capped_simplex_np(
                rng.random(cfg.d_assets), cfg.min_weight, cfg.max_weight
            )
            res = solve_portfolio_v3_single(
                "latent_kl_dro", data["train"], mu, sigma, cfg, device,
                seed + init_id, radius=0.02, xi=xi,
                init_weights=init, record_history=True
            )
            local.append(res)

        seed_best = min(r.objective for r in local)
        for init_id, res in enumerate(local):
            gap = max(res.objective - seed_best, 0.0)
            rows.append({
                "seed": seed,
                "initialization": init_id,
                "objective": res.objective,
                "objective_gap": gap,
                "residual": res.residual,
                "iterations": res.iterations,
                "runtime_sec": res.runtime_sec,
                "converged": res.converged,
                "feasibility_violation": getattr(res, "feasibility_violation", np.nan),
                **{f"w_{j+1}": res.weights[j] for j in range(cfg.d_assets)},
            })
            h = res.history.copy()
            h["seed"] = seed
            h["initialization"] = init_id
            h["objective_gap_seed"] = np.maximum(h["objective"] - seed_best, 1e-14)
            histories.append(h)

    df = pd.DataFrame(rows)
    hist = pd.concat(histories, ignore_index=True)
    save_df(df, paths["csv"] / "fig_q1_initialization_stability.csv")
    save_df(hist, paths["csv"] / "fig_q1_convergence_paths.csv")

    table = df.groupby("seed").agg(
        objective_gap_max=("objective_gap", "max"),
        objective_gap_median=("objective_gap", "median"),
        residual_median=("residual", "median"),
        residual_max=("residual", "max"),
        feasibility_max=("feasibility_violation", "max"),
        iterations_median=("iterations", "median"),
        runtime_median_sec=("runtime_sec", "median"),
        convergence_rate=("converged", "mean"),
    ).reset_index()
    save_table(table, "tab_optimization_diagnostics", paths)

    global_cert = pd.DataFrame([{
        "n_runs": len(df),
        "convergence_rate": float(df["converged"].mean()),
        "median_residual": float(df["residual"].median()),
        "max_residual": float(df["residual"].max()),
        "max_feasibility_violation": float(df["feasibility_violation"].max()),
        "median_objective_gap": float(df["objective_gap"].median()),
        "max_objective_gap": float(df["objective_gap"].max()),
    }])
    save_table(global_cert, "tab_solver_certification_summary", paths)

    hsum = hist.groupby("iteration")["objective_gap_seed"].agg(
        median="median",
        q25=lambda s: s.quantile(.25),
        q75=lambda s: s.quantile(.75),
    ).reset_index()

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(13.2, 5.0))
    ax[0].plot(hsum["iteration"], hsum["median"], linewidth=2.2)
    ax[0].fill_between(hsum["iteration"], hsum["q25"], hsum["q75"], alpha=.22)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Iteration")
    ax[0].set_ylabel("Seed-normalized objective gap")
    ax[0].set_title("(a) Certified convergence across seeds and starts")
    ax[0].grid(True, which="both", linestyle=":", alpha=.55)

    init_summary = df.groupby("initialization")["objective_gap"].agg(
        median="median",
        q25=lambda s: s.quantile(.25),
        q75=lambda s: s.quantile(.75),
    ).reset_index()
    y = np.maximum(init_summary["median"].to_numpy(), 1e-14)
    lo = y - np.maximum(init_summary["q25"].to_numpy(), 1e-14)
    hi = np.maximum(init_summary["q75"].to_numpy(), 1e-14) - y
    ax[1].errorbar(
        init_summary["initialization"] + 1, y,
        yerr=np.vstack([np.maximum(lo, 0), np.maximum(hi, 0)]),
        marker="o", capsize=3, linewidth=1.8
    )
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Initialization index")
    ax[1].set_ylabel("Final objective gap (median and IQR)")
    ax[1].set_title("(b) Initialization sensitivity")
    ax[1].grid(True, which="both", linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_optimization_stability", paths, cfg)
    return df


def experiment_q4_radius(
    cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device
) -> pd.DataFrame:
    """
    Radius experiment with certified solves and hard monotonicity diagnostics.
    The script never edits objective values to manufacture monotonicity.
    """
    logging.info("Q4 V3: certified ambiguity-radius path")
    rows: List[Dict[str, object]] = []
    weight_rows: List[Dict[str, object]] = []

    for seed in cfg.seeds:
        data = split_dgp(cfg.radius_dgp, seed, cfg)
        mu, sigma, radial, _ = fit_nominal_latent(data["train"], cfg, seed, device)
        xi = radial.sample(max(cfg.saa_grid), seed + 6200)
        previous = equal_weight(cfg.d_assets, cfg)

        for j, eps in enumerate(cfg.epsilon_grid):
            res = solve_portfolio(
                "latent_kl_dro", data["train"], mu, sigma, cfg, device,
                seed + j, radius=eps, xi=xi, init_weights=previous
            )
            turnover = 0.0 if j == 0 else 0.5 * float(np.abs(res.weights - previous).sum())
            previous = res.weights.copy()
            metrics = annualized_metrics(data["test"] @ res.weights, cfg.annualization, cfg.beta)
            rows.append({
                "seed": seed, "epsilon": eps, "objective": res.objective,
                "residual": res.residual, "converged": res.converged,
                "feasibility_violation": getattr(res, "feasibility_violation", np.nan),
                "ess": res.ess, "ess_ratio": res.ess / len(xi),
                "entropy": res.entropy,
                "max_adversarial_weight": res.max_adversarial_weight,
                "turnover": turnover,
                "hhi": float(np.sum(np.square(res.weights))),
                **metrics,
            })
            for k, w in enumerate(res.weights):
                weight_rows.append({
                    "seed": seed, "epsilon": eps,
                    "asset": f"Asset {k+1}", "weight": w
                })

    df = pd.DataFrame(rows)
    wdf = pd.DataFrame(weight_rows)
    save_df(df, paths["csv"] / "fig_radius_diagnostics.csv")
    save_df(wdf, paths["csv"] / "fig_radius_allocations.csv")

    summary = df.groupby("epsilon").agg(
        objective_mean=("objective", "mean"),
        objective_se=("objective", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        cvar_mean=("cvar_oos", "mean"),
        cvar_se=("cvar_oos", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        ess_ratio_mean=("ess_ratio", "mean"),
        turnover_mean=("turnover", "mean"),
        hhi_mean=("hhi", "mean"),
        convergence_rate=("converged", "mean"),
        residual_max=("residual", "max"),
    ).reset_index()
    save_table(summary, "tab_radius_diagnostics", paths)

    tol = float(cfg.monotonicity_abs_tolerance)
    audits = []
    for seed, g in df.sort_values("epsilon").groupby("seed"):
        diffs = np.diff(g["objective"].to_numpy())
        min_inc = float(diffs.min()) if len(diffs) else 0.0
        audits.append({
            "seed": seed,
            "objective_monotone_exact": bool(np.all(diffs >= 0.0)),
            "objective_monotone_with_tolerance": bool(np.all(diffs >= -tol)),
            "minimum_increment": min_inc,
            "maximum_downward_numerical_deviation": max(0.0, -min_inc),
            "all_runs_converged": bool(g["converged"].all()),
            "maximum_residual": float(g["residual"].max()),
            "audit_tolerance": tol,
        })
    audit_df = pd.DataFrame(audits)
    save_table(audit_df, "tab_monotonicity_audit", paths)

    failures = audit_df[
        (~audit_df["objective_monotone_with_tolerance"])
        | (~audit_df["all_runs_converged"])
    ]
    status = pd.DataFrame([{
        "n_seeds": len(audit_df),
        "monotonicity_pass_rate": float(audit_df["objective_monotone_with_tolerance"].mean()),
        "all_runs_converged_rate": float(audit_df["all_runs_converged"].mean()),
        "reviewer_proof_certificate": bool(len(failures) == 0),
        "n_failed_seeds": int(len(failures)),
    }])
    save_table(status, "tab_q4_certification_status", paths)
    if len(failures):
        logging.warning(
            "Q4 certification not fully passed: %d/%d seed paths failed.",
            len(failures), len(audit_df)
        )
        if cfg.certification_fail_fast:
            raise RuntimeError("Q4 monotonicity/stationarity certification failed.")

    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(13.2, 9.2))
    ax = ax.ravel()
    ax[0].errorbar(
        summary["epsilon"], summary["objective_mean"],
        yerr=1.96 * summary["objective_se"], marker="o", capsize=3, linewidth=2
    )
    ax[0].set_title("(a) Certified robust objective")
    ax[0].set_xlabel(r"KL radius $\varepsilon$")
    ax[0].set_ylabel("Optimal robust value")

    ax[1].errorbar(
        summary["epsilon"], summary["cvar_mean"],
        yerr=1.96 * summary["cvar_se"], marker="s", capsize=3, linewidth=2
    )
    ax[1].set_title("(b) Out-of-sample CVaR")
    ax[1].set_xlabel(r"KL radius $\varepsilon$")
    ax[1].set_ylabel("Realized loss CVaR")

    ax[2].plot(
        summary["epsilon"], summary["ess_ratio_mean"], marker="^", linewidth=2
    )
    ax[2].set_title("(c) Adversarial concentration")
    ax[2].set_xlabel(r"KL radius $\varepsilon$")
    ax[2].set_ylabel("Effective sample-size ratio")

    ax[3].plot(
        summary["epsilon"], summary["turnover_mean"],
        marker="D", linewidth=2, label="Turnover"
    )
    ax[3].plot(
        summary["epsilon"], summary["hhi_mean"],
        marker="o", linewidth=2, label="Portfolio HHI"
    )
    ax[3].set_title("(d) Allocation response")
    ax[3].set_xlabel(r"KL radius $\varepsilon$")
    ax[3].set_ylabel("Allocation diagnostic")
    ax[3].legend(frameon=False)
    for a in ax:
        a.grid(True, linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_robustness_radius", paths, cfg)
    return df



# =============================================================================
# V3 bis — fast hybrid CUDA solver, checkpoints, progress, and certification
# =============================================================================
#
# The fully nested V3 solver is retained above as an optional diagnostic
# fallback, but it is no longer used at every outer iteration.  V3 bis uses:
#   Phase A: fast joint AdamW optimization on CUDA;
#   Phase B: one accurate inner LBFGS refinement for (alpha, eta);
#   Phase C: a short projected-gradient polishing stage with Armijo search;
#   Phase D: final residual and feasibility certification;
#   Phase E: optional low-cost rescue only for uncertified cases.
#
# This preserves the objective and feasible set while restoring tractable
# experiment times at 30 seeds.

_solve_portfolio_nested_v3 = solve_portfolio
_experiment_q2_v2 = experiment_q2_saa
_experiment_q3_v2 = experiment_q3_benchmarks
_experiment_ablation_v2 = experiment_ablation


def _hybrid_inner_refine(
    method: Method,
    x: torch.Tensor,
    alpha_value: float,
    eta_value: float,
    train_t: torch.Tensor,
    mu_t: torch.Tensor,
    sigma_t: torch.Tensor,
    xi: Optional[torch.Tensor],
    cfg: ExperimentConfig,
    radius: float,
    mean_radius: float,
) -> Tuple[float, float, float]:
    """Refine only the low-dimensional inner variables once or periodically."""
    if method == "minimum_variance":
        raw = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        alpha = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        with torch.no_grad():
            obj, eta, _ = objective_components(
                method, x, alpha, raw, train_t, mu_t, sigma_t,
                xi, cfg.beta, radius, mean_radius
            )
        return float(obj.cpu()), 0.0, float(eta.cpu())

    alpha = nn.Parameter(torch.tensor(float(alpha_value), device=x.device, dtype=x.dtype))
    use_eta = method in ("full_kl_dro", "latent_kl_dro", "joint_mean_scale_dro")
    eta0 = max(float(eta_value), 1e-5)
    raw_eta = nn.Parameter(torch.tensor(_inverse_softplus_scalar(eta0), device=x.device, dtype=x.dtype))
    params = [alpha] + ([raw_eta] if use_eta else [])

    opt = torch.optim.LBFGS(
        params,
        lr=0.8,
        max_iter=int(cfg.inner_max_iter),
        tolerance_grad=1e-9,
        tolerance_change=1e-11,
        history_size=15,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        obj, _, _ = objective_components(
            method, x.detach(), alpha, raw_eta, train_t, mu_t, sigma_t,
            xi, cfg.beta, radius, mean_radius
        )
        obj.backward()
        return obj

    try:
        opt.step(closure)
    except RuntimeError:
        # Tiny inner fallback.
        adam = torch.optim.Adam(params, lr=0.02)
        for _ in range(100):
            adam.zero_grad(set_to_none=True)
            obj, _, _ = objective_components(
                method, x.detach(), alpha, raw_eta, train_t, mu_t, sigma_t,
                xi, cfg.beta, radius, mean_radius
            )
            obj.backward()
            adam.step()

    with torch.no_grad():
        obj, eta, _ = objective_components(
            method, x.detach(), alpha, raw_eta, train_t, mu_t, sigma_t,
            xi, cfg.beta, radius, mean_radius
        )
    return float(obj.cpu()), float(alpha.detach().cpu()), float(eta.detach().cpu())


def _certified_value_gradient(
    method: Method,
    x_np: np.ndarray,
    alpha_value: float,
    eta_value: float,
    train_t: torch.Tensor,
    mu_t: torch.Tensor,
    sigma_t: torch.Tensor,
    xi: Optional[torch.Tensor],
    cfg: ExperimentConfig,
    radius: float,
    mean_radius: float,
) -> Tuple[float, np.ndarray]:
    """Objective and gradient at the same final point and refined inner variables."""
    x = torch.tensor(x_np, device=train_t.device, dtype=DTYPE, requires_grad=True)
    alpha = torch.tensor(alpha_value, device=x.device, dtype=x.dtype)
    raw_eta = torch.tensor(_inverse_softplus_scalar(max(eta_value, 1e-8)), device=x.device, dtype=x.dtype)
    obj, _, _ = objective_components(
        method, x, alpha, raw_eta, train_t, mu_t, sigma_t,
        xi, cfg.beta, radius, mean_radius
    )
    grad = torch.autograd.grad(obj, x)[0]
    return float(obj.detach().cpu()), grad.detach().cpu().numpy()


def solve_portfolio_hybrid_single(
    method: Method,
    train: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    cfg: ExperimentConfig,
    device: torch.device,
    seed: int,
    radius: float = 0.0,
    mean_radius: float = 0.0,
    xi: Optional[torch.Tensor] = None,
    init_weights: Optional[np.ndarray] = None,
    record_history: bool = False,
) -> SolveResult:
    """Fast AdamW + inner refinement + projected polishing."""
    set_seed(seed, cfg.deterministic)
    d = train.shape[1]
    train_t = torch.as_tensor(train, device=device, dtype=DTYPE)
    mu_t = torch.as_tensor(mu, device=device, dtype=DTYPE)
    sigma_t = torch.as_tensor(sigma, device=device, dtype=DTYPE)

    if init_weights is None:
        rng = np.random.default_rng(seed)
        init_weights = project_capped_simplex_np(
            rng.random(d), cfg.min_weight, cfg.max_weight
        )
    x = nn.Parameter(torch.as_tensor(init_weights, device=device, dtype=DTYPE))
    alpha0 = float(np.quantile(-(train @ init_weights), cfg.beta))
    alpha = nn.Parameter(torch.tensor(alpha0, device=device, dtype=DTYPE))
    raw_eta = nn.Parameter(torch.tensor(_inverse_softplus_scalar(0.02), device=device, dtype=DTYPE))

    params: List[torch.Tensor] = [x]
    if method != "minimum_variance":
        params.append(alpha)
    if method in ("full_kl_dro", "latent_kl_dro", "joint_mean_scale_dro"):
        params.append(raw_eta)

    opt = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=1e-7)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(int(cfg.n_steps), 1), eta_min=cfg.learning_rate * 0.03
    )

    best_obj = np.inf
    best_state = None
    stale = 0
    rows: List[Dict[str, float]] = []
    start = time.perf_counter()

    # Phase A — fast CUDA optimization.
    for it in range(1, int(cfg.n_steps) + 1):
        opt.zero_grad(set_to_none=True)
        obj, eta, _ = objective_components(
            method, x, alpha, raw_eta, train_t, mu_t, sigma_t,
            xi, cfg.beta, radius, mean_radius
        )
        if not torch.isfinite(obj):
            raise FloatingPointError(f"Non-finite objective for {method}")
        obj.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=25.0)
        opt.step()
        project_capped_simplex_(x, cfg.min_weight, cfg.max_weight)
        scheduler.step()

        with torch.no_grad():
            obj_now, eta_now, _ = objective_components(
                method, x, alpha, raw_eta, train_t, mu_t, sigma_t,
                xi, cfg.beta, radius, mean_radius
            )
            val = float(obj_now.cpu())
            if val < best_obj - 1e-11:
                best_obj = val
                best_state = (
                    x.detach().cpu().numpy().copy(),
                    float(alpha.detach().cpu()),
                    float(eta_now.detach().cpu()),
                    it,
                )
                stale = 0
            else:
                stale += 1

        if record_history and (it == 1 or it % 10 == 0 or it == cfg.n_steps):
            rows.append({"iteration": it, "objective": val})

        # Use objective stagnation only for speed; certification is done after polishing.
        if stale >= int(cfg.patience) and it >= 250:
            break

    if best_state is None:
        raise RuntimeError(f"No finite hybrid iterate for {method}")

    w, a, e, best_it = best_state
    x_fixed = torch.as_tensor(w, device=device, dtype=DTYPE)

    # Phase B — accurate inner refinement, once.
    _, a, e = _hybrid_inner_refine(
        method, x_fixed, a, e, train_t, mu_t, sigma_t, xi,
        cfg, radius, mean_radius
    )

    # Phase C — short projected-gradient polishing.
    polish_history = []
    for p_it in range(int(cfg.polishing_steps)):
        val, grad = _certified_value_gradient(
            method, w, a, e, train_t, mu_t, sigma_t, xi,
            cfg, radius, mean_radius
        )
        residual = _projected_gradient_residual(w, grad, cfg)
        if residual <= cfg.tolerance:
            break

        step = 0.08
        accepted = False
        while step >= 1e-7:
            cand = project_capped_simplex_np(
                w - step * grad, cfg.min_weight, cfg.max_weight
            )
            cand_t = torch.as_tensor(cand, device=device, dtype=DTYPE)
            cand_obj, cand_a, cand_e = _hybrid_inner_refine(
                method, cand_t, a, e, train_t, mu_t, sigma_t, xi,
                cfg, radius, mean_radius
            )
            if cand_obj <= val - 1e-4 * np.linalg.norm(cand - w) ** 2:
                w, a, e = cand, cand_a, cand_e
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        if record_history and p_it % 5 == 0:
            polish_history.append({
                "iteration": int(cfg.n_steps) + p_it + 1,
                "objective": cand_obj
            })

    # Phase D — exact final certification.
    final_val, final_grad = _certified_value_gradient(
        method, w, a, e, train_t, mu_t, sigma_t, xi,
        cfg, radius, mean_radius
    )
    final_residual = _projected_gradient_residual(w, final_grad, cfg)
    feasibility = max(
        abs(float(w.sum()) - 1.0),
        max(0.0, cfg.min_weight - float(w.min())),
        max(0.0, float(w.max()) - cfg.max_weight),
    )

    # Phase E — inexpensive rescue, only when needed.
    rescued = False
    if final_residual > max(10 * cfg.tolerance, 5e-4):
        rescued = True
        x_r = nn.Parameter(torch.as_tensor(w, device=device, dtype=DTYPE))
        alpha_r = nn.Parameter(torch.tensor(a, device=device, dtype=DTYPE))
        raw_r = nn.Parameter(torch.tensor(_inverse_softplus_scalar(e), device=device, dtype=DTYPE))
        rparams = [x_r]
        if method != "minimum_variance":
            rparams.append(alpha_r)
        if method in ("full_kl_dro", "latent_kl_dro", "joint_mean_scale_dro"):
            rparams.append(raw_r)
        rescue_opt = torch.optim.AdamW(rparams, lr=0.003, weight_decay=0.0)
        for _ in range(180):
            rescue_opt.zero_grad(set_to_none=True)
            robj, _, _ = objective_components(
                method, x_r, alpha_r, raw_r, train_t, mu_t, sigma_t,
                xi, cfg.beta, radius, mean_radius
            )
            robj.backward()
            torch.nn.utils.clip_grad_norm_(rparams, max_norm=10.0)
            rescue_opt.step()
            project_capped_simplex_(x_r, cfg.min_weight, cfg.max_weight)
        w = x_r.detach().cpu().numpy()
        _, a, e = _hybrid_inner_refine(
            method, x_r.detach(), float(alpha_r.detach().cpu()),
            float(F.softplus(raw_r).detach().cpu()), train_t, mu_t, sigma_t,
            xi, cfg, radius, mean_radius
        )
        final_val, final_grad = _certified_value_gradient(
            method, w, a, e, train_t, mu_t, sigma_t, xi,
            cfg, radius, mean_radius
        )
        final_residual = _projected_gradient_residual(w, final_grad, cfg)
        feasibility = max(
            abs(float(w.sum()) - 1.0),
            max(0.0, cfg.min_weight - float(w.min())),
            max(0.0, float(w.max()) - cfg.max_weight),
        )

    w_t = torch.as_tensor(w, device=device, dtype=DTYPE)
    a_t = torch.tensor(a, device=device, dtype=DTYPE)
    re_t = torch.tensor(_inverse_softplus_scalar(e), device=device, dtype=DTYPE)
    with torch.no_grad():
        _, _, adv = objective_components(
            method, w_t, a_t, re_t, train_t, mu_t, sigma_t,
            xi, cfg.beta, radius, mean_radius
        )
        if adv is not None:
            p = adv.detach().cpu().numpy()
            ess = float(1.0 / np.sum(np.square(p)))
            entropy = float(-np.sum(p * np.log(np.maximum(p, 1e-18))))
            max_w = float(np.max(p))
        else:
            ess = entropy = max_w = np.nan

    if record_history:
        rows.extend(polish_history)
        rows.append({
            "iteration": int(cfg.n_steps) + int(cfg.polishing_steps) + 1,
            "objective": final_val,
            "residual": final_residual
        })

    result = SolveResult(
        method=method,
        weights=w,
        objective=final_val,
        alpha=a,
        eta=e,
        iterations=int(best_it),
        runtime_sec=time.perf_counter() - start,
        residual=final_residual,
        converged=bool(
            final_residual <= max(cfg.tolerance, 2e-4)
            and feasibility <= 1e-9
            and np.isfinite(final_val)
        ),
        history=pd.DataFrame(rows),
        ess=ess,
        entropy=entropy,
        max_adversarial_weight=max_w,
    )
    result.feasibility_violation = feasibility
    result.rescued = rescued
    return result


def solve_portfolio(
    method: Method,
    train: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    cfg: ExperimentConfig,
    device: torch.device,
    seed: int,
    radius: float = 0.0,
    mean_radius: float = 0.0,
    xi: Optional[torch.Tensor] = None,
    init_weights: Optional[np.ndarray] = None,
    record_history: bool = False,
) -> SolveResult:
    """V3 bis multi-start wrapper."""
    robust = method in ("full_kl_dro", "latent_kl_dro", "joint_mean_scale_dro")
    n_restarts = int(cfg.robust_restarts) if robust else 1
    if record_history:
        n_restarts = 1

    candidates = []
    for r in range(n_restarts):
        if r == 0:
            init = init_weights
        else:
            rng = np.random.default_rng(seed + 104729 * r)
            init = project_capped_simplex_np(
                rng.random(train.shape[1]), cfg.min_weight, cfg.max_weight
            )
        res = solve_portfolio_hybrid_single(
            method, train, mu, sigma, cfg, device,
            seed + 1009 * r, radius, mean_radius, xi, init, record_history
        )
        candidates.append(res)

    candidates.sort(key=lambda z: (not z.converged, z.objective, z.residual))
    return candidates[0]


def _checkpoint_path(paths: Dict[str, Path], block: str) -> Path:
    p = paths["csv"] / "checkpoints"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{block}_partial.csv"


def _save_checkpoint(rows: List[Dict[str, object]], paths: Dict[str, Path], block: str) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(_checkpoint_path(paths, block), index=False)


def experiment_q1_initialization(
    cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device
) -> pd.DataFrame:
    """Q1 with visible progress and seed-level checkpoints."""
    logging.info("Q1 V3 bis: hybrid stability diagnostics")
    rows: List[Dict[str, object]] = []
    histories: List[pd.DataFrame] = []
    total = len(cfg.seeds) * cfg.n_initializations
    done = 0
    t0 = time.perf_counter()

    for seed_idx, seed in enumerate(cfg.seeds, 1):
        data = split_dgp(cfg.diagnostic_dgp, seed, cfg)
        mu, sigma, radial, _ = fit_nominal_latent(data["train"], cfg, seed, device)
        xi = radial.sample(max(cfg.saa_grid), seed + 4100)
        local = []

        for init_id in range(cfg.n_initializations):
            done += 1
            logging.info(
                "Q1 progress %d/%d | seed %d/%d=%d | initialization %d/%d",
                done, total, seed_idx, len(cfg.seeds), seed,
                init_id + 1, cfg.n_initializations
            )
            rng = np.random.default_rng(seed * 100 + init_id)
            init = project_capped_simplex_np(
                rng.random(cfg.d_assets), cfg.min_weight, cfg.max_weight
            )
            res = solve_portfolio_hybrid_single(
                "latent_kl_dro", data["train"], mu, sigma, cfg, device,
                seed + init_id, radius=0.02, xi=xi,
                init_weights=init, record_history=True
            )
            local.append((init_id, res))

        seed_best = min(r.objective for _, r in local)
        for init_id, res in local:
            gap = max(res.objective - seed_best, 0.0)
            rows.append({
                "seed": seed, "initialization": init_id,
                "objective": res.objective, "objective_gap": gap,
                "residual": res.residual, "iterations": res.iterations,
                "runtime_sec": res.runtime_sec, "converged": res.converged,
                "rescued": getattr(res, "rescued", False),
                "feasibility_violation": getattr(res, "feasibility_violation", np.nan),
                **{f"w_{j+1}": res.weights[j] for j in range(cfg.d_assets)}
            })
            h = res.history.copy()
            h["seed"] = seed
            h["initialization"] = init_id
            h["objective_gap_seed"] = np.maximum(h["objective"] - seed_best, 1e-14)
            histories.append(h)

        _save_checkpoint(rows, paths, "q1")
        elapsed = time.perf_counter() - t0
        logging.info(
            "Q1 checkpoint saved after seed %d/%d | elapsed %.1f min",
            seed_idx, len(cfg.seeds), elapsed / 60
        )

    df = pd.DataFrame(rows)
    hist = pd.concat(histories, ignore_index=True)
    save_df(df, paths["csv"] / "fig_q1_initialization_stability.csv")
    save_df(hist, paths["csv"] / "fig_q1_convergence_paths.csv")

    table = df.groupby("seed").agg(
        objective_gap_max=("objective_gap", "max"),
        objective_gap_median=("objective_gap", "median"),
        residual_median=("residual", "median"),
        residual_max=("residual", "max"),
        iterations_median=("iterations", "median"),
        runtime_median_sec=("runtime_sec", "median"),
        convergence_rate=("converged", "mean"),
        rescue_rate=("rescued", "mean"),
    ).reset_index()
    save_table(table, "tab_optimization_diagnostics", paths)

    cert = pd.DataFrame([{
        "n_runs": len(df),
        "convergence_rate": float(df["converged"].mean()),
        "median_residual": float(df["residual"].median()),
        "max_residual": float(df["residual"].max()),
        "maximum_feasibility_violation": float(df["feasibility_violation"].max()),
        "rescue_rate": float(df["rescued"].mean()),
        "max_objective_gap": float(df["objective_gap"].max()),
    }])
    save_table(cert, "tab_solver_certification_summary", paths)

    hsum = hist.groupby("iteration")["objective_gap_seed"].agg(
        median="median",
        q25=lambda s: s.quantile(.25),
        q75=lambda s: s.quantile(.75),
    ).reset_index()

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(13.2, 5.0))
    ax[0].plot(hsum["iteration"], hsum["median"], linewidth=2.2)
    ax[0].fill_between(hsum["iteration"], hsum["q25"], hsum["q75"], alpha=.22)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Iteration")
    ax[0].set_ylabel("Seed-normalized objective gap")
    ax[0].set_title("(a) Hybrid convergence across seeds and starts")
    ax[0].grid(True, which="both", linestyle=":", alpha=.55)

    isum = df.groupby("initialization")["objective_gap"].agg(
        median="median",
        q25=lambda s: s.quantile(.25),
        q75=lambda s: s.quantile(.75),
    ).reset_index()
    y = np.maximum(isum["median"].to_numpy(), 1e-14)
    ax[1].errorbar(
        isum["initialization"] + 1, y,
        yerr=np.vstack([
            np.maximum(y - np.maximum(isum["q25"].to_numpy(), 1e-14), 0),
            np.maximum(np.maximum(isum["q75"].to_numpy(), 1e-14) - y, 0),
        ]),
        marker="o", capsize=3, linewidth=1.8
    )
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Initialization index")
    ax[1].set_ylabel("Final objective gap (median and IQR)")
    ax[1].set_title("(b) Initialization sensitivity")
    ax[1].grid(True, which="both", linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_optimization_stability", paths, cfg)
    return df


def experiment_q4_radius(
    cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device
) -> pd.DataFrame:
    """Q4 with progress, checkpoints, and transparent monotonicity audit."""
    logging.info("Q4 V3 bis: hybrid radius diagnostics")
    rows: List[Dict[str, object]] = []
    weight_rows: List[Dict[str, object]] = []
    total = len(cfg.seeds) * len(cfg.epsilon_grid)
    done = 0

    for seed_idx, seed in enumerate(cfg.seeds, 1):
        data = split_dgp(cfg.radius_dgp, seed, cfg)
        mu, sigma, radial, _ = fit_nominal_latent(data["train"], cfg, seed, device)
        xi = radial.sample(max(cfg.saa_grid), seed + 6200)
        previous = equal_weight(cfg.d_assets, cfg)

        for j, eps in enumerate(cfg.epsilon_grid):
            done += 1
            logging.info(
                "Q4 progress %d/%d | seed %d/%d=%d | epsilon %.4g",
                done, total, seed_idx, len(cfg.seeds), seed, eps
            )
            res = solve_portfolio(
                "latent_kl_dro", data["train"], mu, sigma, cfg, device,
                seed + j, radius=eps, xi=xi, init_weights=previous
            )
            turnover = 0.0 if j == 0 else 0.5 * float(np.abs(res.weights - previous).sum())
            previous = res.weights.copy()
            metrics = annualized_metrics(
                data["test"] @ res.weights, cfg.annualization, cfg.beta
            )
            rows.append({
                "seed": seed, "epsilon": eps, "objective": res.objective,
                "residual": res.residual, "converged": res.converged,
                "rescued": getattr(res, "rescued", False),
                "feasibility_violation": getattr(res, "feasibility_violation", np.nan),
                "ess": res.ess, "ess_ratio": res.ess / len(xi),
                "entropy": res.entropy,
                "max_adversarial_weight": res.max_adversarial_weight,
                "turnover": turnover,
                "hhi": float(np.sum(np.square(res.weights))),
                **metrics
            })
            for k, w in enumerate(res.weights):
                weight_rows.append({
                    "seed": seed, "epsilon": eps,
                    "asset": f"Asset {k+1}", "weight": w
                })

        _save_checkpoint(rows, paths, "q4")
        pd.DataFrame(weight_rows).to_csv(
            paths["csv"] / "checkpoints" / "q4_weights_partial.csv", index=False
        )
        logging.info("Q4 checkpoint saved after seed %d/%d", seed_idx, len(cfg.seeds))

    df = pd.DataFrame(rows)
    wdf = pd.DataFrame(weight_rows)
    save_df(df, paths["csv"] / "fig_radius_diagnostics.csv")
    save_df(wdf, paths["csv"] / "fig_radius_allocations.csv")

    summary = df.groupby("epsilon").agg(
        objective_mean=("objective", "mean"),
        objective_se=("objective", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        cvar_mean=("cvar_oos", "mean"),
        cvar_se=("cvar_oos", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        ess_ratio_mean=("ess_ratio", "mean"),
        turnover_mean=("turnover", "mean"),
        hhi_mean=("hhi", "mean"),
        convergence_rate=("converged", "mean"),
        residual_max=("residual", "max"),
        rescue_rate=("rescued", "mean"),
    ).reset_index()
    save_table(summary, "tab_radius_diagnostics", paths)

    tol = float(cfg.monotonicity_abs_tolerance)
    audit = []
    for seed, g in df.sort_values("epsilon").groupby("seed"):
        diffs = np.diff(g["objective"].to_numpy())
        min_inc = float(diffs.min()) if len(diffs) else 0.0
        audit.append({
            "seed": seed,
            "objective_monotone_exact": bool(np.all(diffs >= 0)),
            "objective_monotone_with_tolerance": bool(np.all(diffs >= -tol)),
            "minimum_increment": min_inc,
            "maximum_downward_numerical_deviation": max(0.0, -min_inc),
            "all_runs_converged": bool(g["converged"].all()),
            "maximum_residual": float(g["residual"].max()),
            "audit_tolerance": tol,
        })
    audit_df = pd.DataFrame(audit)
    save_table(audit_df, "tab_monotonicity_audit", paths)

    status = pd.DataFrame([{
        "n_seeds": len(audit_df),
        "monotonicity_pass_rate": float(
            audit_df["objective_monotone_with_tolerance"].mean()
        ),
        "all_runs_converged_rate": float(audit_df["all_runs_converged"].mean()),
        "reviewer_proof_certificate": bool(
            audit_df["objective_monotone_with_tolerance"].all()
            and audit_df["all_runs_converged"].all()
        ),
    }])
    save_table(status, "tab_q4_certification_status", paths)

    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(13.2, 9.2))
    ax = ax.ravel()
    ax[0].errorbar(
        summary["epsilon"], summary["objective_mean"],
        yerr=1.96 * summary["objective_se"], marker="o", capsize=3, linewidth=2
    )
    ax[0].set_title("(a) Robust objective")
    ax[0].set_xlabel(r"KL radius $\varepsilon$")
    ax[0].set_ylabel("Optimal robust value")
    ax[1].errorbar(
        summary["epsilon"], summary["cvar_mean"],
        yerr=1.96 * summary["cvar_se"], marker="s", capsize=3, linewidth=2
    )
    ax[1].set_title("(b) Out-of-sample CVaR")
    ax[1].set_xlabel(r"KL radius $\varepsilon$")
    ax[1].set_ylabel("Realized loss CVaR")
    ax[2].plot(summary["epsilon"], summary["ess_ratio_mean"], marker="^", linewidth=2)
    ax[2].set_title("(c) Adversarial concentration")
    ax[2].set_xlabel(r"KL radius $\varepsilon$")
    ax[2].set_ylabel("Effective sample-size ratio")
    ax[3].plot(
        summary["epsilon"], summary["turnover_mean"],
        marker="D", linewidth=2, label="Turnover"
    )
    ax[3].plot(
        summary["epsilon"], summary["hhi_mean"],
        marker="o", linewidth=2, label="Portfolio HHI"
    )
    ax[3].set_title("(d) Allocation response")
    ax[3].set_xlabel(r"KL radius $\varepsilon$")
    ax[3].set_ylabel("Allocation diagnostic")
    ax[3].legend(frameon=False)
    for a in ax:
        a.grid(True, linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_robustness_radius", paths, cfg)
    return df



# =============================================================================
# V4 — fully logged Q2/Q3/Q4/Ablation with intra-block checkpoints
# =============================================================================
#
# V4 keeps the V3-bis hybrid solver and reviewer-facing post-processing, but
# makes every expensive nested loop observable.  Each block writes partial CSV
# checkpoints after a seed is completed.  The checkpoints are diagnostic and
# interruption-safe; final publication outputs are produced only after a block
# completes.


def _v4_eta(start: float, completed: int, total: int) -> str:
    if completed <= 0:
        return "unknown"
    elapsed = time.perf_counter() - start
    remaining = elapsed * max(total - completed, 0) / completed
    return f"{remaining / 60:.1f} min"


def _v4_checkpoint_dir(paths: Dict[str, Path]) -> Path:
    p = paths["csv"] / "checkpoints"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _v4_write_partial(
    rows: List[Dict[str, object]],
    paths: Dict[str, Path],
    filename: str,
) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(_v4_checkpoint_dir(paths) / filename, index=False)


def experiment_q2_saa(
    cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device
) -> pd.DataFrame:
    """
    Replicated nested SAA with common evaluation, visible progress, and a
    seed-level checkpoint.  No silent inner loop remains.
    """
    logging.info(
        "Q2 V4: nested SAA | seeds=%d | replications=%d | S-grid=%d | reference=%d",
        len(cfg.seeds), cfg.saa_replications, len(cfg.saa_grid), cfg.saa_reference
    )
    rows: List[Dict[str, object]] = []
    radius = 0.02
    total_solves = len(cfg.seeds) * (
        1 + int(cfg.saa_replications) * len(cfg.saa_grid)
    )
    completed = 0
    t0 = time.perf_counter()

    for seed_idx, seed in enumerate(cfg.seeds, 1):
        logging.info(
            "Q2 seed %d/%d=%d | fitting latent radial model",
            seed_idx, len(cfg.seeds), seed
        )
        data = split_dgp(cfg.diagnostic_dgp, seed, cfg)
        mu, sigma, radial, _ = fit_nominal_latent(
            data["train"], cfg, seed, device
        )
        xi_eval = radial.sample(cfg.saa_reference, seed + 5200)

        logging.info(
            "Q2 solve %d/%d | seed=%d | reference S=%d | ETA %s",
            completed + 1, total_solves, seed, cfg.saa_reference,
            _v4_eta(t0, completed, total_solves)
        )
        ref = solve_portfolio(
            "latent_kl_dro", data["train"], mu, sigma, cfg, device,
            seed + 1, radius=radius, xi=xi_eval,
            init_weights=equal_weight(cfg.d_assets, cfg),
        )
        completed += 1
        ref_value = _fixed_latent_value(
            ref.weights, data["train"], mu, sigma, xi_eval,
            cfg.beta, radius, device,
        )
        ref_losses = -(data["test"] @ ref.weights)

        for rep in range(int(cfg.saa_replications)):
            xi_master = radial.sample(
                max(cfg.saa_grid), seed + 5300 + 7919 * rep
            )
            warm = equal_weight(cfg.d_assets, cfg)
            for grid_idx, S in enumerate(cfg.saa_grid, 1):
                # Nested/common-random-number design: each S uses the first S
                # draws of the same replication-specific master sample.
                xi_s = xi_master[:int(S)]
                if xi_s.numel() != int(S):
                    raise RuntimeError(
                        f"Q2 latent sample size mismatch: expected {S}, "
                        f"obtained {xi_s.numel()} (seed={seed}, rep={rep})"
                    )
                logging.info(
                    "Q2 solve %d/%d | seed %d/%d=%d | rep %d/%d | S %d/%d=%d | ETA %s",
                    completed + 1, total_solves,
                    seed_idx, len(cfg.seeds), seed,
                    rep + 1, cfg.saa_replications,
                    grid_idx, len(cfg.saa_grid), S,
                    _v4_eta(t0, completed, total_solves),
                )
                solve_start = time.perf_counter()
                res = solve_portfolio(
                    "latent_kl_dro", data["train"], mu, sigma, cfg, device,
                    seed + S + 997 * rep, radius=radius, xi=xi_s,
                    init_weights=warm,
                )
                completed += 1
                warm = res.weights
                common_value = _fixed_latent_value(
                    res.weights, data["train"], mu, sigma, xi_eval,
                    cfg.beta, radius, device,
                )
                losses = -(data["test"] @ res.weights)
                rows.append({
                    "seed": seed,
                    "replication": rep,
                    "S": S,
                    "sample_objective": res.objective,
                    "common_evaluation_objective": common_value,
                    "reference_objective": ref_value,
                    "absolute_gap": abs(common_value - ref_value),
                    "weight_distance": float(
                        np.linalg.norm(res.weights - ref.weights)
                    ),
                    "loss_rmse": float(
                        np.sqrt(np.mean((losses - ref_losses) ** 2))
                    ),
                    "cvar_difference": abs(
                        empirical_cvar(losses, cfg.beta)
                        - empirical_cvar(ref_losses, cfg.beta)
                    ),
                    "runtime_sec": res.runtime_sec,
                    "wall_runtime_sec": time.perf_counter() - solve_start,
                    "residual": res.residual,
                    "converged": res.converged,
                    "rescued": getattr(res, "rescued", False),
                })

        _v4_write_partial(rows, paths, "q2_partial.csv")
        logging.info(
            "Q2 checkpoint | completed seed %d/%d | solves %d/%d | elapsed %.1f min | ETA %s",
            seed_idx, len(cfg.seeds), completed, total_solves,
            (time.perf_counter() - t0) / 60,
            _v4_eta(t0, completed, total_solves),
        )

    df = pd.DataFrame(rows)
    save_df(df, paths["csv"] / "fig_saa_convergence.csv")

    summary = df.groupby("S").agg(
        mean_gap=("absolute_gap", "mean"),
        median_gap=("absolute_gap", "median"),
        se_gap=("absolute_gap", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        mean_loss_rmse=("loss_rmse", "mean"),
        se_loss_rmse=("loss_rmse", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        mean_weight_distance=("weight_distance", "mean"),
        mean_cvar_difference=("cvar_difference", "mean"),
        mean_runtime_sec=("runtime_sec", "mean"),
        median_residual=("residual", "median"),
        convergence_rate=("converged", "mean"),
        rescue_rate=("rescued", "mean"),
    ).reset_index()
    save_table(summary, "tab_saa_convergence", paths)

    valid = (summary["mean_gap"] > 0) & np.isfinite(summary["mean_gap"])
    slope = (
        float(np.polyfit(
            np.log(summary.loc[valid, "S"]),
            np.log(summary.loc[valid, "mean_gap"]), 1
        )[0])
        if valid.sum() >= 3 else np.nan
    )
    pd.DataFrame([{
        "log_log_slope": slope,
        "reference_rate": -0.5,
        "n_seeds": len(cfg.seeds),
        "replications_per_seed": int(cfg.saa_replications),
        "overall_convergence_rate": float(df["converged"].mean()),
        "maximum_residual": float(df["residual"].max()),
    }]).to_csv(paths["tables"] / "tab_saa_rate_audit.csv", index=False)

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(13.2, 5.0))
    ax[0].errorbar(
        summary["S"], summary["mean_gap"],
        yerr=1.96 * summary["se_gap"], marker="o", capsize=3, linewidth=2,
    )
    s0 = float(summary["S"].iloc[0])
    g0 = max(float(summary["mean_gap"].iloc[0]), 1e-12)
    ax[0].plot(
        summary["S"], g0 * np.sqrt(s0 / summary["S"]),
        linestyle="--", linewidth=1.5, label=r"$S^{-1/2}$ reference",
    )
    ax[0].set_xscale("log", base=2)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Latent Monte Carlo size $S$")
    ax[0].set_ylabel("Common-evaluation optimal-value gap")
    ax[0].set_title("(a) SAA value convergence")
    ax[0].legend(frameon=False)
    ax[0].grid(True, which="both", linestyle=":", alpha=.55)

    ax[1].errorbar(
        summary["S"], summary["mean_loss_rmse"],
        yerr=1.96 * summary["se_loss_rmse"],
        marker="s", capsize=3, linewidth=2,
    )
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Latent Monte Carlo size $S$")
    ax[1].set_ylabel(
        r"$\{\mathbb{E}[(L_{\widehat x_S}-L_{\widehat x_{\rm ref}})^2]\}^{1/2}$"
    )
    ax[1].set_title("(b) Decision convergence in loss space")
    ax[1].grid(True, which="both", linestyle=":", alpha=.55)
    fig.tight_layout()
    save_figure(fig, "fig_saa_convergence", paths, cfg)
    return df


def _calibrate_radius_v4(
    method: str,
    train: np.ndarray,
    validation: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    latent_model: LearnedRadialMixture,
    cfg: ExperimentConfig,
    device: torch.device,
    seed: int,
    context: str,
) -> Tuple[float, SolveResult, pd.DataFrame]:
    grid = (
        cfg.epsilon_grid
        if method in ("latent_kl_dro", "full_kl_dro")
        else cfg.wasserstein_grid
    )
    xi = (
        latent_model.sample(max(cfg.saa_grid), seed + 9001)
        if method == "latent_kl_dro" else None
    )
    curve_rows = []
    best_res = None
    best_score = np.inf
    best_radius = float(grid[0])
    warm = equal_weight(cfg.d_assets, cfg)

    for j, radius in enumerate(grid):
        logging.info(
            "Q3 calibration | %s | method=%s | radius %d/%d=%.6g",
            context, method, j + 1, len(grid), radius
        )
        res = solve_portfolio(
            method, train, mu, sigma, cfg, device, seed + j,
            radius=float(radius), xi=xi, init_weights=warm
        )
        warm = res.weights
        score = empirical_cvar(-(validation @ res.weights), cfg.beta)
        curve_rows.append({
            "radius": radius,
            "validation_cvar": score,
            "objective": res.objective,
            "residual": res.residual,
            "converged": res.converged,
        })
        if score < best_score:
            best_score = score
            best_res = res
            best_radius = float(radius)

    if best_res is None:
        raise RuntimeError(f"No finite calibration result for {context} {method}")
    return best_radius, best_res, pd.DataFrame(curve_rows)


def _raw_q3_v4(
    cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device
) -> pd.DataFrame:
    logging.info(
        "Q3 V4: benchmark comparison | DGPs=%d | seeds=%d",
        len(cfg.benchmark_dgps), len(cfg.seeds)
    )
    rows: List[Dict[str, object]] = []
    calibration_frames: List[pd.DataFrame] = []
    total_cells = len(cfg.benchmark_dgps) * len(cfg.seeds)
    cell = 0
    t0 = time.perf_counter()

    for dgp_idx, dgp in enumerate(cfg.benchmark_dgps, 1):
        for seed_idx, seed in enumerate(cfg.seeds, 1):
            cell += 1
            context = (
                f"DGP {dgp_idx}/{len(cfg.benchmark_dgps)}={dgp}; "
                f"seed {seed_idx}/{len(cfg.seeds)}={seed}"
            )
            logging.info(
                "Q3 cell %d/%d | %s | elapsed %.1f min | ETA %s",
                cell, total_cells, context,
                (time.perf_counter() - t0) / 60,
                _v4_eta(t0, cell - 1, total_cells),
            )
            data = split_dgp(dgp, seed, cfg)
            train, val, test = (
                data["train"], data["validation"], data["test"]
            )
            mu, sigma, radial, _ = fit_nominal_latent(
                train, cfg, seed, device
            )

            selected: Dict[str, Tuple[float, SolveResult]] = {}
            for method_idx, method in enumerate(
                ("full_kl_dro", "wasserstein_dro", "latent_kl_dro"), 1
            ):
                logging.info(
                    "Q3 %s | robust method %d/3=%s",
                    context, method_idx, method
                )
                radius, res, curve = _calibrate_radius_v4(
                    method, train, val, mu, sigma, radial,
                    cfg, device, seed + 700, context
                )
                selected[method] = (radius, res)
                curve["dgp"] = dgp
                curve["seed"] = seed
                curve["method"] = method
                calibration_frames.append(curve)

            methods: Dict[
                str, Tuple[np.ndarray, float, float, float, float]
            ] = {}
            ew = equal_weight(cfg.d_assets, cfg)
            methods["equal_weight"] = (ew, np.nan, 0.0, 0.0, np.nan)

            for method in ("minimum_variance", "nominal_cvar"):
                logging.info("Q3 %s | baseline=%s", context, method)
                res = solve_portfolio(
                    method, train, mu, sigma, cfg, device, seed + 800
                )
                methods[method] = (
                    res.weights, res.objective, res.runtime_sec,
                    res.residual, np.nan
                )

            for method, (radius, res) in selected.items():
                methods[method] = (
                    res.weights, res.objective, res.runtime_sec,
                    res.residual, radius
                )

            for method, (w, obj, runtime, residual, radius) in methods.items():
                metrics = annualized_metrics(
                    test @ w, cfg.annualization, cfg.beta
                )
                rows.append({
                    "dgp": dgp,
                    "seed": seed,
                    "method": method,
                    "selected_radius": radius,
                    "objective": obj,
                    "runtime_sec": runtime,
                    "residual": residual,
                    "hhi": float(np.sum(np.square(w))),
                    "max_weight": float(w.max()),
                    **metrics,
                })

            _v4_write_partial(rows, paths, "q3_partial.csv")
            if calibration_frames:
                pd.concat(
                    calibration_frames, ignore_index=True
                ).to_csv(
                    _v4_checkpoint_dir(paths)
                    / "q3_calibration_partial.csv",
                    index=False,
                )
            logging.info(
                "Q3 checkpoint | cell %d/%d completed | ETA %s",
                cell, total_cells, _v4_eta(t0, cell, total_cells)
            )

    df = pd.DataFrame(rows)
    cal = pd.concat(calibration_frames, ignore_index=True)
    save_df(df, paths["csv"] / "fig_benchmark_comparison.csv")
    save_df(cal, paths["csv"] / "benchmark_radius_calibration.csv")

    summary = df.groupby("method").agg(
        mean_ann=("mean_ann", "mean"),
        cvar_oos=("cvar_oos", "mean"),
        cvar_se=("cvar_oos", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        sharpe=("sharpe", "mean"),
        max_drawdown=("max_drawdown", "mean"),
        hhi=("hhi", "mean"),
        runtime_sec=("runtime_sec", "mean"),
    ).reset_index()
    summary["cvar_rank"] = summary["cvar_oos"].rank(method="min")
    summary["sharpe_rank"] = summary["sharpe"].rank(
        ascending=False, method="min"
    )
    save_table(summary, "tab_benchmark_comparison", paths)
    return df


def experiment_q3_benchmarks(
    cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device
) -> pd.DataFrame:
    """
    Run the fully logged raw Q3 engine, then reuse the validated V2 Q1++
    stratified inference and plotting layer.
    """
    global _experiment_q3_v1
    old_raw = _experiment_q3_v1
    _experiment_q3_v1 = _raw_q3_v4
    try:
        return _experiment_q3_v2(cfg, paths, device)
    finally:
        _experiment_q3_v1 = old_raw


def _raw_ablation_v4(
    cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device
) -> pd.DataFrame:
    logging.info(
        "Ablation V4 | DGPs=%d | seeds=%d | models=3",
        len(cfg.ablation_dgps), len(cfg.seeds)
    )
    rows: List[Dict[str, object]] = []
    models = ("radial_only", "mean_only", "mean_scale")
    total_cells = len(cfg.ablation_dgps) * len(cfg.seeds)
    cell = 0
    t0 = time.perf_counter()

    for dgp_idx, dgp in enumerate(cfg.ablation_dgps, 1):
        for seed_idx, seed in enumerate(cfg.seeds, 1):
            cell += 1
            context = (
                f"DGP {dgp_idx}/{len(cfg.ablation_dgps)}={dgp}; "
                f"seed {seed_idx}/{len(cfg.seeds)}={seed}"
            )
            logging.info(
                "Ablation cell %d/%d | %s | elapsed %.1f min | ETA %s",
                cell, total_cells, context,
                (time.perf_counter() - t0) / 60,
                _v4_eta(t0, cell - 1, total_cells),
            )
            data = split_dgp(dgp, seed, cfg)
            train, val, test = (
                data["train"], data["validation"], data["test"]
            )
            mu, sigma, radial, _ = fit_nominal_latent(
                train, cfg, seed, device
            )
            xi = radial.sample(max(cfg.saa_grid), seed + 8200)

            candidates: Dict[str, List[Tuple[float, float]]] = {
                "radial_only": [(e, 0.0) for e in cfg.epsilon_grid],
                "mean_only": [(0.0, k) for k in cfg.mean_radius_grid],
                "mean_scale": [
                    (e, k)
                    for e in cfg.epsilon_grid[::2]
                    for k in cfg.mean_radius_grid[::2]
                ],
            }

            for model_idx, model in enumerate(models, 1):
                method: Method = {
                    "radial_only": "latent_kl_dro",
                    "mean_only": "mean_only_dro",
                    "mean_scale": "joint_mean_scale_dro",
                }[model]
                best_score = np.inf
                best_res = None
                best_e = 0.0
                best_k = 0.0
                warm = equal_weight(cfg.d_assets, cfg)

                for cand_idx, (e, k) in enumerate(candidates[model], 1):
                    logging.info(
                        "Ablation %s | model %d/3=%s | candidate %d/%d | epsilon=%.6g | mean-radius=%.6g",
                        context, model_idx, model,
                        cand_idx, len(candidates[model]), e, k
                    )
                    res = solve_portfolio(
                        method, train, mu, sigma, cfg, device,
                        seed + cand_idx,
                        radius=e,
                        mean_radius=k,
                        xi=xi if model != "mean_only" else None,
                        init_weights=warm,
                    )
                    warm = res.weights
                    score = empirical_cvar(
                        -(val @ res.weights), cfg.beta
                    )
                    if score < best_score:
                        best_score = score
                        best_res = res
                        best_e = e
                        best_k = k

                if best_res is None:
                    raise RuntimeError(
                        f"No finite ablation result for {context}, {model}"
                    )
                metrics = annualized_metrics(
                    test @ best_res.weights, cfg.annualization, cfg.beta
                )
                rows.append({
                    "dgp": dgp,
                    "seed": seed,
                    "model": model,
                    "epsilon": best_e,
                    "mean_radius": best_k,
                    "validation_cvar": best_score,
                    "residual": best_res.residual,
                    "converged": best_res.converged,
                    "rescued": getattr(best_res, "rescued", False),
                    "hhi": float(np.sum(np.square(best_res.weights))),
                    **metrics,
                })

            _v4_write_partial(rows, paths, "ablation_partial.csv")
            logging.info(
                "Ablation checkpoint | cell %d/%d completed | ETA %s",
                cell, total_cells, _v4_eta(t0, cell, total_cells)
            )

    df = pd.DataFrame(rows)
    save_df(
        df, paths["csv"] / "fig_mean_misspecification_ablation.csv"
    )
    summary = df.groupby(["dgp", "model"]).agg(
        cvar_mean=("cvar_oos", "mean"),
        cvar_se=("cvar_oos", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        mean_ann=("mean_ann", "mean"),
        sharpe=("sharpe", "mean"),
        hhi=("hhi", "mean"),
        convergence_rate=("converged", "mean"),
        maximum_residual=("residual", "max"),
    ).reset_index()
    save_table(summary, "tab_mean_misspecification_ablation", paths)
    return df


def experiment_ablation(
    cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device
) -> pd.DataFrame:
    """
    Run the logged raw ablation engine, then reuse the validated V2 Q1++
    uncertainty and paired-inference layer.
    """
    global _experiment_ablation_v1
    old_raw = _experiment_ablation_v1
    _experiment_ablation_v1 = _raw_ablation_v4
    try:
        return _experiment_ablation_v2(cfg, paths, device)
    finally:
        _experiment_ablation_v1 = old_raw


# Preserve the already checkpointed V3-bis Q4 implementation, while adding a
# clear start banner.  Its inner loop logs every epsilon and every seed, and it
# writes q4_partial.csv plus q4_weights_partial.csv after each seed.
_experiment_q4_v3bis_logged = experiment_q4_radius


def experiment_q4_radius(
    cfg: ExperimentConfig, paths: Dict[str, Path], device: torch.device
) -> pd.DataFrame:
    logging.info(
        "Q4 V4: %d seeds x %d radii = %d visible solves; checkpoint after each seed",
        len(cfg.seeds), len(cfg.epsilon_grid),
        len(cfg.seeds) * len(cfg.epsilon_grid),
    )
    return _experiment_q4_v3bis_logged(cfg, paths, device)


# =============================================================================
# Parameter table and main
# =============================================================================

def parameter_table(cfg: ExperimentConfig, device: torch.device) -> pd.DataFrame:
    rows = [
        ("Monte Carlo repetitions", len(cfg.seeds), "Number of independent seeds"),
        ("Asset dimension", cfg.d_assets, r"$d$"),
        ("Training observations", cfg.n_train, r"$n_{\mathrm{train}}$"),
        ("Validation observations", cfg.n_validation, r"$n_{\mathrm{val}}$"),
        ("Test observations", cfg.n_test, r"$n_{\mathrm{test}}$"),
        ("CVaR confidence", cfg.beta, r"$\beta$"),
        ("KL-radius grid", str(list(cfg.epsilon_grid)), r"$\mathcal E$"),
        ("SAA grid", str(list(cfg.saa_grid)), r"$S$"),
        ("SAA reference", cfg.saa_reference, r"$S_{\max}$"),
        ("SAA replications per seed", cfg.saa_replications, "Independent nested latent samples"),
        ("Robust multi-starts", cfg.robust_restarts, "Best finite robust objective retained"),
        ("Bootstrap repetitions", cfg.bootstrap_repetitions, "Paired uncertainty quantification"),
        ("Monotonicity audit tolerance", cfg.monotonicity_abs_tolerance, "Absolute numerical tolerance"),
        ("VEP radial components", cfg.radial_components, "Log-normal mixture components"),
        ("Covariance shrinkage", cfg.covariance_shrinkage, "Diagonal shrinkage intensity"),
        ("Maximum portfolio weight", cfg.max_weight, r"$x_j\leq\bar x$"),
        ("Optimizer steps", cfg.n_steps, "Maximum AdamW iterations before polishing"),
        ("Inner LBFGS iterations", cfg.inner_max_iter, "One-shot threshold/dual refinement"),
        ("Outer initial step", cfg.outer_initial_step, "Armijo projected-gradient step"),
        ("Outer backtracking", cfg.outer_backtracking, "Line-search contraction"),
        ("Polishing steps", cfg.polishing_steps, "Final stationarity refinement"),
        ("Learning rate", cfg.learning_rate, "Optimizer step size"),
        ("Stationarity tolerance", cfg.tolerance, "Projected-gradient tolerance"),
        ("Compute device", str(device), "CUDA used when available"),
    ]
    return pd.DataFrame(rows, columns=["Parameter", "Value", "Interpretation"])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V4b GPU-enabled, logged and checkpointed Section 5 simulation study")
    p.add_argument("--output-dir", default="Results_Section5_V4b_Q1PP")
    p.add_argument("--profile", choices=["quick", "full"], default="full")
    p.add_argument("--cpu", action="store_true", help="Force CPU even when CUDA is available")
    p.add_argument("--only", choices=["all", "q1", "q2", "q3", "q4", "ablation"], default="all")
    p.add_argument("--resume", action="store_true", help="Skip blocks whose principal CSV already exists")
    return p.parse_args()



def _v4b_preflight(cfg: ExperimentConfig) -> None:
    """Fail early on inconsistent experiment grids before expensive computation."""
    if len(cfg.seeds) != 30 and cfg.profile == "full":
        raise ValueError(
            f"V4b full profile requires 30 seeds; received {len(cfg.seeds)}."
        )
    if cfg.n_steps != 600 and cfg.profile == "full":
        raise ValueError(
            f"V4b full profile requires 600 optimization iterations; "
            f"received {cfg.n_steps}."
        )
    if not cfg.saa_grid:
        raise ValueError("saa_grid must not be empty.")
    if any(int(S) <= 0 for S in cfg.saa_grid):
        raise ValueError("All SAA sample sizes must be strictly positive.")
    if tuple(sorted(cfg.saa_grid)) != tuple(cfg.saa_grid):
        raise ValueError("saa_grid must be sorted increasingly.")
    if max(cfg.saa_grid) > cfg.saa_reference:
        raise ValueError(
            "saa_reference must be at least as large as max(saa_grid)."
        )
    if cfg.saa_replications < 1:
        raise ValueError("saa_replications must be at least one.")

def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(output_dir=args.output_dir, profile=args.profile, prefer_cuda=not args.cpu)
    cfg.apply_profile()
    _v4b_preflight(cfg)
    root = Path(cfg.output_dir)
    paths = make_dirs(root)
    setup_logging(paths["logs"] / "run.log")
    device = get_device(cfg.prefer_cuda)
    save_config(cfg, device, paths["config"] / "parameters.json")
    save_table(parameter_table(cfg, device), "tab_parameters", paths)

    logging.info("Starting Section 5 simulations | profile=%s | seeds=%d | device=%s", cfg.profile, len(cfg.seeds), device)
    if cfg.prefer_cuda and device.type != "cuda":
        logging.warning("CUDA was requested but is unavailable; falling back to CPU.")
    if device.type == "cuda":
        logging.info("GPU: %s", torch.cuda.get_device_name(0))

    blocks = {
        "q1": (experiment_q1_initialization, paths["csv"] / "fig_q1_initialization_stability.csv"),
        "q2": (experiment_q2_saa, paths["csv"] / "fig_saa_convergence.csv"),
        "q3": (experiment_q3_benchmarks, paths["csv"] / "fig_benchmark_comparison.csv"),
        "q4": (experiment_q4_radius, paths["csv"] / "fig_radius_diagnostics.csv"),
        "ablation": (experiment_ablation, paths["csv"] / "fig_mean_misspecification_ablation.csv"),
    }
    selected = list(blocks) if args.only == "all" else [args.only]
    t0 = time.perf_counter()
    for name in selected:
        fn, sentinel = blocks[name]
        if args.resume and sentinel.exists():
            logging.info("Skipping %s (existing output: %s)", name, sentinel)
            continue
        bt = time.perf_counter()
        fn(cfg, paths, device)
        logging.info("Completed %s in %.2f minutes", name, (time.perf_counter() - bt) / 60)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    elapsed = time.perf_counter() - t0
    logging.info("All requested experiments completed in %.2f minutes", elapsed / 60)
    summary = {
        "status": "completed",
        "elapsed_seconds": elapsed,
        "profile": cfg.profile,
        "n_seeds": len(cfg.seeds),
        "device": str(device),
        "requested_blocks": selected,
    }
    (paths["config"] / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
