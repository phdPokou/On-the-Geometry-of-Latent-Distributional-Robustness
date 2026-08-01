from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import torch


# =============================================================================
# Configuration to edit
# =============================================================================

RETURNS_CSV = Path(r"C:/Users/fredy/OneDrive/Documents/Portfolio OR/portfolio_returns.csv")
SECTION5_SCRIPT = Path(r"C:/Users/fredy/Downloads/simulation_section5_vep_dro_v4b_logged_600iter_q1pp.py")
OUTPUT_DIR = Path(r"C:/Users/fredy/OneDrive/Documents/Portfolio OR/Results_Rolling_Backtest")

INITIAL_WINDOW = 1563
REBALANCE_EVERY = 20
VALIDATION_SIZE = 313          # last 20% of 1563, approximately
BETA = 0.95
ANNUALIZATION = 252
BASE_SEED = 20260730

# Long-only, fully invested. Set MAX_WEIGHT=1.0 to remove the cap.
MIN_WEIGHT = 0.0
MAX_WEIGHT = 0.35

# Radius grids. They are calibrated using validation data only.
KL_GRID = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10)
WASSERSTEIN_GRID = (0.0, 0.00010, 0.00025, 0.00050, 0.00100, 0.00200)

# Computational settings inherited from the Section 5 engine.
N_STEPS = 600
ROBUST_RESTARTS = 2
SAA_SIZE = 8192
RADIAL_FIT_STEPS = 300
PREFER_CUDA = True
DETERMINISTIC = False

ASSET_ORDER = [
    "AAPL", "MSFT", "NVDA", "TSLA", "GOOGL",
    "JPM", "GS", "BAC", "V",
    "XOM", "CVX", "FCX",
    "PG", "KO", "JNJ", "PFE", "WMT",
    "CAT", "BA", "UPS",
    "SPY", "QQQ", "GLD", "TLT",
]

METHOD_NAMES = {
    "equal_weight": "Equal weight",
    "minimum_variance": "Minimum variance",
    "nominal_cvar": "Nominal CVaR",
    "full_kl_dro": "Full KL-DRO",
    "wasserstein_dro": "Wasserstein DRO",
    "latent_kl_dro": "Latent KL-DRO",
}


# =============================================================================
# Loading the Section 5 engine
# =============================================================================

def load_section5_module(script_path: Path):
    if not script_path.exists():
        raise FileNotFoundError(f"Section 5 script not found: {script_path}")

    spec = importlib.util.spec_from_file_location("section5_engine", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to import the Section 5 script: {script_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# Validation and performance utilities
# =============================================================================

def empirical_cvar_from_log_returns(log_returns: np.ndarray, beta: float) -> float:
    losses = -np.asarray(log_returns, dtype=float)
    q = float(np.quantile(losses, beta))
    tail = losses[losses >= q]
    return float(tail.mean()) if tail.size else q


def omega_ratio(log_returns: np.ndarray, threshold_daily: float = 0.0) -> float:
    r = np.asarray(log_returns, dtype=float)
    excess = r - threshold_daily
    gains = float(np.clip(excess, 0.0, None).sum())
    losses = float(np.clip(-excess, 0.0, None).sum())
    return gains / losses if losses > 0.0 else np.inf


def performance_metrics(log_returns: np.ndarray, beta: float, annualization: int) -> Dict[str, float]:
    r = np.asarray(log_returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return {k: np.nan for k in (
            "annualized_return", "annualized_volatility", "sharpe_ratio",
            "omega_ratio", "cvar_95", "var_95", "max_drawdown",
            "terminal_wealth",
        )}

    annualized_return = float(np.exp(r.mean() * annualization) - 1.0)
    annualized_volatility = float(r.std(ddof=1) * math.sqrt(annualization))
    sharpe = (
        annualized_return / annualized_volatility
        if annualized_volatility > 0.0 else np.nan
    )

    cumulative_log_wealth = np.cumsum(r)
    wealth = np.exp(cumulative_log_wealth)
    running_peak = np.maximum.accumulate(wealth)
    drawdowns = wealth / running_peak - 1.0

    losses = -r
    var_95 = float(np.quantile(losses, beta))

    return {
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": float(sharpe),
        "omega_ratio": float(omega_ratio(r)),
        "cvar_95": empirical_cvar_from_log_returns(r, beta),
        "var_95": var_95,
        "max_drawdown": float(drawdowns.min()),
        "terminal_wealth": float(wealth[-1]),
    }


def select_radius_by_validation_cvar(
    engine,
    method: str,
    train: np.ndarray,
    validation: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    latent_model,
    cfg,
    device: torch.device,
    seed: int,
    grid: Iterable[float],
    saa_size: int,
) -> Tuple[float, object, pd.DataFrame]:
    """
    Select the radius using validation CVaR only. No out-of-sample observation
    is used in calibration.
    """
    xi = None
    if method == "latent_kl_dro":
        xi = latent_model.sample(saa_size, seed + 9001)

    best_radius: Optional[float] = None
    best_result = None
    best_score = np.inf
    warm_start = None
    rows = []

    for j, radius in enumerate(grid):
        result = engine.solve_portfolio(
            method=method,
            train=train,
            mu=mu,
            sigma=sigma,
            cfg=cfg,
            device=device,
            seed=seed + j,
            radius=float(radius),
            xi=xi,
            init_weights=warm_start,
            record_history=False,
        )

        warm_start = result.weights.copy()
        validation_returns = validation @ result.weights
        validation_cvar = empirical_cvar_from_log_returns(validation_returns, cfg.beta)
        validation_metrics = performance_metrics(
            validation_returns,
            beta=cfg.beta,
            annualization=cfg.annualization,
        )

        rows.append({
            "radius": float(radius),
            "validation_cvar": validation_cvar,
            "validation_return": validation_metrics["annualized_return"],
            "validation_sharpe": validation_metrics["sharpe_ratio"],
            "validation_omega": validation_metrics["omega_ratio"],
            "validation_max_drawdown": validation_metrics["max_drawdown"],
            "objective": result.objective,
            "residual": result.residual,
            "converged": result.converged,
        })

        if validation_cvar < best_score - 1e-14:
            best_score = validation_cvar
            best_radius = float(radius)
            best_result = result

    if best_result is None or best_radius is None:
        raise RuntimeError(f"No finite validation solution for {method}.")

    return best_radius, best_result, pd.DataFrame(rows)


# =============================================================================
# Rolling backtest
# =============================================================================

def run_rolling_backtest(
    returns: pd.DataFrame,
    engine,
    initial_window: int = INITIAL_WINDOW,
    rebalance_every: int = REBALANCE_EVERY,
    validation_size: int = VALIDATION_SIZE,
) -> Dict[str, object]:
    returns = returns.copy()
    returns.index = pd.to_datetime(returns.index)
    returns = returns.sort_index()
    returns = returns.loc[:, ASSET_ORDER].apply(pd.to_numeric, errors="coerce")

    if returns.isna().any().any():
        missing = int(returns.isna().sum().sum())
        raise ValueError(
            f"The return matrix contains {missing} missing values. "
            "Align and clean the data before optimization."
        )

    n_obs, n_assets = returns.shape
    if n_obs <= initial_window:
        raise ValueError("initial_window must be smaller than the number of observations.")
    if validation_size <= 0 or validation_size >= initial_window:
        raise ValueError("validation_size must lie strictly between 0 and initial_window.")

    n_oos = n_obs - initial_window
    if n_oos % rebalance_every != 0:
        raise ValueError(
            f"The out-of-sample length ({n_oos}) is not divisible by "
            f"rebalance_every ({rebalance_every})."
        )

    n_rebalances = n_oos // rebalance_every
    oos_index = returns.index[initial_window:]

    cfg = engine.ExperimentConfig(profile="full")
    cfg.d_assets = n_assets
    cfg.beta = BETA
    cfg.annualization = ANNUALIZATION
    cfg.min_weight = MIN_WEIGHT
    cfg.max_weight = MAX_WEIGHT
    cfg.epsilon_grid = tuple(KL_GRID)
    cfg.wasserstein_grid = tuple(WASSERSTEIN_GRID)
    cfg.n_steps = N_STEPS
    cfg.robust_restarts = ROBUST_RESTARTS
    cfg.radial_fit_steps = RADIAL_FIT_STEPS
    cfg.saa_grid = (SAA_SIZE,)
    cfg.saa_reference = SAA_SIZE
    cfg.prefer_cuda = PREFER_CUDA
    cfg.deterministic = DETERMINISTIC

    device = engine.get_device(cfg.prefer_cuda)
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    daily_weights = {
        method: pd.DataFrame(index=oos_index, columns=ASSET_ORDER, dtype=float)
        for method in METHOD_NAMES
    }
    rebalance_weights = {
        method: pd.DataFrame(index=range(n_rebalances), columns=ASSET_ORDER, dtype=float)
        for method in METHOD_NAMES
    }

    selected_radii = []
    validation_curves = []
    optimization_audit = []

    start_time = time.perf_counter()

    for rebalance_id in range(n_rebalances):
        # Fixed-length rolling estimation window, exactly as requested:
        # [0:1563], [20:1583], [40:1603], ...
        train_start = rebalance_id * rebalance_every
        train_end = train_start + initial_window
        hold_start = train_end
        hold_end = hold_start + rebalance_every

        estimation_window = returns.iloc[train_start:train_end]
        model_train_df = estimation_window.iloc[:-validation_size]
        validation_df = estimation_window.iloc[-validation_size:]
        holding_df = returns.iloc[hold_start:hold_end]

        model_train = model_train_df.to_numpy(dtype=np.float64)
        validation = validation_df.to_numpy(dtype=np.float64)

        seed = BASE_SEED + 10000 * rebalance_id

        mu, sigma, latent_model, _ = engine.fit_nominal_latent(
            model_train,
            cfg,
            seed,
            device,
        )

        method_results = {}

        # Equal weight
        w_equal = engine.equal_weight(n_assets, cfg)
        method_results["equal_weight"] = {
            "weights": w_equal,
            "objective": np.nan,
            "residual": np.nan,
            "converged": True,
            "radius": np.nan,
        }

        # Minimum variance and nominal CVaR
        for method, seed_offset in (
            ("minimum_variance", 100),
            ("nominal_cvar", 200),
        ):
            result = engine.solve_portfolio(
                method=method,
                train=model_train,
                mu=mu,
                sigma=sigma,
                cfg=cfg,
                device=device,
                seed=seed + seed_offset,
            )
            method_results[method] = {
                "weights": result.weights,
                "objective": result.objective,
                "residual": result.residual,
                "converged": result.converged,
                "radius": np.nan,
            }

        # DRO models: identical temporal validation protocol, no OOS look-ahead
        for method, grid, seed_offset in (
            ("full_kl_dro", KL_GRID, 300),
            ("wasserstein_dro", WASSERSTEIN_GRID, 400),
            ("latent_kl_dro", KL_GRID, 500),
        ):
            radius, result, curve = select_radius_by_validation_cvar(
                engine=engine,
                method=method,
                train=model_train,
                validation=validation,
                mu=mu,
                sigma=sigma,
                latent_model=latent_model,
                cfg=cfg,
                device=device,
                seed=seed + seed_offset,
                grid=grid,
                saa_size=SAA_SIZE,
            )

            method_results[method] = {
                "weights": result.weights,
                "objective": result.objective,
                "residual": result.residual,
                "converged": result.converged,
                "radius": radius,
            }

            curve["rebalance_id"] = rebalance_id
            curve["method"] = method
            curve["estimation_start"] = estimation_window.index[0]
            curve["estimation_end"] = estimation_window.index[-1]
            curve["holding_start"] = holding_df.index[0]
            curve["holding_end"] = holding_df.index[-1]
            validation_curves.append(curve)

            selected_radii.append({
                "rebalance_id": rebalance_id,
                "method": method,
                "selected_radius": radius,
                "estimation_start": estimation_window.index[0],
                "estimation_end": estimation_window.index[-1],
                "holding_start": holding_df.index[0],
                "holding_end": holding_df.index[-1],
            })

        # Store one 24-vector per rebalance and repeat it over the next 20 days.
        holding_dates = holding_df.index
        for method, result_info in method_results.items():
            weights = np.asarray(result_info["weights"], dtype=float)
            rebalance_weights[method].iloc[rebalance_id, :] = weights
            daily_weights[method].loc[holding_dates, :] = weights

            optimization_audit.append({
                "rebalance_id": rebalance_id,
                "method": method,
                "estimation_start": estimation_window.index[0],
                "estimation_end": estimation_window.index[-1],
                "holding_start": holding_df.index[0],
                "holding_end": holding_df.index[-1],
                "objective": result_info["objective"],
                "residual": result_info["residual"],
                "converged": result_info["converged"],
                "selected_radius": result_info["radius"],
                "weight_sum": float(weights.sum()),
                "min_weight": float(weights.min()),
                "max_weight": float(weights.max()),
                "hhi": float(np.square(weights).sum()),
            })

        elapsed = time.perf_counter() - start_time
        print(
            f"Rebalance {rebalance_id + 1:02d}/{n_rebalances} | "
            f"estimation {estimation_window.index[0].date()} -> "
            f"{estimation_window.index[-1].date()} | "
            f"holding {holding_df.index[0].date()} -> "
            f"{holding_df.index[-1].date()} | "
            f"elapsed {elapsed / 60:.1f} min"
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Portfolio log returns. This follows the user's convention r_p,t = w_t' r_t.
    oos_returns = returns.iloc[initial_window:].copy()
    portfolio_returns = pd.DataFrame(index=oos_index, dtype=float)

    for method, display_name in METHOD_NAMES.items():
        w = daily_weights[method].astype(float)
        portfolio_returns[display_name] = (oos_returns * w).sum(axis=1)

    cumulative_log_returns = portfolio_returns.cumsum()
    cumulative_wealth = np.exp(cumulative_log_returns)

    metrics = pd.DataFrame({
        method_name: performance_metrics(
            portfolio_returns[method_name].to_numpy(),
            beta=BETA,
            annualization=ANNUALIZATION,
        )
        for method_name in portfolio_returns.columns
    }).T
    metrics.index.name = "Method"

    return {
        "config": cfg,
        "device": str(device),
        "daily_weights": daily_weights,
        "rebalance_weights": rebalance_weights,
        "portfolio_returns": portfolio_returns,
        "cumulative_log_returns": cumulative_log_returns,
        "cumulative_wealth": cumulative_wealth,
        "metrics": metrics,
        "selected_radii": pd.DataFrame(selected_radii),
        "validation_curves": pd.concat(validation_curves, ignore_index=True),
        "optimization_audit": pd.DataFrame(optimization_audit),
    }


# =============================================================================
# Execution
# =============================================================================

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RETURNS_CSV)
    if "Date" not in raw.columns:
        raise ValueError("RETURNS_CSV must contain a Date column.")

    raw["Date"] = pd.to_datetime(raw["Date"], errors="raise")
    returns = raw.set_index("Date")

    missing_assets = [asset for asset in ASSET_ORDER if asset not in returns.columns]
    if missing_assets:
        raise ValueError(f"Missing assets in the returns file: {missing_assets}")

    engine = load_section5_module(SECTION5_SCRIPT)
    results = run_rolling_backtest(returns, engine)

    # Daily 1760 x 24 matrices and 88 x 24 rebalance matrices
    for method, display_name in METHOD_NAMES.items():
        stem = method
        results["daily_weights"][method].to_csv(
            OUTPUT_DIR / f"weights_daily_{stem}.csv",
            index=True,
        )
        results["rebalance_weights"][method].to_csv(
            OUTPUT_DIR / f"weights_rebalance_{stem}.csv",
            index=True,
        )

    results["portfolio_returns"].to_csv(OUTPUT_DIR / "portfolio_log_returns.csv")
    results["cumulative_log_returns"].to_csv(OUTPUT_DIR / "cumulative_log_returns.csv")
    results["cumulative_wealth"].to_csv(OUTPUT_DIR / "cumulative_wealth.csv")
    results["metrics"].to_csv(OUTPUT_DIR / "performance_metrics.csv")
    results["selected_radii"].to_csv(OUTPUT_DIR / "selected_radii.csv", index=False)
    results["validation_curves"].to_csv(OUTPUT_DIR / "validation_curves.csv", index=False)
    results["optimization_audit"].to_csv(OUTPUT_DIR / "optimization_audit.csv", index=False)

    config_payload = {
        "initial_window": INITIAL_WINDOW,
        "rebalance_every": REBALANCE_EVERY,
        "validation_size": VALIDATION_SIZE,
        "beta": BETA,
        "annualization": ANNUALIZATION,
        "min_weight": MIN_WEIGHT,
        "max_weight": MAX_WEIGHT,
        "kl_grid": list(KL_GRID),
        "wasserstein_grid": list(WASSERSTEIN_GRID),
        "n_steps": N_STEPS,
        "robust_restarts": ROBUST_RESTARTS,
        "saa_size": SAA_SIZE,
        "radial_fit_steps": RADIAL_FIT_STEPS,
        "assets": ASSET_ORDER,
        "methods": METHOD_NAMES,
        "device": results["device"],
    }
    (OUTPUT_DIR / "backtest_config.json").write_text(
        json.dumps(config_payload, indent=2),
        encoding="utf-8",
    )

    print("\nPerformance summary:\n")
    print(results["metrics"].round(6))
    print(f"\nFiles saved to: {OUTPUT_DIR}")
