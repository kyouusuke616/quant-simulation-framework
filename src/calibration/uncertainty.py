"""Sampling uncertainty of the GBM calibration and its propagation to risk (E7.2).

Daily log returns r_1..r_n are assumed, unless stated otherwise, i.i.d.
N(m, s_d^2) (constant-parameter GBM sampled on a 252-day grid). The
calibration of ``calibration.estimation.estimate_gbm_params`` is

    sigma = sqrt(252) * std(r, ddof=1)          [year^-1/2]
    mu    = 252 * mean(r) + sigma^2 / 2         [year^-1, price drift]

Units: ``mu`` in year^-1, ``sigma`` in year^-1/2, ``s0`` and every price,
mean and VaR in the asset currency, ``horizon`` in years.

Three separate sources of error must not be mixed:

* Monte Carlo error (E1, ``simulation.report.risk_intervals``,
  ``interval_kind == "monte_carlo_estimator"``): the error of simulated point
  estimates with mu and sigma held fixed.
* Calibration uncertainty (this module, ``interval_kind ==
  "calibration_uncertainty"``): the frequentist sampling distribution of the
  estimators (mu_hat, sigma_hat) under the assumed model, pushed through the
  analytic terminal metrics. It is neither a predictive interval for prices
  nor a Bayesian posterior; it excludes model error and Monte Carlo error.
  Price bands are not guaranteed forecasts.
* Model error (E7.1, ``validation.diagnostics.gbm_diagnostics``): tests of
  whether the i.i.d. normal GBM is adequate. They are not expressed in price
  units and do not quantify the error of model risk numbers.

References (primary sources not re-read for this implementation):
Kunsch (1989), Annals of Statistics 17(3):1217-1241, doi:10.1214/aos/1176347265;
Hall, Horowitz & Jing (1995), Biometrika 82(3):561-574,
doi:10.1093/biomet/82.3.561; Lahiri (2003), Resampling Methods for Dependent
Data, Springer, doi:10.1007/978-1-4757-3803-2; Efron (1979), Annals of
Statistics 7(1):1-26, doi:10.1214/aos/1176344552.
"""

from __future__ import annotations

import math
import warnings
from numbers import Real
from typing import Any

import numpy as np
from scipy import stats

from calibration.estimation import TRADING_DAYS, log_returns
from forecasting.uncertainty import block_indices

MIN_RETURNS = 3
# Same rounding-tolerant degeneracy rule as validation.diagnostics: a series
# whose spread is at most 64 float64 ulps of max|r| is treated as constant.
_DEGENERATE_ULPS = 64
# Working-memory budget for one bootstrap batch (indices + gathered values).
_BATCH_BYTES = 64 * 2**20
_RNG_CONVENTION = "NumPy default_rng(seed) / PCG64"
_UNITS = {"mu": "year^-1", "sigma": "year^-1/2", "prices": "asset currency",
          "horizon": "years", "var": "asset currency"}
_DRIFT_WARNING = ("With few years of data the standard error of the annual drift "
                  "is very large (approximately sigma/sqrt(years)); the sign of mu "
                  "is usually not identified from history.")
_CALIBRATION_MEANING = (
    "Frequentist sampling distribution of the calibration estimators (mu, sigma) "
    "under the assumed model, propagated to analytic GBM terminal metrics. Not a "
    "predictive interval for prices and not a Bayesian posterior; it excludes "
    "model error and Monte Carlo error. Price bands are not guaranteed forecasts.")


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------

def _real(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number (bool rejected)")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _integer(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (bool rejected)")
    return int(value)


def _level(level: Any) -> tuple[float, float]:
    """Validate 0 < level < 1 and return (level, z) with z finite."""
    level = _real("level", level)
    if not 0 < level < 1:
        raise ValueError("level must lie strictly between 0 and 1")
    z = float(stats.norm.isf((1 - level) / 2))
    if not math.isfinite(z) or z <= 0:
        raise ValueError("level is too close to 0 or 1 for a finite normal quantile")
    return level, z


def _as_returns(returns: Any) -> np.ndarray:
    """Return a float64 copy of finite 1D daily log returns with n >= 3."""
    try:
        raw = np.asarray(returns)
    except (TypeError, ValueError) as exc:
        raise ValueError("returns must be a 1D array of finite real numbers") from exc
    if raw.dtype.kind == "b":
        raise ValueError("returns must be real numbers, not booleans")
    if raw.dtype.kind not in "iuf":
        raise ValueError("returns must be a 1D array of finite real numbers")
    if raw.ndim != 1:
        raise ValueError(f"returns must be one-dimensional, got shape {raw.shape}")
    x = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(x)):
        raise ValueError("returns must be finite (no nan or inf)")
    if x.size < MIN_RETURNS:
        raise ValueError(f"at least {MIN_RETURNS} returns are required, got {x.size}")
    return x


def _is_constant(x: np.ndarray) -> bool:
    top = float(np.max(np.abs(x)))
    return top == 0 or float(np.ptp(x)) <= _DEGENERATE_ULPS * np.finfo(np.float64).eps * top


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} exceeds finite float64 precision")
    return value


def _daily_moments(x: np.ndarray) -> tuple[float, float, bool]:
    """(mean, std ddof=1, degenerate) computed on max|x|-scaled data."""
    if _is_constant(x):
        return _finite("mean of returns", float(np.mean(x))), 0.0, True
    scale = float(np.max(np.abs(x)))
    y = x / scale
    return (_finite("mean of returns", float(np.mean(y)) * scale),
            _finite("std of returns", float(np.std(y, ddof=1)) * scale), False)


def returns_from_prices(prices: Any) -> np.ndarray:
    """Daily log returns (float64 array) from prices via ``log_returns``."""
    return np.asarray(log_returns(prices), dtype=np.float64)


# --------------------------------------------------------------------------
# Drift standard error and sigma intervals
# --------------------------------------------------------------------------

def drift_standard_error(returns: Any, *, level: float = 0.95) -> dict[str, Any]:
    """Standard error and normal interval of the annual price drift ``mu``.

    Under i.i.d. N(m, s_d^2) returns, with sigma_a = sqrt(252)*s_d:

        SE(252*m_hat)  = s_d*sqrt(252)/sqrt(n) = sigma_a/sqrt(years), years = n/252
        Var(sigma_hat^2/2) ~= sigma_a^4 / (2(n-1))
        SE(mu_hat)     = sqrt(252*sigma_a^2/n + sigma_a^4/(2(n-1)))

    mean and variance of a normal sample are independent, so no covariance
    term enters. sigma_a is replaced by its estimate. The interval is
    mu_hat -/+ z*SE with z = norm.isf((1-level)/2) (asymptotic, normal).
    Constant returns give SE = 0 and a degenerate interval, with a note.
    """
    x = _as_returns(returns)
    level, z = _level(level)
    n = x.size
    mean, s_d, degenerate = _daily_moments(x)
    sigma = _finite("sigma", s_d * math.sqrt(TRADING_DAYS))
    mu = _finite("mu", TRADING_DAYS * mean + 0.5 * sigma * sigma)
    years = n / TRADING_DAYS
    se_log = sigma / math.sqrt(years)
    se_sigma_term = _finite("SE", sigma * sigma / math.sqrt(2 * (n - 1)))
    se_mu = _finite("SE(mu)", math.hypot(se_log, se_sigma_term))
    return {
        "estimand": "mu (annual price drift)",
        "unit": _UNITS["mu"],
        "n_returns": n,
        "years": years,
        "mu": mu,
        "annual_log_drift": TRADING_DAYS * mean,
        "se_annual_log_drift": se_log,
        "se_mu": se_mu,
        "level": level,
        "z": z,
        "interval": [_finite("interval", mu - z * se_mu), _finite("interval", mu + z * se_mu)],
        "method": "asymptotic normal, i.i.d. normal returns",
        "warning": _DRIFT_WARNING,
        "note": ("constant returns: zero sample variance, degenerate interval"
                 if degenerate else None),
    }


def sigma_chi2_interval(returns: Any, *, level: float = 0.95) -> dict[str, Any]:
    """Exact chi-square interval for annual sigma under i.i.d. normality.

    (n-1)s^2/s_d^2 ~ chi2(n-1) gives, for a = 1-level,

        [s*sqrt((n-1)/chi2_{1-a/2,n-1}), s*sqrt((n-1)/chi2_{a/2,n-1})] * sqrt(252).

    Valid only for i.i.d. normal returns. In the researcher's Monte Carlo the
    nominal 95% interval covered 0.94 with normal data but only 0.36-0.47
    under GARCH volatility clustering; use the block bootstrap then.
    Constant returns give the degenerate interval [0, 0] with a note.
    """
    x = _as_returns(returns)
    level, _ = _level(level)
    n = x.size
    _, s_d, degenerate = _daily_moments(x)
    a = 1 - level
    df = n - 1
    q_hi = float(stats.chi2.isf(a / 2, df))   # chi2_{1-a/2, n-1}
    q_lo = float(stats.chi2.ppf(a / 2, df))   # chi2_{a/2, n-1}
    if not (math.isfinite(q_hi) and q_lo > 0 and math.isfinite(q_lo)):
        raise ValueError("level gives a non-finite chi-square quantile")
    sigma = _finite("sigma", s_d * math.sqrt(TRADING_DAYS))
    lower = _finite("interval", sigma * math.sqrt(df / q_hi))
    upper = _finite("interval", sigma * math.sqrt(df / q_lo))
    return {
        "estimand": "sigma (annual volatility)",
        "unit": _UNITS["sigma"],
        "sigma": sigma,
        "level": level,
        "df": df,
        "interval": [lower, upper],
        "method": "chi-square, i.i.d. normal returns",
        "validity": ("exact only under i.i.d. normality; researcher Monte Carlo: "
                     "coverage 0.94 (normal data) but 0.36-0.47 under GARCH"),
        "note": ("constant returns: zero sample variance, degenerate interval [0, 0]"
                 if degenerate else None),
    }


def default_block_length(n: int) -> int:
    """Default moving-block length max(10, ceil(n**(1/3)))."""
    return max(10, math.ceil(n ** (1 / 3)))


def _block_length(n: int, block_length: Any) -> int:
    length = default_block_length(n) if block_length is None else _integer(
        "block_length", block_length, 1)
    if length > n:
        raise ValueError(f"block_length {length} exceeds the number of returns {n}"
                         + (" (default needs n >= 10)" if block_length is None else ""))
    if n / length < 10:
        warnings.warn(f"only {n / length:.1f} blocks of length {length} fit in "
                      f"n = {n} returns (< 10); bootstrap intervals are unreliable",
                      RuntimeWarning, stacklevel=3)
    return length


def _bootstrap_moments(x: np.ndarray, length: int, replicates: int,
                       seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Daily mean and std (ddof=1) of moving-block resamples, in batches.

    One ``default_rng(seed)`` feeds ``block_indices`` batch after batch; the
    batch size depends only on n, so the same inputs reproduce. Peak working
    memory is about 4*8*batch*n bytes (block-start expansion, indices,
    gathered values, std temporary) <= 64 MiB, plus the O(replicates)
    outputs; resampled histories are never retained.
    """
    n = x.size
    batch = max(1, min(replicates, _BATCH_BYTES // (32 * n)))
    scale = float(np.max(np.abs(x))) or 1.0
    y = x / scale
    rng = np.random.default_rng(seed)
    means = np.empty(replicates)
    stds = np.empty(replicates)
    for start in range(0, replicates, batch):
        rows = min(batch, replicates - start)
        sample = y[block_indices(n, length, rows, rng=rng)]
        means[start:start + rows] = sample.mean(axis=1)
        stds[start:start + rows] = sample.std(axis=1, ddof=1)
    means *= scale
    stds *= scale
    if not (np.all(np.isfinite(means)) and np.all(np.isfinite(stds))):
        raise ValueError("bootstrap moments exceed finite float64 precision")
    return means, stds, batch


def sigma_block_bootstrap_interval(returns: Any, *, level: float = 0.95,
                                   replicates: int = 2000,
                                   block_length: int | None = None,
                                   seed: int = 42) -> dict[str, Any]:
    """Percentile moving-block bootstrap interval for annual sigma.

    Resamples returns with ``forecasting.uncertainty.block_indices``
    (Kunsch 1989; Hall, Horowitz & Jing 1995; Lahiri 2003), computes
    std(ddof=1)*sqrt(252) per replicate and returns the (1-level)/2 and
    (1+level)/2 percentiles. Default block length max(10, ceil(n**(1/3)));
    a RuntimeWarning is issued when n/L < 10, and L > n is rejected.

    Robust to weak dependence, but not exact: in the researcher's Monte Carlo
    under persistent GARCH(1,1) (alpha=0.1, beta=0.85), n = 750, the nominal
    95% interval covered 0.70-0.79 depending on L, far better than the
    chi-square interval but still below nominal. Constant returns give [0, 0].
    """
    x = _as_returns(returns)
    level, _ = _level(level)
    replicates = _integer("replicates", replicates, 2)
    seed = _integer("seed", seed, 0)
    n = x.size
    length = _block_length(n, block_length)
    _, s_d, degenerate = _daily_moments(x)
    if degenerate:
        stds = np.zeros(replicates)
        batch = replicates
    else:
        _, stds, batch = _bootstrap_moments(x, length, replicates, seed)
    sig = stds * math.sqrt(TRADING_DAYS)
    lower, upper = np.quantile(sig, [(1 - level) / 2, (1 + level) / 2])
    return {
        "estimand": "sigma (annual volatility)",
        "unit": _UNITS["sigma"],
        "sigma": _finite("sigma", s_d * math.sqrt(TRADING_DAYS)),
        "level": level,
        "interval": [_finite("interval", lower), _finite("interval", upper)],
        "method": "moving-block bootstrap, percentile",
        "block_length": length,
        "n_blocks_ratio": n / length,
        "replicates": replicates,
        "seed": seed,
        "rng": _RNG_CONVENTION,
        "batch_size": batch,
        "validity": ("approximate under weak dependence; researcher Monte Carlo under "
                     "GARCH(1,1) alpha=0.1 beta=0.85, n=750: coverage 0.70-0.79 at "
                     "nominal 0.95"),
        "note": ("constant returns: zero sample variance, degenerate interval [0, 0]"
                 if degenerate else None),
    }


# --------------------------------------------------------------------------
# Propagation to risk metrics
# --------------------------------------------------------------------------

def _summary(values: np.ndarray, level: float) -> dict[str, float]:
    lo, med, hi = np.quantile(values, [(1 - level) / 2, 0.5, (1 + level) / 2])
    return {"lower": _finite("band", lo), "median": _finite("band", med),
            "upper": _finite("band", hi)}


def propagate_parameter_uncertainty(returns: Any, s0: float, horizon: float,
                                    alpha: float = 0.95, *, draws: int = 2000,
                                    level: float = 0.95, method: str = "parametric",
                                    seed: int = 42,
                                    block_length: int | None = None) -> dict[str, Any]:
    """Parameter bootstrap of analytic GBM terminal metrics.

    Draws (mu*, sigma*) from the sampling distribution of the calibration:

    * ``"parametric"`` (i.i.d. normal): m* = m_hat + s/sqrt(n)*Z,
      s*^2 = s^2*C/(n-1) with Z ~ N(0,1), C ~ chi2(n-1) independent; then
      sigma* = s*sqrt(252), mu* = 252*m* + sigma*^2/2. RNG: one
      default_rng(seed) draws Z (``standard_normal(draws)``) then C
      (``chisquare(n-1, draws)``).
    * ``"block_bootstrap"``: returns are resampled with ``block_indices``
      (see ``sigma_block_bootstrap_interval``) and (mu*, sigma*) recomputed
      with the formula of ``estimate_gbm_params`` (ddof=1).

    For each draw the analytic metrics of
    ``validation.calibration_sensitivity._terminal_metrics`` (a private helper
    reused read-only, imported lazily; no public wrapper is added there) give
    E[S_T], VaR_alpha = s0 - Q_{1-alpha} and terminal quantiles Q_p. The result
    reports, for mu, sigma, mean, var and each quantile, the median and the
    (1-level)/2, (1+level)/2 percentiles across draws, labelled
    ``interval_kind = "calibration_uncertainty"``. See the module docstring for
    what this band is not. Constant returns give identical draws and a note.

    s0 > 0 (asset currency), horizon >= 0 (years), 0 < alpha < 1. A draw whose
    metrics are not representable raises ValueError. Time is O(draws) Python
    calls; memory is O(draws) plus one bootstrap batch (<= 64 MiB).
    """
    from validation.calibration_sensitivity import _terminal_metrics
    from validation.statistics import QUANTILES

    x = _as_returns(returns)
    level, _ = _level(level)
    s0 = _real("s0", s0)
    horizon = _real("horizon", horizon)
    alpha = _real("alpha", alpha)
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    if horizon < 0:
        raise ValueError("horizon must be non-negative")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    draws = _integer("draws", draws, 1)
    seed = _integer("seed", seed, 0)
    if not isinstance(method, str) or method not in ("parametric", "block_bootstrap"):
        raise ValueError("method must be 'parametric' or 'block_bootstrap'")

    n = x.size
    mean, s_d, degenerate = _daily_moments(x)
    sigma_hat = _finite("sigma", s_d * math.sqrt(TRADING_DAYS))
    mu_hat = _finite("mu", TRADING_DAYS * mean + 0.5 * sigma_hat ** 2)
    sampling: dict[str, Any] = {"method": method, "draws": draws, "seed": seed,
                                "rng": _RNG_CONVENTION}
    if method == "parametric":
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(draws)
        c = rng.chisquare(n - 1, draws)
        m_star = mean + s_d / math.sqrt(n) * z
        s_star = s_d * np.sqrt(c / (n - 1))
        sampling["draw_order"] = "Z = standard_normal(draws), then C = chisquare(n-1, draws)"
    else:
        length = _block_length(n, block_length)
        sampling.update(block_length=length, n_blocks_ratio=n / length)
        if degenerate:
            m_star, s_star = np.full(draws, mean), np.zeros(draws)
        else:
            m_star, s_star, batch = _bootstrap_moments(x, length, draws, seed)
            sampling["batch_size"] = batch
    with np.errstate(over="ignore", invalid="ignore"):
        sigma_star = s_star * math.sqrt(TRADING_DAYS)
        mu_star = TRADING_DAYS * m_star + 0.5 * sigma_star ** 2
    if not (np.all(np.isfinite(mu_star)) and np.all(np.isfinite(sigma_star))):
        raise ValueError("parameter draws exceed finite float64 precision")

    keys = [str(p) for p in QUANTILES]
    means = np.empty(draws)
    var = np.empty(draws)
    quants = np.empty((len(keys), draws))
    for i in range(draws):
        try:
            metrics = _terminal_metrics(s0, float(mu_star[i]), float(sigma_star[i]),
                                        horizon, alpha)
        except ValueError as exc:
            raise ValueError(
                f"terminal metrics are not finite for parameter draw {i} "
                f"(mu={mu_star[i]:.6g}, sigma={sigma_star[i]:.6g}); reduce the "
                "horizon or check the returns") from exc
        means[i] = metrics["mean"]
        var[i] = metrics["var"]
        for j, key in enumerate(keys):
            quants[j, i] = metrics["quantiles"][key]
    try:
        point = _terminal_metrics(s0, mu_hat, sigma_hat, horizon, alpha)
    except ValueError as exc:
        raise ValueError("terminal metrics at the point estimates are not finite") from exc

    return {
        "interval_kind": "calibration_uncertainty",
        "meaning": _CALIBRATION_MEANING,
        "level": level,
        "alpha": alpha,
        "s0": s0,
        "horizon": horizon,
        "units": _UNITS,
        "n_returns": n,
        "sampling": sampling,
        "point_estimate": {"mu": mu_hat, "sigma": sigma_hat, "mean": point["mean"],
                           "var": point["var"],
                           "quantiles": dict(point["quantiles"])},
        "parameters": {"mu": _summary(mu_star, level),
                       "sigma": _summary(sigma_star, level)},
        "metrics": {"mean": _summary(means, level), "var": _summary(var, level),
                    "quantiles": {key: _summary(quants[j], level)
                                  for j, key in enumerate(keys)}},
        "note": ("constant returns: zero sample variance, all draws identical"
                 if degenerate else None),
    }


# --------------------------------------------------------------------------
# Decomposition
# --------------------------------------------------------------------------

def uncertainty_decomposition(returns: Any, s0: float, horizon: float,
                              alpha: float = 0.95, *,
                              monte_carlo: dict[str, Any] | None = None,
                              draws: int = 2000, level: float = 0.95,
                              method: str = "parametric", seed: int = 42,
                              block_length: int | None = None,
                              replicates: int = 2000) -> dict[str, Any]:
    """Three separately labelled error sources; nothing is added together.

    * ``monte_carlo_error``: the caller's ``simulation.report.risk_intervals``
      block (must have ``interval_kind == "monte_carlo_estimator"``), or None
      with a note when not supplied.
    * ``calibration_uncertainty``: ``propagate_parameter_uncertainty`` plus the
      drift SE and the chi-square and block-bootstrap sigma intervals. The
      bootstrap interval is None with a note when n is below the block length.
    * ``model_error``: ``validation.diagnostics.gbm_diagnostics(returns)`` -
      adequacy tests of the i.i.d. normal GBM, not a price-unit error. None
      with a note when the diagnostics are undefined (n < 8, constant returns).

    The result is JSON-compatible (``json.dumps(..., allow_nan=False)``).
    """
    from validation.diagnostics import gbm_diagnostics

    if monte_carlo is not None:
        if not isinstance(monte_carlo, dict) or \
                monte_carlo.get("interval_kind") != "monte_carlo_estimator":
            raise ValueError("monte_carlo must be a risk_intervals block with "
                             "interval_kind == 'monte_carlo_estimator'")
        mc: dict[str, Any] = {"interval_kind": "monte_carlo_estimator",
                              "intervals": monte_carlo, "note": None}
    else:
        mc = {"interval_kind": "monte_carlo_estimator", "intervals": None,
              "note": "not supplied; pass simulation.report.risk_intervals output"}

    calibration = propagate_parameter_uncertainty(
        returns, s0, horizon, alpha, draws=draws, level=level, method=method,
        seed=seed, block_length=block_length)
    calibration["drift"] = drift_standard_error(returns, level=level)
    calibration["sigma_chi2"] = sigma_chi2_interval(returns, level=level)
    try:
        calibration["sigma_block_bootstrap"] = sigma_block_bootstrap_interval(
            returns, level=level, replicates=replicates,
            block_length=block_length, seed=seed)
        calibration["sigma_block_bootstrap_note"] = None
    except ValueError as exc:
        calibration["sigma_block_bootstrap"] = None
        calibration["sigma_block_bootstrap_note"] = str(exc)

    try:
        model: dict[str, Any] = {"interval_kind": "model_adequacy_diagnostics",
                                 "diagnostics": gbm_diagnostics(returns), "note": None}
    except ValueError as exc:
        model = {"interval_kind": "model_adequacy_diagnostics", "diagnostics": None,
                 "note": f"diagnostics undefined: {exc}"}
    model["meaning"] = ("Tests of the i.i.d. normal GBM assumption; they do not "
                        "quantify model error in price units.")
    return {"monte_carlo_error": mc, "calibration_uncertainty": calibration,
            "model_error": model}
