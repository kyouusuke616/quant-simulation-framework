"""JSON reports with historical snapshots for offline replay.

Schema v1 (``run_simulation`` default) is the original single-asset GBM
record. Schema v2 (``docs/report-schema-v2.json``) adds a required
``report_kind``:

* ``"simulation"``: ``run_simulation(..., schema_version=2)`` (single-asset
  GBM, physical measure) and ``run_multi_asset_simulation`` (correlated
  multi-asset GBM and a buy-and-hold portfolio, physical measure);
* ``"pricing"``: ``run_pricing`` (analytic Black-Scholes-Merton, risk-neutral
  measure; the historical drift is never used);
* ``"calibration"``: ``run_calibration`` (GBM parameters and their sampling
  uncertainty, E7.2);
* ``"diagnostics"``: ``run_diagnostics`` (GBM adequacy tests on daily log
  returns, E7.1).

This module only orchestrates, serializes and replays the reviewed library
functions; it adds no quantitative method. Every v2 builder accepts an
optional ``run_configuration`` object (provenance of the options, e.g.
CLI > file > default), stored as given and not compared on replay.
``read_report`` replays every kind offline and compares its result sections
exactly.
"""

from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from importlib.metadata import version
import json
from numbers import Integral, Real
from pathlib import Path
import platform
from statistics import NormalDist
import warnings

import numpy as np
import pandas as pd

from calibration.estimation import TRADING_DAYS, estimate_gbm_params, log_returns
from calibration.multi_asset import align_prices, estimate_multi_asset_gbm
from calibration.prices import validate_prices
from calibration.uncertainty import (
    drift_standard_error,
    sigma_block_bootstrap_interval,
    sigma_chi2_interval,
)
from pricing.black_scholes import (
    GREEK_UNITS,
    bs_greeks,
    bs_price,
    implied_volatility,
    pricing_metadata,
)
from risk.decomposition import portfolio_cvar_contributions
from simulation.gbm import simulate_gbm
from simulation.multi_asset import MultiAssetGbmSimulator, portfolio_paths
from simulation.variance_reduction import (
    QMC_RNG_CONVENTION,
    antithetic_mean,
    antithetic_terminal_vrf,
    qmc_mean,
    qmc_points_per_scramble,
    validate_qmc_scrambles,
    validate_variance_reduction,
)
from risk.intervals import cvar_interval, prob_loss_interval, var_interval
from risk.statistics import risk_summary
from validation.statistics import (
    antithetic_estimator,
    antithetic_units,
    compare_terminal,
    convergence_analysis,
    convergence_with_estimator,
    mean_estimator,
    qmc_estimator,
    qmc_units,
    terminal_theory,
)
from validation.out_of_sample import evaluate_out_of_sample
from validation.calibration_sensitivity import calibration_sensitivity
from validation.diagnostics import gbm_diagnostics


@dataclass(frozen=True)
class SimulationConfig:
    horizon: float = 1.0
    steps: int = 252
    n_sims: int = 1000
    seed: int = 42
    confidence: float = 0.95

    def __post_init__(self):
        if not np.isfinite(self.horizon) or self.horizon <= 0:
            raise ValueError("horizon must be positive and finite.")
        for name in ("steps", "n_sims", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"{name} must be an integer in its valid range.")
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must be strictly between zero and one.")


#: Schema versions ``read_report`` accepts. ``run_simulation`` writes v1 by
#: default (unchanged CLI output until E9.1); ``schema_version=2`` opts in.
SUPPORTED_SCHEMA_VERSIONS = (1, 2)
#: ``report_kind`` of a schema v2 report (required top-level field). A v1
#: report is implicitly ``"simulation"``.
REPORT_KINDS_V2 = ("simulation", "pricing", "calibration", "diagnostics")
#: Models named by schema v2 (``docs/report-schema-v2.json``). Only the pairs
#: in ``REPORT_V2_TOP_LEVEL_KEYS`` have a report builder and offline replay;
#: the other names reserve the vocabulary for epics integrated later.
REPORT_MODELS_V2 = ("single_asset_gbm", "gbm_t_shocks", "merton_jump", "kou_jump",
                    "heston", "garch_t", "multi_asset_gbm", "black_scholes_mc",
                    "black_scholes_analytic")
_COMMON_V2_KEYS = frozenset({"schema_version", "report_kind", "model", "measure",
                             "historical_data", "conventions", "environment",
                             "run_configuration"})
#: Allowed top-level keys of each replayable ``(report_kind, model)`` pair.
#: Each entry must equal the ``properties`` of the schema branch named in
#: ``REPORT_V2_SCHEMA_BRANCHES`` (``additionalProperties: false``).
REPORT_V2_TOP_LEVEL_KEYS: dict[tuple[str, str], frozenset[str]] = {
    ("simulation", "single_asset_gbm"): _COMMON_V2_KEYS | {
        "last_price", "parameters", "model_parameters", "simulation", "sampling",
        "results", "convergence", "convergence_estimator", "out_of_sample",
        "calibration_sensitivity", "company_analysis"},
    ("simulation", "multi_asset_gbm"): _COMMON_V2_KEYS | {
        "model_parameters", "simulation", "sampling", "portfolio", "results",
        "limitations"},
    ("pricing", "black_scholes_analytic"): _COMMON_V2_KEYS | {
        "inputs", "pricing_metadata", "results", "warnings"},
    ("calibration", "single_asset_gbm"): _COMMON_V2_KEYS | {
        "last_price", "parameters", "configuration", "results", "warnings", "notes"},
    ("diagnostics", "single_asset_gbm"): _COMMON_V2_KEYS | {
        "configuration", "results", "warnings"},
}
#: ``$defs`` name of the schema branch (one ``anyOf`` entry) of each pair.
REPORT_V2_SCHEMA_BRANCHES = {
    ("simulation", "single_asset_gbm"): "report_simulation_single_asset_gbm",
    ("simulation", "multi_asset_gbm"): "report_simulation_multi_asset_gbm",
    ("pricing", "black_scholes_analytic"): "report_pricing_black_scholes_analytic",
    ("calibration", "single_asset_gbm"): "report_calibration_single_asset_gbm",
    ("diagnostics", "single_asset_gbm"): "report_diagnostics_single_asset_gbm",
}
REPLAYABLE_MODELS_V2 = tuple(dict.fromkeys(model for _, model in REPORT_V2_TOP_LEVEL_KEYS))
_PLAIN_RNG = "NumPy default_rng/PCG64"
_PARAMETER_SCOPE = "fixed_calibrated_gbm_parameters"
_PRICE_UNIT = "asset_price_currency"


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling of the schema-v2 GBM run (E2 techniques, already reviewed).

    ``variance_reduction`` is a *sampling* mode of ``GbmSimulator``:
    ``"none"`` (i.i.d., identical draws to schema v1), ``"antithetic"``
    (even ``n_sims``) or ``"qmc"`` (``n_sims = qmc_scrambles * 2**k``). The
    control variate is an estimator, not a sampling mode, and has no
    single-asset terminal-mean use (its control would be the target itself),
    so it is not offered here. ``qmc_scrambles`` only matters for ``"qmc"``.
    """

    variance_reduction: str = "none"
    qmc_scrambles: int = 16

    def __post_init__(self):
        validate_variance_reduction(self.variance_reduction)
        if type(self.qmc_scrambles) is not int:
            raise ValueError("qmc_scrambles must be an integer.")
        validate_qmc_scrambles(self.qmc_scrambles)


def _digest(observations):
    return sha256(json.dumps(observations, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def historical_snapshot(prices, *, ticker, period, retrieved_at, source="yfinance"):
    """Record the exact adjusted closes, observation dates and retrieval time."""
    prices = validate_prices(prices, min_observations=3, require_dates=True)
    timestamp = pd.Timestamp(retrieved_at)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("retrieved_at must include a timezone.")
    observations = [{"date": date.isoformat(), "close": float(price)}
                    for date, price in prices.items()]
    return {"ticker": ticker, "requested_period": period, "source": source,
            "price_field": "adjusted_close", "interval": "1d",
            "retrieved_at": timestamp.isoformat(),
            "first_date": observations[0]["date"],
            "last_date": observations[-1]["date"], "count": len(prices),
            "sha256": _digest(observations), "observations": observations}


def prices_from_snapshot(snapshot):
    observations = snapshot["observations"]
    if _digest(observations) != snapshot["sha256"]:
        raise ValueError("Historical snapshot checksum mismatch.")
    prices = pd.Series([row["close"] for row in observations],
                       index=pd.DatetimeIndex([row["date"] for row in observations]))
    rebuilt = historical_snapshot(prices, ticker=snapshot["ticker"],
                                  period=snapshot["requested_period"],
                                  retrieved_at=snapshot["retrieved_at"],
                                  source=snapshot["source"])
    if rebuilt != snapshot:
        raise ValueError("Historical snapshot metadata mismatch.")
    return prices


def terminal_mean_confidence_interval(terminal, *, level=0.95):
    """Approximate normal CI for the iid GBM terminal-price sample mean.

    Conditional on fixed GBM parameters. The standard error is estimated from
    the simulated sample; the CLT approximation is undefined for a single path.
    """
    sample = np.asarray(terminal, dtype=float)
    if (sample.ndim != 1 or sample.size == 0 or not np.isfinite(sample).all()
            or np.any(sample <= 0) or not 0 < level < 1):
        raise ValueError("Require finite positive terminal prices and 0 < level < 1.")
    result = {"level": level, "unit": "asset_price_currency",
              "method": "normal_clt_sample_standard_error",
              "parameter_scope": "fixed_calibrated_gbm_parameters",
              "lower": None, "upper": None}
    if sample.size == 1:
        return result
    # Scale before squaring deviations: both tiny and huge finite prices can
    # have a representable standard error despite an unscaled variance that
    # underflows or overflows float64.
    scale = float(np.max(sample))
    normalized = sample / scale
    estimate = float(np.mean(normalized) * scale)
    standard_error = float((np.std(normalized, ddof=1)
                            / np.sqrt(sample.size)) * scale)
    half_width = NormalDist().inv_cdf((1 + level) / 2) * standard_error
    lower, upper = estimate - half_width, estimate + half_width
    if not np.isfinite([estimate, standard_error, lower, upper]).all():
        raise ValueError("Terminal mean confidence interval exceeds finite precision.")
    result.update({"lower": float(lower), "upper": float(upper)})
    return result


def risk_intervals(terminal, s0, confidence, *, level=0.95):
    """Monte Carlo estimator intervals for the risk metrics (E1.4).

    These quantify only Monte Carlo error of the point estimates with mu and
    sigma held fixed; they are not price percentiles and do not include
    calibration uncertainty (see ``calibration_sensitivity``). The samples
    are assumed i.i.d. (plain Monte Carlo). The CVaR uses the asymptotic
    interval: it is O(N), deterministic and needs no extra RNG stream.
    """
    return {
        "interval_kind": "monte_carlo_estimator",
        "level": level,
        "prob_loss": prob_loss_interval(terminal, s0, level=level, method="wilson"),
        "var": var_interval(terminal, s0, confidence=confidence, level=level),
        "cvar": cvar_interval(terminal, s0, confidence=confidence, level=level,
                              method="asymptotic"),
    }


def json_safe_ratio(value):
    """Return ``(value, note)`` with a non-finite diagnostic ratio as ``None``.

    Schema v2 never stores ``inf``/``nan`` (``allow_nan=False``). An infinite
    variance-reduction factor, e.g. ``antithetic_terminal_vrf`` at
    ``sigma*sqrt(T) == 0`` where both estimators have zero variance, becomes
    ``null`` with an explanatory note; finite values pass unchanged.
    """
    value = float(value)
    if np.isfinite(value):
        return value, None
    if value == np.inf:
        return None, ("ratio is +inf (both estimators have zero variance, e.g. "
                      "sigma*sqrt(T) = 0); stored as null")
    raise ValueError("diagnostic ratio is nan.")


def risk_intervals_v2(terminal, s0, confidence, *, level=0.95):
    """``risk_intervals`` with explicit units and parameter scope (schema v2).

    Same intervals as the v1 block (i.i.d. samples only), plus ``units`` and
    ``parameter_scope`` so the JSON states that VaR/CVaR are in asset price
    units and that only Monte Carlo error with fixed mu/sigma is covered.
    """
    block = risk_intervals(terminal, s0, confidence, level=level)
    block["units"] = {"prob_loss": "probability", "var": _PRICE_UNIT, "cvar": _PRICE_UNIT}
    block["parameter_scope"] = _PARAMETER_SCOPE
    return block


def _terminal_mean_estimator(terminal, sampling, sigma, horizon):
    """Estimate of E[S_T] and its SE for the chosen sampling mode."""
    mode = sampling.variance_reduction
    common = {"estimand": "E[S_T]", "unit": _PRICE_UNIT,
              "parameter_scope": _PARAMETER_SCOPE, "variance_reduction": mode}
    if mode == "none":
        return {**common, **mean_estimator(terminal),
                "method": "iid_sample_mean", "n_sims": int(terminal.size)}
    if mode == "antithetic":
        vrf, note = json_safe_ratio(antithetic_terminal_vrf(sigma, horizon))
        return {**common, **antithetic_mean(terminal), "method": "antithetic_pair_mean",
                "theoretical_vrf": vrf, "theoretical_vrf_note": note,
                "n_sims": int(terminal.size)}
    return {**common, **qmc_mean(terminal, sampling.qmc_scrambles),
            "method": "randomized_qmc_scramble_mean", "n_sims": int(terminal.size)}


def _convergence_estimator(terminal, sampling, theoretical):
    """Nested-prefix convergence with the estimator matching the sampling."""
    mode = sampling.variance_reduction
    if mode == "none":
        units, estimator, kwargs = terminal, mean_estimator, {}
        name = "mean_estimator"
    elif mode == "antithetic":
        units, estimator = antithetic_units(terminal), antithetic_estimator
        kwargs, name = {"evaluations_per_unit": 2}, "antithetic_estimator"
    else:
        units, estimator = qmc_units(terminal, sampling.qmc_scrambles), qmc_estimator
        kwargs = {"evaluations_per_unit": sampling.qmc_scrambles, "schedule": "power2"}
        name = "qmc_estimator"
    return {"variance_reduction": mode, "estimator": name, "estimand": "E[S_T]",
            "unit": _PRICE_UNIT, "theoretical": theoretical,
            "prefixes": "nested prefixes of one run (correlated, not replications)",
            "checkpoints": convergence_with_estimator(units, estimator,
                                                      theoretical=theoretical, **kwargs)}


def _sampling_block(sampling, n_sims):
    mode = sampling.variance_reduction
    qmc = mode == "qmc"
    return {"variance_reduction": mode,
            "rng": QMC_RNG_CONVENTION if qmc else _PLAIN_RNG,
            "qmc_scrambles": sampling.qmc_scrambles if qmc else None,
            "qmc_points_per_scramble": (qmc_points_per_scramble(n_sims, sampling.qmc_scrambles)
                                        if qmc else None),
            "antithetic_layout": ("[originals..., mirrors...]; column i pairs with i + n_sims/2"
                                  if mode == "antithetic" else None),
            "iid": mode == "none",
            "discretization": "exact_lognormal_increments",
            "exact_on_grid": True}


def _diagnostics(report, prices, snapshot, s0, mu, sigma, config,
                 out_of_sample_config, sensitivity_config):
    if out_of_sample_config is not None:
        if not isinstance(out_of_sample_config, dict):
            raise ValueError("out_of_sample_config must be a mapping")
        diagnostic = evaluate_out_of_sample(prices, **out_of_sample_config)
        diagnostic["historical_snapshot"] = {
            key: snapshot[key] for key in
            ("source", "price_field", "retrieved_at", "first_date", "last_date", "sha256")
        }
        report["out_of_sample"] = diagnostic
    if sensitivity_config is not None:
        if not isinstance(sensitivity_config, dict):
            raise ValueError("sensitivity_config must be a mapping")
        report["calibration_sensitivity"] = calibration_sensitivity(
            s0, mu, sigma, config.horizon, alpha=config.confidence,
            **sensitivity_config)


def _environment():
    return {"python": platform.python_version(),
            **{name: version(name) for name in
               ("numpy", "pandas", "scipy", "matplotlib", "yfinance")}}


def _run_configuration(run_configuration):
    """JSON-safe copy of the optional ``run_configuration`` object (or None).

    Only the type is validated (a JSON object). It records the provenance of
    the run options, typically ``{"config_file": str|None, "config_sha256":
    str|None, "sources": {option: "cli"|"file"|"default"|"overridden_by_cli"}}``; it is preserved
    on replay but never compared.
    """
    if run_configuration is None:
        return None
    if not isinstance(run_configuration, dict):
        raise ValueError("run_configuration must be a JSON object (dict) or None.")
    try:
        return json.loads(json.dumps(run_configuration, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"run_configuration is not JSON-safe: {exc}") from exc


def _finish_v2(report, run_configuration):
    """Attach environment/run_configuration and enforce ``allow_nan=False``."""
    report["environment"] = _environment()
    copy = _run_configuration(run_configuration)
    if copy is not None:
        report["run_configuration"] = copy
    json.dumps(report, allow_nan=False)
    return report


def _run_simulation_v2(snapshot, config, out_of_sample_config, sensitivity_config, sampling,
                       run_configuration=None):
    """Schema v2 single-asset GBM report (physical measure P)."""
    if sampling is None:
        sampling = SamplingConfig()
    if not isinstance(sampling, SamplingConfig):
        raise ValueError("sampling must be a SamplingConfig.")
    prices = prices_from_snapshot(snapshot)
    mu, sigma = estimate_gbm_params(prices)
    s0 = float(prices.iloc[-1])
    theory = terminal_theory(s0, mu, sigma, config.horizon)
    mode = sampling.variance_reduction
    paths = simulate_gbm(s0, mu, sigma, config.horizon, config.steps, config.n_sims,
                         config.seed, variance_reduction=mode,
                         qmc_scrambles=sampling.qmc_scrambles)
    terminal = paths[-1]
    results = {"terminal": compare_terminal(terminal, theory),
               "terminal_mean_estimator": _terminal_mean_estimator(
                   terminal, sampling, sigma, config.horizon),
               "risk": risk_summary(paths, config.confidence)}
    if mode == "none":
        results["terminal_mean_confidence_interval"] = terminal_mean_confidence_interval(terminal)
        results["risk_intervals"] = risk_intervals_v2(terminal, s0, config.confidence)
    else:
        results["risk_intervals_omitted"] = (
            "risk.intervals (Wilson, order-statistic VaR, asymptotic CVaR) assume i.i.d. "
            f"draws and do not hold for variance_reduction={mode!r}")
    parameters = {"mu": mu, "sigma": sigma, "trading_days_per_year": TRADING_DAYS,
                  "log_return_std_ddof": 1}
    report = {
        "schema_version": 2, "report_kind": "simulation", "model": "single_asset_gbm",
        "measure": "physical",
        "historical_data": snapshot, "last_price": s0,
        "parameters": parameters,
        "model_parameters": {"single_asset_gbm": {
            "s0": s0, "mu": mu, "sigma": sigma,
            "units": {"s0": _PRICE_UNIT, "mu": "year^-1", "sigma": "year^-1/2"},
            "source": "historical_calibration",
            "mu_definition": "price drift, E[S_T] = s0*exp(mu*T); historical, not risk-neutral",
            "trading_days_per_year": TRADING_DAYS, "log_return_std_ddof": 1}},
        "simulation": asdict(config),
        "sampling": _sampling_block(sampling, config.n_sims),
        "conventions": {"horizon_unit": "years", "terminal_variance_ddof": 1,
                        "quantile_method": "linear",
                        "convergence": "nested prefixes of the same terminal sample",
                        "undefined_values": (
                            "null: undefined or not estimable (N=1 variance, one pair or "
                            "one scramble SE, zero-reference relative error) or an "
                            "infinite diagnostic ratio (e.g. antithetic VRF at "
                            "sigma*sqrt(T)=0), always with a note where applicable")},
        "results": results,
        "convergence_estimator": _convergence_estimator(terminal, sampling, theory["mean"]),
    }
    if mode == "none":
        # Same i.i.d. prefix analysis as v1; its reference SE assumes i.i.d. draws.
        report["convergence"] = convergence_analysis(terminal, theory)
    _diagnostics(report, prices, snapshot, s0, mu, sigma, config,
                 out_of_sample_config, sensitivity_config)
    return _finish_v2(report, run_configuration), paths


def run_simulation(snapshot, config, out_of_sample_config=None, sensitivity_config=None,
                   *, schema_version=1, sampling=None, run_configuration=None):
    """Return a deterministic, JSON-safe report and its simulated paths.

    ``schema_version=1`` (default) keeps the published v1 report unchanged.
    ``schema_version=2`` writes ``report_kind: "simulation"`` and adds
    ``measure``, ``model_parameters``, ``sampling`` (with
    ``sampling=SamplingConfig(...)``), estimator-specific terminal-mean
    results and convergence; see ``docs/report-schema-v2.json``.
    ``run_configuration`` (a JSON object, v2 only) is stored as given.
    """
    if schema_version == 2:
        return _run_simulation_v2(snapshot, config, out_of_sample_config,
                                  sensitivity_config, sampling, run_configuration)
    if schema_version != 1:
        raise ValueError(f"schema_version must be one of {SUPPORTED_SCHEMA_VERSIONS}.")
    if sampling is not None:
        raise ValueError("sampling requires schema_version=2.")
    if run_configuration is not None:
        raise ValueError("run_configuration requires schema_version=2.")
    prices = prices_from_snapshot(snapshot)
    mu, sigma = estimate_gbm_params(prices)
    s0 = float(prices.iloc[-1])
    theory = terminal_theory(s0, mu, sigma, config.horizon)
    paths = simulate_gbm(s0, mu, sigma, config.horizon, config.steps,
                         config.n_sims, config.seed)
    comparison = compare_terminal(paths[-1], theory)
    report = {
        "schema_version": 1, "model": "single_asset_gbm",
        "historical_data": snapshot, "last_price": s0,
        "parameters": {"mu": mu, "sigma": sigma,
                       "trading_days_per_year": TRADING_DAYS,
                       "log_return_std_ddof": 1},
        "simulation": asdict(config),
        "conventions": {"horizon_unit": "years", "terminal_variance_ddof": 1,
                        "quantile_method": "linear", "rng": "NumPy default_rng/PCG64",
                        "convergence": "nested prefixes of the same terminal sample",
                        "undefined_values": "null (N=1 variance or zero-reference relative error)"},
        "results": {"terminal": comparison,
                    "terminal_mean_confidence_interval":
                        terminal_mean_confidence_interval(paths[-1]),
                    "risk": risk_summary(paths, config.confidence),
                    "risk_intervals": risk_intervals(paths[-1], s0, config.confidence)},
        "convergence": convergence_analysis(paths[-1], theory),
        "environment": {"python": platform.python_version(),
                        **{name: version(name) for name in
                           ("numpy", "pandas", "scipy", "matplotlib", "yfinance")}},
    }
    if out_of_sample_config is not None:
        if not isinstance(out_of_sample_config, dict):
            raise ValueError("out_of_sample_config must be a mapping")
        diagnostic = evaluate_out_of_sample(prices, **out_of_sample_config)
        diagnostic["historical_snapshot"] = {
            key: snapshot[key] for key in
            ("source", "price_field", "retrieved_at", "first_date", "last_date", "sha256")
        }
        report["out_of_sample"] = diagnostic
    if sensitivity_config is not None:
        if not isinstance(sensitivity_config, dict):
            raise ValueError("sensitivity_config must be a mapping")
        report["calibration_sensitivity"] = calibration_sensitivity(
            s0, mu, sigma, config.horizon, alpha=config.confidence,
            **sensitivity_config)
    # Fail on nonfinite computations instead of writing nonstandard JSON.
    json.dumps(report, allow_nan=False)
    return report, paths


# ---------------------------------------------------------------------------
# Schema v2 builders of the other report kinds (E9.1). Orchestration only.

_GBM_UNITS = {"mu": "year^-1", "sigma": "year^-1/2"}
_MU_DEFINITION = "price drift, E[S_T] = s0*exp(mu*T); historical, not risk-neutral"
_PORTFOLIO_UNIT = "portfolio_currency"
_UNDEFINED_VALUES = "null: undefined or not estimable (e.g. N=1 standard error), with a note where applicable"
_EQUAL_WEIGHTS = "default_equal_weight"


def _gbm_parameters_block(prices):
    """Single-asset GBM calibration of ``estimate_gbm_params`` with its units."""
    mu, sigma = estimate_gbm_params(prices)
    return {"mu": mu, "sigma": sigma, "units": dict(_GBM_UNITS),
            "source": "historical_calibration", "mu_definition": _MU_DEFINITION,
            "trading_days_per_year": TRADING_DAYS, "log_return_std_ddof": 1,
            "n_returns": int(len(prices) - 1)}


def _daily_log_returns(prices):
    return np.asarray(log_returns(prices), dtype=np.float64)


def _snapshot_conventions():
    return {"returns": "daily log returns ln(S_t/S_{t-1}) of the snapshot's adjusted closes",
            "trading_days_per_year": TRADING_DAYS, "undefined_values": _UNDEFINED_VALUES}


def _initial_weights(weights, n_assets):
    """Validated initial weights (list of floats) and their source."""
    if weights is None:
        return [1.0 / n_assets] * n_assets, _EQUAL_WEIGHTS
    if isinstance(weights, (str, bytes, dict)):
        raise ValueError("weights must be a sequence of real numbers.")
    try:
        values = list(weights)
    except TypeError as exc:
        raise ValueError("weights must be a sequence of real numbers.") from exc
    if len(values) != n_assets:
        raise ValueError(f"weights has {len(values)} entries; expected {n_assets} (one per ticker).")
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) \
                or not np.isfinite(value):
            raise ValueError("weights must be finite real numbers (bool rejected).")
    return [float(value) for value in values], "user_supplied"


def run_multi_asset_simulation(multi_snapshot, config, *, weights=None, run_configuration=None):
    """Schema v2 correlated multi-asset GBM report (E6, physical measure P).

    ``multi_snapshot`` comes from ``calibration.data.multi_asset_snapshot``.
    Prices are aligned by inner join on common dates (no forward-fill; the
    dropped observations per ticker are recorded) and calibrated by
    ``estimate_multi_asset_gbm`` (sample correlation, no shrinkage). ``s0``
    is the close of each asset on the last common date. Paths come from
    ``MultiAssetGbmSimulator`` (exact lognormal increments, one PCG64 stream
    seeded with ``config.seed``; it checks its memory budget before
    allocating ``8 (steps + 1) n_sims n_assets`` bytes). The portfolio is
    buy-and-hold with ``kind="initial_weights"`` and ``initial_value=1.0``
    (``weights`` are fractions of the initial value summing to 1; default
    equal weights). Results: ``risk_summary`` of the portfolio values, i.i.d.
    Monte Carlo ``risk_intervals`` of the portfolio, per-asset CVaR
    contributions (``portfolio_cvar_contributions``) and the per-asset
    terminal mean against ``s0*exp(mu*T)``. All assets are treated as being
    in the same currency (no FX conversion).

    Returns ``(report, asset_paths, portfolio_values)`` with shapes
    ``(steps + 1, n_sims, n_assets)`` and ``(steps + 1, n_sims)``.
    """
    from calibration.data import prices_from_multi_asset_snapshot

    if not isinstance(config, SimulationConfig):
        raise ValueError("config must be a SimulationConfig.")
    prices = prices_from_multi_asset_snapshot(multi_snapshot)
    frame, alignment = align_prices(prices)
    estimate = estimate_multi_asset_gbm(prices)
    tickers = list(estimate["tickers"])
    if tickers != [str(column) for column in frame.columns]:  # pragma: no cover - same order
        raise ValueError("ticker order of the alignment and the calibration differ.")
    s0 = frame.iloc[-1].to_numpy(dtype=np.float64)
    mu, sigma = estimate["mu"], estimate["sigma"]
    weight_list, weights_source = _initial_weights(weights, len(tickers))
    simulator = MultiAssetGbmSimulator(s0, config.horizon, config.steps, config.n_sims,
                                       config.seed, mu=mu, sigma=sigma,
                                       correlation=estimate["correlation"])
    asset_paths = simulator.generate_paths()
    values = portfolio_paths(asset_paths, weight_list, "initial_weights", initial_value=1.0)
    v0 = float(values[0, 0])
    contributions = portfolio_cvar_contributions(asset_paths, weight_list, "initial_weights",
                                                 config.confidence, initial_value=1.0)
    intervals = risk_intervals(values[-1], v0, config.confidence)
    intervals["units"] = {"prob_loss": "probability", "var": _PORTFOLIO_UNIT,
                          "cvar": _PORTFOLIO_UNIT}
    intervals["parameter_scope"] = "fixed_calibrated_multi_asset_gbm_parameters"
    by_asset = []
    for index, ticker in enumerate(tickers):
        terminal = asset_paths[-1, :, index]
        theory = terminal_theory(float(s0[index]), float(mu[index]), float(sigma[index]),
                                 config.horizon)
        comparison = compare_terminal(terminal, theory)["mean"]
        by_asset.append({"ticker": ticker, "unit": _PRICE_UNIT, "n_sims": int(terminal.size),
                         "estimand": "E[S_T] = s0*exp(mu*T)",
                         **comparison,
                         "standard_error": mean_estimator(terminal)["standard_error"]})
    cvar = contributions["cvar"]
    results = {
        "risk": risk_summary(values, config.confidence),
        "risk_units": {"expected_price": _PORTFOLIO_UNIT, "prob_loss": "probability",
                       "var": _PORTFOLIO_UNIT, "cvar": _PORTFOLIO_UNIT},
        "risk_intervals": intervals,
        "cvar_contributions": {
            "tickers": tickers,
            "contributions": contributions["contributions"],
            "unit": _PORTFOLIO_UNIT,
            "definition": "C_i = mean(L_i | L >= VaR), L_i = q_i (S_i0 - S_iT), L = V0 - V_T (ties included)",
            "var": contributions["var"], "cvar": cvar,
            "confidence": contributions["confidence"],
            "n_tail": contributions["n_tail"], "n": contributions["n"],
            "sum_identity": "sum_i C_i = CVaR (algebraic; equal up to floating-point rounding)",
            "sum_of_contributions": float(np.sum(contributions["contributions"])),
            "sum_identity_error": contributions["sum_identity_error"],
            "sum_identity_scale": contributions["sum_identity_scale"],
        },
        "terminal_mean_by_asset": by_asset,
    }
    report = {
        "schema_version": 2, "report_kind": "simulation", "model": "multi_asset_gbm",
        "measure": "physical",
        "historical_data": multi_snapshot,
        "model_parameters": {"multi_asset_gbm": {
            "tickers": tickers,
            "s0": [float(x) for x in s0],
            "s0_date": alignment["last_date"],
            "mu": [float(x) for x in mu],
            "sigma": [float(x) for x in sigma],
            "correlation": [[float(x) for x in row] for row in estimate["correlation"]],
            "factorization": simulator.factorization,
            "units": {"s0": _PRICE_UNIT, "mu": "year^-1", "sigma": "year^-1/2",
                      "correlation": "dimensionless"},
            "source": "historical_calibration",
            "correlation_source": "historical_sample",
            "correlation_shrinkage": None,
            "mu_definition": _MU_DEFINITION,
            "trading_days_per_year": TRADING_DAYS, "log_return_std_ddof": 1,
            "n_returns": estimate["n_returns"],
            "alignment": {**alignment, "method": "inner_join_common_dates"}}},
        "simulation": asdict(config),
        "sampling": _sampling_block(SamplingConfig(), config.n_sims),
        "portfolio": {
            "kind": "initial_weights", "weights": weight_list,
            "weights_source": weights_source,
            "weights_unit": "fraction of the initial portfolio value",
            "weights_sum": float(sum(weight_list)),
            "initial_value": v0, "initial_value_unit": _PORTFOLIO_UNIT,
            "quantities": contributions["quantities"],
            "quantities_unit": "units of each asset per portfolio",
            "rebalancing": "none (buy-and-hold)"},
        "conventions": {"horizon_unit": "years", "quantile_method": "linear",
                        "loss": "V0 - V_T in portfolio currency (negative = gain)",
                        "path_shape": "(steps + 1, n_sims, n_assets); portfolio (steps + 1, n_sims)",
                        "undefined_values": _UNDEFINED_VALUES},
        "results": results,
        "limitations": [
            "All assets are treated as being in the same currency; no FX conversion is applied.",
            "Sample correlation of daily log returns on common dates, without shrinkage.",
            "Historical drift (physical measure P), not a risk-neutral drift; scenarios are not forecasts.",
            "Risk intervals cover only Monte Carlo error with fixed calibrated parameters, not calibration uncertainty.",
            "CVaR contributions are tail conditional expectations with ties included; with atoms at the VaR they are not necessarily Euler derivatives.",
        ],
    }
    return _finish_v2(report, run_configuration), asset_paths, values


_PRICING_INPUT_KEYS = ("option_kind", "spot", "strike", "maturity", "rate", "dividend_yield",
                       "sigma", "market_price")


def run_pricing(*, kind, strike, maturity, rate, dividend_yield, spot=None, sigma=None,
                snapshot=None, market_price=None, run_configuration=None):
    """Schema v2 analytic Black-Scholes-Merton report (E3.1/E3.2, measure Q).

    ``sigma`` (year^-1/2) is either supplied (``sigma_source:
    "user_supplied"``) or, when ``sigma is None``, the historical volatility
    ``estimate_gbm_params(prices)[1]`` of ``snapshot`` (``"historical_proxy"``,
    with an explicit warning: historical volatility under P is not implied
    volatility under Q). Without both, ``ValueError``. The historical drift
    ``mu`` is never used: the drift is ``rate - dividend_yield``. ``spot``
    defaults to the snapshot's last close and is required without a
    snapshot. ``maturity`` in years, ``rate`` and ``dividend_yield``
    continuous in year^-1. With ``market_price`` the implied volatility is
    added (prices outside the strict no-arbitrage bounds raise
    ``ValueError``). Replay recomputes everything deterministically.
    """
    scalars = {"strike": strike, "maturity": maturity, "rate": rate,
               "dividend_yield": dividend_yield, "spot": spot, "sigma": sigma,
               "market_price": market_price}
    for name, value in scalars.items():
        if value is not None and (isinstance(value, (bool, np.bool_))
                                  or not isinstance(value, Real)):
            raise ValueError(f"{name} must be a real scalar (bool rejected).")
    prices = None
    if snapshot is not None:
        prices = prices_from_snapshot(snapshot)
    if sigma is None and prices is None:
        raise ValueError("sigma is required unless a snapshot provides a historical proxy.")
    if spot is None and prices is None:
        raise ValueError("spot is required without a snapshot.")
    warnings_list = []
    sigma_estimation = None
    if sigma is None:
        block = _gbm_parameters_block(prices)
        sigma, sigma_source = block["sigma"], "historical_proxy"
        sigma_estimation = {key: block[key] for key in
                            ("trading_days_per_year", "log_return_std_ddof", "n_returns")}
        sigma_estimation["method"] = "sqrt(252) * std(daily log returns, ddof=1) of the snapshot"
        warnings_list.append(
            "sigma is the historical volatility of the snapshot (physical measure P) used as a "
            "proxy for the implied volatility under the risk-neutral measure Q; historical "
            "volatility is not implied volatility, so the price is not a market-consistent value.")
    else:
        sigma_source = "user_supplied"
    if spot is None:
        spot, spot_source = float(prices.iloc[-1]), "snapshot_last_close"
    else:
        spot_source = "user_supplied"
    price = bs_price(spot, strike, maturity, rate, dividend_yield, sigma, kind)
    greeks = bs_greeks(spot, strike, maturity, rate, dividend_yield, sigma, kind)
    metadata = pricing_metadata(rate, dividend_yield, sigma, sigma_source)
    results = {"price": price, "price_unit": _PRICE_UNIT,
               "greeks": {name: greeks[name] for name in GREEK_UNITS},
               "greek_units": dict(GREEK_UNITS)}
    if market_price is not None:
        implied = implied_volatility(market_price, spot, strike, maturity, rate,
                                     dividend_yield, kind)
        results["implied_volatility"] = {
            "market_price": float(market_price), "market_price_unit": _PRICE_UNIT,
            "implied_volatility": implied, "unit": "year^-1/2",
            "method": "Brent root of bs_price(sigma) = market_price, bracket [1e-6, 5.0]",
            "note": "implied volatility under Q from one quoted price; not comparable to the historical sigma under P"}
    report = {
        "schema_version": 2, "report_kind": "pricing", "model": "black_scholes_analytic",
        "measure": "risk_neutral",
        "inputs": {"option_kind": kind, "exercise": "european",
                   "spot": float(spot), "spot_source": spot_source,
                   "strike": float(strike), "maturity": float(maturity),
                   "rate": float(rate), "dividend_yield": float(dividend_yield),
                   "sigma": float(sigma), "sigma_source": sigma_source,
                   "sigma_estimation": sigma_estimation,
                   "market_price": None if market_price is None else float(market_price),
                   "units": {"spot": _PRICE_UNIT, "strike": _PRICE_UNIT, "maturity": "years",
                             "rate": "year^-1 (continuous)",
                             "dividend_yield": "year^-1 (continuous)",
                             "sigma": "year^-1/2", "market_price": _PRICE_UNIT}},
        "pricing_metadata": metadata,
        "conventions": {"measure": "risk_neutral, drift = rate - dividend_yield",
                        "historical_drift": "never used for pricing",
                        "dividends": "continuous_yield",
                        "undefined_values": _UNDEFINED_VALUES},
        "results": results,
        "warnings": warnings_list,
    }
    if snapshot is not None:
        report["historical_data"] = snapshot
    return _finish_v2(report, run_configuration)


def run_calibration(snapshot, *, level=0.95, seed=42, run_configuration=None):
    """Schema v2 GBM calibration report with parameter uncertainty (E7.2).

    GBM ``mu`` (year^-1, price drift) and ``sigma`` (year^-1/2) from
    ``estimate_gbm_params``; on the daily log returns, at ``level``:
    ``drift_standard_error``, ``sigma_chi2_interval`` and
    ``sigma_block_bootstrap_interval`` (seed ``seed``, default replicates
    and block length of that function; requires at least 10 returns). The
    functions' warnings (drift SE, validity, RuntimeWarnings) are recorded.
    These intervals quantify calibration uncertainty only, not Monte Carlo
    or model error. Replay is deterministic.
    """
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    prices = prices_from_snapshot(snapshot)
    returns = _daily_log_returns(prices)
    parameters = _gbm_parameters_block(prices)
    drift = drift_standard_error(returns, level=level)
    chi2 = sigma_chi2_interval(returns, level=level)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bootstrap = sigma_block_bootstrap_interval(returns, level=level, seed=int(seed))
    warning_list = [drift["warning"]]
    warning_list += [f"{w.category.__name__}: {w.message}" for w in caught]
    notes = [
        "Under volatility clustering (e.g. GARCH) the moving-block bootstrap coverage is not "
        "nominal (measured 0.59-0.79 at nominal 0.95 under GARCH(1,1) alpha=0.10 beta=0.85, "
        "n=750, depending on the block length and seed); the chi-square interval is valid only "
        "for i.i.d. normal returns and covers far less under GARCH.",
        "These intervals quantify calibration (sampling) uncertainty of mu and sigma under the "
        "assumed model; they exclude Monte Carlo error (simulation reports) and model error "
        "(diagnostics reports) and are not price forecasts.",
    ]
    notes += [entry["note"] for entry in (drift, chi2, bootstrap) if entry.get("note")]
    report = {
        "schema_version": 2, "report_kind": "calibration", "model": "single_asset_gbm",
        "measure": "physical",
        "historical_data": snapshot, "last_price": float(prices.iloc[-1]),
        "parameters": parameters,
        "configuration": {"level": float(level), "seed": int(seed)},
        "conventions": _snapshot_conventions(),
        "results": {"drift_standard_error": drift, "sigma_chi2_interval": chi2,
                    "sigma_block_bootstrap_interval": bootstrap},
        "warnings": warning_list,
        "notes": notes,
    }
    return _finish_v2(report, run_configuration)


def run_diagnostics(snapshot, *, alpha=0.05, holm=False, run_configuration=None):
    """Schema v2 GBM adequacy diagnostics report (E7.1, model error).

    ``gbm_diagnostics`` (default lags 5/10/20, ARCH lags 5) on the daily log
    returns of ``snapshot``; requires more than 20 returns for the default
    lags. p-values are uncorrected unless ``holm=True``; that warning is
    copied to ``warnings``. Replay is deterministic.
    """
    prices = prices_from_snapshot(snapshot)
    diagnostics = gbm_diagnostics(_daily_log_returns(prices), alpha=alpha, holm=holm)
    report = {
        "schema_version": 2, "report_kind": "diagnostics", "model": "single_asset_gbm",
        "measure": "physical",
        "historical_data": snapshot,
        "configuration": {"alpha": diagnostics["alpha"], "holm": bool(holm),
                          "lags": diagnostics["configuration"]["lags"],
                          "arch_lags": diagnostics["configuration"]["arch_lags"]},
        "conventions": _snapshot_conventions(),
        "results": {"gbm_diagnostics": diagnostics},
        "warnings": [diagnostics["multiple_testing"]["warning"],
                     "Diagnostics assess model error of the i.i.d. normal GBM law; non-rejection "
                     "does not prove adequacy."],
    }
    return _finish_v2(report, run_configuration)


def write_report(report, path):
    path = Path(path)
    content = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def read_report(path):
    """Read and replay-validate a v1 or v2 report (offline).

    v1 follows the original replay rules unchanged (implicitly
    ``report_kind: "simulation"``). v2 is dispatched on ``(report_kind,
    model)`` (see ``REPORT_V2_TOP_LEVEL_KEYS``), re-run offline from its saved
    inputs (``read_replay_settings`` documents them) and every result
    section of ``_V2_COMPARED`` must match exactly; ``environment``,
    ``historical_data`` (checksum-verified input) and ``run_configuration``
    (provenance, must be an object) are not compared.
    """
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(report, dict) or "schema_version" not in report:
        raise ValueError("Malformed report: missing top-level schema_version.")
    schema_version = report["schema_version"]
    if type(schema_version) is not int or schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"Unsupported schema_version {schema_version!r}: expected an integer "
                         f"in {SUPPORTED_SCHEMA_VERSIONS}.")
    if schema_version == 2:
        return _read_report_v2(report)
    if report["schema_version"] != 1 or report.get("model") != "single_asset_gbm":
        raise ValueError("Unsupported report schema/model.")
    snapshot = _section(report, "historical_data")
    prices_from_snapshot(snapshot)  # Validates the saved snapshot; value unused.
    config = _saved_simulation_config(report)
    historical_config, sensitivity_config = _saved_diagnostic_configs(report)
    expected, _ = run_simulation(snapshot, config, historical_config,
                                 sensitivity_config)
    # Risk intervals were added after schema v1 was published; older v1
    # reports without them still replay against the remaining results.
    if isinstance(report.get("results"), dict) and "risk_intervals" not in report["results"]:
        expected["results"].pop("risk_intervals", None)
    for key in ("last_price", "parameters", "conventions", "results", "convergence"):
        if key not in report or report[key] != expected[key]:
            raise ValueError(f"Replay result mismatch in {key}: saved values differ from the reproduced run.")
    if "out_of_sample" in report:
        saved_diagnostic = report["out_of_sample"]
        expected_diagnostic = expected["out_of_sample"]
        # The Wilson interval was added after the original diagnostic schema.
        if "violation_rate_interval" not in saved_diagnostic.get("evaluation", {}):
            expected_diagnostic["evaluation"].pop("violation_rate_interval", None)
        if saved_diagnostic != expected_diagnostic:
            raise ValueError("Replay result mismatch in out_of_sample: saved values differ from the reproduced run.")
    if "calibration_sensitivity" in report and (report["calibration_sensitivity"]
                                                 != expected["calibration_sensitivity"]):
        raise ValueError("Replay result mismatch in calibration_sensitivity.")
    return report


def _section(mapping, key, where="report"):
    """Return ``mapping[key]`` as an object or raise ``ValueError``."""
    value = mapping.get(key) if isinstance(mapping, dict) else None
    if not isinstance(value, dict):
        raise ValueError(f"Malformed report: {where}.{key} must be an object.")
    return value


def _require(mapping, keys, where):
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ValueError(f"Malformed report: {where} is missing {missing}.")


_SIMULATION_FIELDS = frozenset(field.name for field in fields(SimulationConfig))


def _saved_simulation_config(report):
    """``SimulationConfig`` from the saved ``simulation`` block (ValueError if malformed)."""
    saved = _section(report, "simulation")
    unknown = sorted(set(saved) - _SIMULATION_FIELDS)
    if unknown:
        raise ValueError(f"Malformed report: report.simulation has unknown keys {unknown}.")
    try:
        return SimulationConfig(**saved)
    except TypeError as exc:
        raise ValueError(f"Malformed report: invalid report.simulation ({exc}).") from exc


def _saved_diagnostic_configs(report):
    historical_config = None
    if "out_of_sample" in report:
        protocol = _section(_section(report, "out_of_sample"), "protocol",
                            "report.out_of_sample")
        _require(protocol, ("calibration_observations", "horizon_days", "alpha"),
                 "report.out_of_sample.protocol")
        historical_config = {
            "calibration_observations": protocol["calibration_observations"],
            "horizon_days": protocol["horizon_days"], "alpha": protocol["alpha"]}
        for key in ("calibration_mode", "recalibration_frequency"):
            if key in protocol:
                historical_config[key] = protocol[key]
    sensitivity_config = None
    if "calibration_sensitivity" in report:
        configuration = _section(_section(report, "calibration_sensitivity"), "configuration",
                                 "report.calibration_sensitivity")
        _require(configuration, ("mu_delta", "sigma_relative_delta"),
                 "report.calibration_sensitivity.configuration")
        sensitivity_config = {"mu_delta": configuration["mu_delta"],
                              "sigma_relative_delta": configuration["sigma_relative_delta"]}
        if "scenario_levels" in configuration:
            sensitivity_config["scenario_levels"] = configuration["scenario_levels"]
    return historical_config, sensitivity_config


def _saved_sampling(report):
    saved = report["sampling"]
    scrambles = saved.get("qmc_scrambles")
    return SamplingConfig(variance_reduction=saved["variance_reduction"],
                          qmc_scrambles=16 if scrambles is None else scrambles)


_V2_COMPARED = {
    ("simulation", "single_asset_gbm"): (
        "report_kind", "model", "measure", "last_price", "parameters", "model_parameters",
        "simulation", "sampling", "conventions", "results", "convergence",
        "convergence_estimator", "out_of_sample", "calibration_sensitivity"),
    ("simulation", "multi_asset_gbm"): (
        "report_kind", "model", "measure", "model_parameters", "simulation", "sampling",
        "portfolio", "conventions", "results", "limitations"),
    ("pricing", "black_scholes_analytic"): (
        "report_kind", "model", "measure", "inputs", "pricing_metadata", "conventions",
        "results", "warnings"),
    ("calibration", "single_asset_gbm"): (
        "report_kind", "model", "measure", "last_price", "parameters", "configuration",
        "conventions", "results", "warnings", "notes"),
    ("diagnostics", "single_asset_gbm"): (
        "report_kind", "model", "measure", "configuration", "conventions", "results",
        "warnings"),
}


def _report_pair(report):
    """``(report_kind, model)`` of a v2 report after structural checks.

    A v2 report written before ``report_kind`` existed (E9.2, single-asset
    GBM only) is read as ``"simulation"``; new reports always carry it, so a
    missing ``report_kind`` with any other model is malformed.
    """
    if "report_kind" not in report and report.get("model") != "single_asset_gbm":
        raise ValueError("Malformed schema v2 report: report_kind is required for model "
                         f"{report.get('model')!r} (only legacy single_asset_gbm reports "
                         "may omit it).")
    kind = report.get("report_kind", "simulation")
    if kind not in REPORT_KINDS_V2:
        raise ValueError(f"Malformed schema v2 report: report_kind {kind!r} is not one of "
                         f"{REPORT_KINDS_V2}.")
    model = report.get("model")
    if model not in REPORT_MODELS_V2:
        raise ValueError("Unsupported report schema/model.")
    pair = (kind, model)
    if pair not in REPORT_V2_TOP_LEVEL_KEYS:
        raise ValueError(f"Offline replay of model {model!r} with report_kind {kind!r} "
                         "is not supported yet.")
    extra = sorted(set(report) - REPORT_V2_TOP_LEVEL_KEYS[pair])
    if extra:
        raise ValueError(f"Malformed schema v2 report: unexpected top-level keys {extra}.")
    if "run_configuration" in report and not isinstance(report["run_configuration"], dict):
        raise ValueError("Malformed schema v2 report: run_configuration must be an object.")
    return pair


def _replay_arguments(report, pair):
    """Inputs that reproduce a v2 report of ``pair`` (see ``read_replay_settings``)."""
    if pair == ("simulation", "single_asset_gbm"):
        for section in ("historical_data", "simulation", "sampling"):
            if not isinstance(report.get(section), dict):
                raise ValueError(f"Malformed schema v2 report: missing or non-object {section!r}.")
        if "variance_reduction" not in report["sampling"]:
            raise ValueError("Malformed schema v2 report: sampling lacks 'variance_reduction'.")
        historical_config, sensitivity_config = _saved_diagnostic_configs(report)
        return {"snapshot": report["historical_data"],
                "config": _saved_simulation_config(report),
                "sampling": _saved_sampling(report),
                "out_of_sample_config": historical_config,
                "sensitivity_config": sensitivity_config}
    if pair == ("simulation", "multi_asset_gbm"):
        snapshot = _section(report, "historical_data")
        portfolio = _section(report, "portfolio")
        _require(portfolio, ("weights", "weights_source"), "report.portfolio")
        weights = (None if portfolio["weights_source"] == _EQUAL_WEIGHTS
                   else portfolio["weights"])
        return {"snapshot": snapshot, "config": _saved_simulation_config(report),
                "weights": weights}
    if pair == ("pricing", "black_scholes_analytic"):
        inputs = _section(report, "inputs")
        _require(inputs, (*_PRICING_INPUT_KEYS, "spot_source", "sigma_source"), "report.inputs")
        snapshot = report.get("historical_data")
        if "historical_data" in report and not isinstance(snapshot, dict):
            raise ValueError("Malformed report: report.historical_data must be an object.")
        derived = {"spot": inputs["spot_source"] == "snapshot_last_close",
                   "sigma": inputs["sigma_source"] == "historical_proxy"}
        return {"snapshot": snapshot,
                "pricing": {"kind": inputs["option_kind"], "strike": inputs["strike"],
                            "maturity": inputs["maturity"], "rate": inputs["rate"],
                            "dividend_yield": inputs["dividend_yield"],
                            "spot": None if derived["spot"] else inputs["spot"],
                            "sigma": None if derived["sigma"] else inputs["sigma"],
                            "market_price": inputs["market_price"]}}
    configuration = _section(report, "configuration")
    snapshot = _section(report, "historical_data")
    if pair == ("calibration", "single_asset_gbm"):
        _require(configuration, ("level", "seed"), "report.configuration")
        return {"snapshot": snapshot, "level": configuration["level"],
                "seed": configuration["seed"]}
    _require(configuration, ("alpha", "holm"), "report.configuration")
    return {"snapshot": snapshot, "alpha": configuration["alpha"],
            "holm": configuration["holm"]}


def _rebuild(pair, arguments):
    """Re-run the builder of ``pair`` with ``arguments`` (no run_configuration)."""
    if pair == ("simulation", "single_asset_gbm"):
        return run_simulation(arguments["snapshot"], arguments["config"],
                              arguments["out_of_sample_config"], arguments["sensitivity_config"],
                              schema_version=2, sampling=arguments["sampling"])[0]
    if pair == ("simulation", "multi_asset_gbm"):
        return run_multi_asset_simulation(arguments["snapshot"], arguments["config"],
                                          weights=arguments["weights"])[0]
    if pair == ("pricing", "black_scholes_analytic"):
        return run_pricing(snapshot=arguments["snapshot"], **arguments["pricing"])
    if pair == ("calibration", "single_asset_gbm"):
        return run_calibration(arguments["snapshot"], level=arguments["level"],
                               seed=arguments["seed"])
    return run_diagnostics(arguments["snapshot"], alpha=arguments["alpha"],
                           holm=arguments["holm"])


def _read_report_v2(report):
    pair = _report_pair(report)
    arguments = _replay_arguments(report, pair)
    try:
        expected = _rebuild(pair, arguments)
    except (TypeError, KeyError) as exc:
        raise ValueError(f"Malformed schema v2 report: replay inputs are invalid ({exc!r}).") from exc
    for key in _V2_COMPARED[pair]:
        if key == "report_kind" and key not in report:
            continue  # legacy single-asset GBM report (checked by _report_pair)
        if (key in report) != (key in expected) or report.get(key) != expected.get(key):
            raise ValueError(f"Replay result mismatch in {key}: saved values differ from the reproduced run.")
    return report


def read_replay_settings(path):
    """Return the replay inputs of a v1 or v2 report after validating it.

    Always ``{"schema_version", "report_kind", "model", "run_configuration"}``
    (``run_configuration`` is the saved object or ``None``) plus, per kind:

    * ``"simulation"`` / ``single_asset_gbm`` (v1 and v2): ``snapshot``,
      ``config`` (``SimulationConfig``), ``sampling`` (``SamplingConfig`` for
      v2, ``None`` for v1 = plain i.i.d.), ``out_of_sample_config`` and
      ``sensitivity_config`` (mappings or ``None``). Re-run with
      ``run_simulation(snapshot, config, out_of_sample_config,
      sensitivity_config, schema_version=..., sampling=sampling)``.
    * ``"simulation"`` / ``multi_asset_gbm``: ``snapshot`` (multi-asset),
      ``config`` and ``weights`` (list, or ``None`` for the default equal
      weights): ``run_multi_asset_simulation(snapshot, config, weights=...)``.
    * ``"pricing"``: ``snapshot`` (or ``None``) and ``pricing``, the keyword
      arguments of ``run_pricing`` (``spot``/``sigma`` are ``None`` when they
      were derived from the snapshot): ``run_pricing(snapshot=snapshot,
      **pricing)``.
    * ``"calibration"``: ``snapshot``, ``level``, ``seed``:
      ``run_calibration(snapshot, level=level, seed=seed)``.
    * ``"diagnostics"``: ``snapshot``, ``alpha``, ``holm``:
      ``run_diagnostics(snapshot, alpha=alpha, holm=holm)``.
    """
    report = read_report(path)
    common = {"schema_version": report["schema_version"],
              "run_configuration": report.get("run_configuration")}
    if report["schema_version"] == 1:
        historical_config, sensitivity_config = _saved_diagnostic_configs(report)
        return {**common, "report_kind": "simulation", "model": report["model"],
                "snapshot": report["historical_data"],
                "config": _saved_simulation_config(report), "sampling": None,
                "out_of_sample_config": historical_config,
                "sensitivity_config": sensitivity_config}
    pair = _report_pair(report)
    return {**common, "report_kind": pair[0], "model": pair[1],
            **_replay_arguments(report, pair)}


def read_replay(path):
    """Return ``(snapshot, config)`` of a v1 or plain-sampling single-asset v2 report.

    A v2 report with variance reduction cannot be reproduced from these two
    values alone (``run_simulation`` would silently draw i.i.d. paths), so it
    is refused, as are the other v2 kinds and models; use
    ``read_replay_settings``, which returns every replay input.
    """
    report = read_report(path)
    if report["schema_version"] == 2:
        pair = _report_pair(report)
        if pair != ("simulation", "single_asset_gbm"):
            raise ValueError(f"read_replay supports only single-asset simulation reports; this "
                             f"is report_kind={pair[0]!r}, model={pair[1]!r}. Use "
                             "read_replay_settings instead.")
        if report["sampling"]["variance_reduction"] != "none":
            raise ValueError(
                "read_replay drops sampling; this schema v2 report uses variance_reduction="
                f"{report['sampling']['variance_reduction']!r}. Use read_replay_settings instead.")
    snapshot = report["historical_data"]
    return snapshot, _saved_simulation_config(report)
