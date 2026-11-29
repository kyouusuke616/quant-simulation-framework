"""JSON simulation records with historical snapshots for offline replay."""

from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import NormalDist

import numpy as np
import pandas as pd

from calibration.estimation import TRADING_DAYS, estimate_gbm_params
from calibration.prices import validate_prices
from simulation.gbm import simulate_gbm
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
#: Models named by schema v2 (``docs/report-schema-v2.json``). Only
#: ``single_asset_gbm`` has a report builder and offline replay so far; the
#: other names reserve the vocabulary for epics integrated later.
REPORT_MODELS_V2 = ("single_asset_gbm", "gbm_t_shocks", "merton_jump", "kou_jump",
                    "heston", "garch_t", "multi_asset_gbm", "black_scholes_mc")
REPLAYABLE_MODELS_V2 = ("single_asset_gbm",)
#: Top-level keys allowed by schema v2; must equal the ``properties`` of
#: ``docs/report-schema-v2.json`` (``additionalProperties: false``).
REPORT_V2_TOP_LEVEL_KEYS = frozenset({
    "schema_version", "model", "measure", "historical_data", "last_price", "parameters",
    "model_parameters", "simulation", "sampling", "conventions", "results", "convergence",
    "convergence_estimator", "out_of_sample", "calibration_sensitivity", "company_analysis",
    "environment"})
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


def _run_simulation_v2(snapshot, config, out_of_sample_config, sensitivity_config, sampling):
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
        "schema_version": 2, "model": "single_asset_gbm", "measure": "physical",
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
        "environment": _environment(),
    }
    if mode == "none":
        # Same i.i.d. prefix analysis as v1; its reference SE assumes i.i.d. draws.
        report["convergence"] = convergence_analysis(terminal, theory)
    _diagnostics(report, prices, snapshot, s0, mu, sigma, config,
                 out_of_sample_config, sensitivity_config)
    json.dumps(report, allow_nan=False)
    return report, paths


def run_simulation(snapshot, config, out_of_sample_config=None, sensitivity_config=None,
                   *, schema_version=1, sampling=None):
    """Return a deterministic, JSON-safe report and its simulated paths.

    ``schema_version=1`` (default) keeps the published v1 report unchanged.
    ``schema_version=2`` adds ``measure``, ``model_parameters``, ``sampling``
    (with ``sampling=SamplingConfig(...)``), estimator-specific terminal-mean
    results and convergence; see ``docs/report-schema-v2.json``.
    """
    if schema_version == 2:
        return _run_simulation_v2(snapshot, config, out_of_sample_config,
                                  sensitivity_config, sampling)
    if schema_version != 1:
        raise ValueError(f"schema_version must be one of {SUPPORTED_SCHEMA_VERSIONS}.")
    if sampling is not None:
        raise ValueError("sampling requires schema_version=2.")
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


def write_report(report, path):
    path = Path(path)
    content = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def read_report(path):
    """Read and replay-validate a v1 or v2 report (offline).

    v1 follows the original replay rules unchanged; v2 is reproduced with
    its saved ``simulation`` and ``sampling`` settings and every result
    section must match exactly.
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


_V2_COMPARED = ("model", "measure", "last_price", "parameters", "model_parameters",
                "simulation", "sampling", "conventions", "results", "convergence",
                "convergence_estimator", "out_of_sample", "calibration_sensitivity")


def _read_report_v2(report):
    extra = sorted(set(report) - REPORT_V2_TOP_LEVEL_KEYS)
    if extra:
        raise ValueError(f"Malformed schema v2 report: unexpected top-level keys {extra}.")
    for section in ("historical_data", "simulation", "sampling"):
        if not isinstance(report.get(section), dict):
            raise ValueError(f"Malformed schema v2 report: missing or non-object {section!r}.")
    if "variance_reduction" not in report["sampling"]:
        raise ValueError("Malformed schema v2 report: sampling lacks 'variance_reduction'.")
    if report.get("model") not in REPORT_MODELS_V2:
        raise ValueError("Unsupported report schema/model.")
    if report["model"] not in REPLAYABLE_MODELS_V2:
        raise ValueError(f"Offline replay of model {report['model']!r} is not supported yet.")
    snapshot = report["historical_data"]
    prices_from_snapshot(snapshot)
    config = _saved_simulation_config(report)
    sampling = _saved_sampling(report)
    historical_config, sensitivity_config = _saved_diagnostic_configs(report)
    expected, _ = run_simulation(snapshot, config, historical_config, sensitivity_config,
                                 schema_version=2, sampling=sampling)
    for key in _V2_COMPARED:
        if report.get(key) != expected.get(key):
            raise ValueError(f"Replay result mismatch in {key}: saved values differ from the reproduced run.")
    return report


def read_replay_settings(path):
    """Return the replay inputs of a v1 or v2 report after validating it.

    ``{"schema_version", "snapshot", "config", "sampling"}``; ``sampling`` is
    a ``SamplingConfig`` for v2 and ``None`` for v1 (plain i.i.d. sampling).
    """
    report = read_report(path)
    sampling = _saved_sampling(report) if report["schema_version"] == 2 else None
    return {"schema_version": report["schema_version"],
            "snapshot": report["historical_data"],
            "config": _saved_simulation_config(report), "sampling": sampling}


def read_replay(path):
    """Return ``(snapshot, config)`` of a v1 or plain-sampling v2 report.

    A v2 report with variance reduction cannot be reproduced from these two
    values alone (``run_simulation`` would silently draw i.i.d. paths), so it
    is refused; use ``read_replay_settings``, which also returns ``sampling``.
    """
    report = read_report(path)
    if (report["schema_version"] == 2
            and report["sampling"]["variance_reduction"] != "none"):
        raise ValueError(
            "read_replay drops sampling; this schema v2 report uses variance_reduction="
            f"{report['sampling']['variance_reduction']!r}. Use read_replay_settings instead.")
    snapshot = report["historical_data"]
    return snapshot, _saved_simulation_config(report)
