"""E9.1 builders: schema v2 ``report_kind`` simulation/pricing/calibration/diagnostics (offline).

Synthetic deterministic snapshots only; no network. Fixed seeds.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calibration.data import multi_asset_snapshot
from calibration.estimation import estimate_gbm_params
from pricing.black_scholes import bs_price
from simulation.report import (REPORT_KINDS_V2, SamplingConfig, SimulationConfig,
                               historical_snapshot, prices_from_snapshot, read_replay,
                               read_replay_settings, read_report, run_calibration,
                               run_diagnostics, run_multi_asset_simulation, run_pricing,
                               run_simulation, write_report)
from tests.json_schema_subset import validate

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "docs" / "report-schema-v2.json").read_text(encoding="utf-8"))
RETRIEVED = "2025-01-02T00:00:00Z"
RUN_CONFIGURATION = {"config_file": "run.toml", "config_sha256": "0" * 64,
                     "sources": {"seed": "cli", "n_sims": "file", "horizon": "default"}}


def _series(seed, n=300, start=0):
    dates = pd.bdate_range("2024-01-01", periods=n + start)[start:]
    returns = np.random.default_rng(seed).normal(0.0004, 0.012, n - 1)
    return pd.Series(100.0 * np.exp(np.concatenate([[0.0], np.cumsum(returns)])), index=dates)


@pytest.fixture(scope="module")
def snapshot():
    return historical_snapshot(_series(11), ticker="SYN", period="fixture",
                               retrieved_at=RETRIEVED, source="deterministic_test_fixture")


@pytest.fixture(scope="module")
def multi():
    # BBB starts 4 business days later: the inner join drops 4 dates of AAA and CCC.
    return multi_asset_snapshot({"AAA": _series(1), "BBB": _series(2, n=296, start=4),
                                 "CCC": _series(3)},
                                period="fixture", retrieved_at=RETRIEVED,
                                source="deterministic_test_fixture")


CONFIG = SimulationConfig(horizon=0.5, steps=3, n_sims=400, seed=5)


def _builders(snapshot, multi):
    return {
        "simulation": lambda **kw: run_simulation(snapshot, CONFIG, schema_version=2, **kw)[0],
        "multi_asset": lambda **kw: run_multi_asset_simulation(multi, CONFIG, **kw)[0],
        "pricing": lambda **kw: run_pricing(kind="call", strike=100.0, maturity=0.5, rate=0.03,
                                            dividend_yield=0.01, snapshot=snapshot,
                                            market_price=30.0, **kw),
        "calibration": lambda **kw: run_calibration(snapshot, **kw),
        "diagnostics": lambda **kw: run_diagnostics(snapshot, holm=True, **kw),
    }


NAMES = ["simulation", "multi_asset", "pricing", "calibration", "diagnostics"]


@pytest.fixture(scope="module")
def reports(snapshot, multi):
    return {name: build(run_configuration=RUN_CONFIGURATION)
            for name, build in _builders(snapshot, multi).items()}


@pytest.mark.parametrize("name", NAMES)
def test_every_kind_validates_roundtrips_and_replays(reports, tmp_path, name):
    report = reports[name]
    assert report["report_kind"] in REPORT_KINDS_V2
    assert validate(report, SCHEMA) == []
    json.dumps(report, allow_nan=False)
    path = tmp_path / f"{name}.json"
    write_report(report, path)
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    assert read_report(path) == report
    settings = read_replay_settings(path)
    assert settings["report_kind"] == report["report_kind"]
    assert settings["model"] == report["model"]
    assert settings["run_configuration"] == RUN_CONFIGURATION


@pytest.mark.parametrize("name", NAMES)
def test_run_configuration_is_preserved_but_not_compared(reports, tmp_path, name):
    report = deepcopy(reports[name])
    report["run_configuration"]["sources"]["seed"] = "file"
    path = tmp_path / "rc.json"
    write_report(report, path)
    assert read_report(path)["run_configuration"]["sources"]["seed"] == "file"
    report["run_configuration"] = ["not", "an", "object"]
    write_report(report, path)
    with pytest.raises(ValueError, match="run_configuration"):
        read_report(path)


@pytest.mark.parametrize("name", NAMES)
def test_run_configuration_must_be_an_object(snapshot, multi, name):
    build = _builders(snapshot, multi)[name]
    with pytest.raises(ValueError, match="run_configuration"):
        build(run_configuration=["cli"])
    with pytest.raises(ValueError, match="run_configuration"):
        build(run_configuration={"bad": float("nan")})
    assert "run_configuration" not in build()


def test_v1_rejects_run_configuration(snapshot):
    with pytest.raises(ValueError, match="schema_version=2"):
        run_simulation(snapshot, CONFIG, run_configuration=RUN_CONFIGURATION)


_TAMPER = {
    "simulation": lambda r: r["results"]["risk"].update({"var": r["results"]["risk"]["var"] + 1e-9}),
    "multi_asset": lambda r: r["results"]["cvar_contributions"]["contributions"].__setitem__(
        0, r["results"]["cvar_contributions"]["contributions"][0] + 1e-12),
    "pricing": lambda r: r["results"]["greeks"].update({"vega": 0.0}),
    "calibration": lambda r: r["results"]["sigma_block_bootstrap_interval"]["interval"].__setitem__(
        0, 0.0),
    "diagnostics": lambda r: r["results"]["gbm_diagnostics"]["tests"][0].update({"pvalue": 0.5}),
}


@pytest.mark.parametrize("name", NAMES)
def test_tampered_results_rejected(reports, tmp_path, name):
    bad = deepcopy(reports[name])
    _TAMPER[name](bad)
    path = tmp_path / "bad.json"
    write_report(bad, path)
    with pytest.raises(ValueError, match="Replay result mismatch in results"):
        read_report(path)


@pytest.mark.parametrize("name", NAMES)
def test_wrong_report_kind_rejected(reports, tmp_path, name):
    bad = deepcopy(reports[name])
    bad["report_kind"] = "diagnostics" if bad["report_kind"] != "diagnostics" else "pricing"
    assert validate(bad, SCHEMA) != []
    path = tmp_path / "kind.json"
    write_report(bad, path)
    with pytest.raises(ValueError):
        read_report(path)
    bad["report_kind"] = "forecast"
    write_report(bad, path)
    with pytest.raises(ValueError, match="report_kind"):
        read_report(path)


def test_legacy_v2_without_report_kind_reads_as_simulation(reports, tmp_path):
    legacy = deepcopy(reports["simulation"])
    del legacy["report_kind"], legacy["run_configuration"]
    path = tmp_path / "legacy.json"
    write_report(legacy, path)
    assert read_report(path) == legacy
    assert read_replay_settings(path)["report_kind"] == "simulation"


@pytest.mark.parametrize("name", NAMES[1:])
def test_missing_report_kind_rejected_for_non_legacy_reports(reports, tmp_path, name):
    """P3-a: only single-asset GBM simulation v2 reports predate ``report_kind``.

    Calibration/diagnostics also use ``single_asset_gbm``; read as legacy
    simulation they are refused by the top-level key check instead.
    """
    bad = deepcopy(reports[name])
    del bad["report_kind"]
    assert validate(bad, SCHEMA) != []
    path = tmp_path / "nokind.json"
    write_report(bad, path)
    message = "report_kind" if bad["model"] != "single_asset_gbm" else "top-level keys"
    with pytest.raises(ValueError, match=message):
        read_report(path)
    with pytest.raises(ValueError, match=message):
        read_replay_settings(path)


def test_qmc_report_with_null_convergence_rejected(snapshot, tmp_path):
    """P3-b: an explicit null must not match a key the replay does not produce."""
    report = run_simulation(snapshot, SimulationConfig(horizon=0.5, steps=2, n_sims=64, seed=5),
                            schema_version=2, sampling=SamplingConfig("qmc", 16))[0]
    assert "convergence" not in report
    bad = deepcopy(report)
    bad["convergence"] = None
    path = tmp_path / "qmc_null.json"
    write_report(bad, path)
    with pytest.raises(ValueError, match="convergence"):
        read_report(path)


def test_pricing_with_null_historical_data_rejected(tmp_path):
    """P3-b: a pricing report without a snapshot omits historical_data; null is not absence."""
    report = run_pricing(kind="put", strike=100.0, maturity=0.5, rate=0.03, dividend_yield=0.0,
                         spot=95.0, sigma=0.2)
    assert "historical_data" not in report
    path = tmp_path / "pricing.json"
    write_report(report, path)
    assert read_report(path) == report
    bad = deepcopy(report)
    bad["historical_data"] = None
    write_report(bad, path)
    with pytest.raises(ValueError, match="historical_data"):
        read_report(path)


def test_read_replay_only_for_single_asset_simulation(reports, tmp_path):
    for name in NAMES[1:]:
        path = tmp_path / f"{name}.json"
        write_report(reports[name], path)
        with pytest.raises(ValueError, match="read_replay_settings"):
            read_replay(path)


def test_settings_rebuild_each_kind(reports, tmp_path):
    """The documented read_replay_settings contract reproduces every kind."""
    rebuilt = {}
    for name in NAMES:
        path = tmp_path / f"{name}.json"
        write_report(reports[name], path)
        s = read_replay_settings(path)
        if name == "simulation":
            rebuilt[name] = run_simulation(s["snapshot"], s["config"], s["out_of_sample_config"],
                                           s["sensitivity_config"], schema_version=2,
                                           sampling=s["sampling"])[0]
            assert s["sampling"] == SamplingConfig()
        elif name == "multi_asset":
            assert s["weights"] is None
            rebuilt[name] = run_multi_asset_simulation(s["snapshot"], s["config"],
                                                       weights=s["weights"])[0]
        elif name == "pricing":
            assert s["pricing"]["sigma"] is None and s["pricing"]["spot"] is None
            rebuilt[name] = run_pricing(snapshot=s["snapshot"], **s["pricing"])
        elif name == "calibration":
            rebuilt[name] = run_calibration(s["snapshot"], level=s["level"], seed=s["seed"])
        else:
            rebuilt[name] = run_diagnostics(s["snapshot"], alpha=s["alpha"], holm=s["holm"])
        for key in ("results", "conventions", "report_kind", "model", "measure"):
            assert rebuilt[name][key] == reports[name][key], (name, key)


# --- multi-asset -------------------------------------------------------------

def test_multi_asset_contents(reports, multi):
    report = reports["multi_asset"]
    params = report["model_parameters"]["multi_asset_gbm"]
    assert params["tickers"] == ["AAA", "BBB", "CCC"]
    assert params["correlation_source"] == "historical_sample"
    assert params["alignment"]["dropped_dates"] == {"AAA": 4, "BBB": 0, "CCC": 4}
    assert params["alignment"]["common_dates"] == 296
    last = {t: multi["assets"][t]["observations"][-1]["close"] for t in params["tickers"]}
    assert params["s0"] == [last[t] for t in params["tickers"]]
    portfolio = report["portfolio"]
    assert portfolio["weights_source"] == "default_equal_weight"
    assert portfolio["weights_sum"] == pytest.approx(1.0, abs=1e-12)
    assert portfolio["initial_value"] == pytest.approx(1.0, rel=1e-12)
    results = report["results"]
    contributions = results["cvar_contributions"]
    assert contributions["var"] == results["risk"]["var"]
    assert contributions["cvar"] == results["risk"]["cvar"]
    assert sum(contributions["contributions"]) == pytest.approx(contributions["cvar"], abs=1e-12)
    assert results["risk_intervals"]["units"]["var"] == "portfolio_currency"
    assert any("currency" in text and "FX" in text for text in report["limitations"])
    # Per-asset terminal mean within 4 SE of s0*exp(mu*T) (N = 400, fixed seed).
    for row, s0, mu in zip(results["terminal_mean_by_asset"], params["s0"], params["mu"]):
        assert row["theoretical"] == pytest.approx(s0 * math.exp(mu * CONFIG.horizon), rel=1e-12)
        assert abs(row["estimate"] - row["theoretical"]) <= 4 * row["standard_error"]


def test_multi_asset_returns_paths_and_user_weights(multi, tmp_path):
    report, asset_paths, values = run_multi_asset_simulation(multi, CONFIG,
                                                             weights=[0.5, 0.3, 0.2])
    assert asset_paths.shape == (CONFIG.steps + 1, CONFIG.n_sims, 3)
    assert values.shape == (CONFIG.steps + 1, CONFIG.n_sims)
    assert np.all(values[0] == values[0, 0])
    assert report["portfolio"]["weights"] == [0.5, 0.3, 0.2]
    path = tmp_path / "weights.json"
    write_report(report, path)
    assert read_report(path) == report
    assert read_replay_settings(path)["weights"] == [0.5, 0.3, 0.2]


@pytest.mark.parametrize("weights", [[0.5, 0.5], [0.5, 0.5, 0.5], [True, 0.0, 0.0],
                                     [float("nan"), 0.5, 0.5], "abc"])
def test_multi_asset_invalid_weights(multi, weights):
    with pytest.raises(ValueError):
        run_multi_asset_simulation(multi, CONFIG, weights=weights)


def test_multi_asset_memory_budget_is_checked(multi):
    huge = SimulationConfig(horizon=1.0, steps=252, n_sims=10**7, seed=1)
    with pytest.raises(ValueError, match="bytes"):
        run_multi_asset_simulation(multi, huge)


# --- pricing -----------------------------------------------------------------

def test_pricing_historical_proxy_never_uses_mu(reports, snapshot):
    report = reports["pricing"]
    prices = prices_from_snapshot(snapshot)
    _, sigma = estimate_gbm_params(prices)
    inputs = report["inputs"]
    assert inputs["sigma_source"] == "historical_proxy" and inputs["sigma"] == sigma
    assert inputs["spot_source"] == "snapshot_last_close"
    assert inputs["spot"] == float(prices.iloc[-1])
    assert report["measure"] == "risk_neutral"
    assert report["pricing_metadata"]["sigma_source"] == "historical_proxy"
    assert report["results"]["price"] == bs_price(inputs["spot"], 100.0, 0.5, 0.03, 0.01,
                                                  sigma, "call")
    assert any("implied" in text for text in report["warnings"])


def test_pricing_user_sigma_and_implied_volatility(tmp_path):
    price = bs_price(100.0, 95.0, 1.0, 0.02, 0.0, 0.3, "put")
    report = run_pricing(kind="put", strike=95.0, maturity=1.0, rate=0.02, dividend_yield=0.0,
                         spot=100.0, sigma=0.2, market_price=price)
    assert report["inputs"]["sigma_source"] == "user_supplied"
    assert report["warnings"] == []
    assert "historical_data" not in report
    assert report["results"]["implied_volatility"]["implied_volatility"] == \
        pytest.approx(0.3, abs=1e-8)
    assert validate(report, SCHEMA) == []
    path = tmp_path / "put.json"
    write_report(report, path)
    assert read_report(path) == report


def test_pricing_invalid_inputs(snapshot):
    common = {"kind": "call", "strike": 100.0, "maturity": 1.0, "rate": 0.0,
              "dividend_yield": 0.0}
    with pytest.raises(ValueError, match="sigma"):
        run_pricing(**common, spot=100.0)
    with pytest.raises(ValueError, match="spot"):
        run_pricing(**common, sigma=0.2)
    with pytest.raises(ValueError, match="no-arbitrage"):
        run_pricing(**common, spot=100.0, sigma=0.2, market_price=150.0)
    with pytest.raises(ValueError):
        run_pricing(**common, spot=100.0, sigma=True)
    with pytest.raises(ValueError):
        run_pricing(**{**common, "strike": [90.0, 100.0]}, spot=100.0, sigma=0.2)


# --- calibration / diagnostics -------------------------------------------------

def test_calibration_contents(reports, snapshot):
    report = reports["calibration"]
    mu, sigma = estimate_gbm_params(prices_from_snapshot(snapshot))
    assert report["parameters"]["mu"] == mu and report["parameters"]["sigma"] == sigma
    assert report["configuration"] == {"level": 0.95, "seed": 42}
    assert report["results"]["sigma_block_bootstrap_interval"]["seed"] == 42
    assert any("GARCH" in note and "not nominal" in note for note in report["notes"])
    other = run_calibration(snapshot, seed=7)
    assert other["results"]["sigma_chi2_interval"] == report["results"]["sigma_chi2_interval"]
    assert other["results"]["sigma_block_bootstrap_interval"]["interval"] != \
        report["results"]["sigma_block_bootstrap_interval"]["interval"]
    with pytest.raises(ValueError):
        run_calibration(snapshot, seed=-1)


def test_diagnostics_contents(reports):
    report = reports["diagnostics"]
    diagnostics = report["results"]["gbm_diagnostics"]
    assert report["configuration"]["lags"] == [5, 10, 20]
    assert "holm" in diagnostics["multiple_testing"]
    assert diagnostics["multiple_testing"]["warning"] in report["warnings"]
