"""E9.1: subcommands of main.py, --config precedence and flat --replay of v2 (offline).

Every test runs without network: providers are monkeypatched to raise and
``socket`` creation is blocked. Data come from local CSV files, the snapshot
cache and the frozen v1 fixture.
"""

from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
import types

import pytest

import main as main_module
from gbm_cli import config as run_config
from gbm_cli import sources
from simulation.report import (SamplingConfig, SimulationConfig, run_calibration,
                               run_simulation, write_report)

FIXTURE_V1 = Path(__file__).resolve().parent / "fixtures" / "report_v1_synthetic.json"
PNG = b"\x89PNG"


class NetworkCalled(AssertionError):
    pass


def _refuse(*args, **kwargs):
    raise NetworkCalled("network/provider access attempted")


class _BlockedSocket(socket.socket):
    def __init__(self, *args, **kwargs):
        raise NetworkCalled("socket creation attempted")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for module in (main_module, sources):
        monkeypatch.setattr(module, "download_prices", _refuse)
    monkeypatch.setattr(sources, "download_prices_multi", _refuse)
    monkeypatch.setattr(main_module, "download_company", _refuse)
    monkeypatch.setattr(socket, "socket", _BlockedSocket)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("Unexpected prompt"))


@pytest.fixture(scope="module")
def saved_v1():
    return json.loads(FIXTURE_V1.read_text(encoding="utf-8"))


def _csv(path: Path, observations, scale=1.0, shift=0) -> Path:
    rows = "".join(f"{row['date']},{row['close'] * scale + (i % 7) * shift}\n"
                   for i, row in enumerate(observations))
    path.write_text("date,close\n" + rows, encoding="utf-8")
    return path


def _report(name: str) -> dict:
    return json.loads((Path(name) / "report.json").read_text(encoding="utf-8"))


def _without_environment(report: dict) -> dict:
    return {key: value for key, value in report.items() if key != "environment"}


# -- dispatch ---------------------------------------------------------------

def test_flat_help_has_no_subcommands(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "--replay" in out and "--config" not in out


@pytest.mark.parametrize("name", ["simulate", "price", "risk", "calibrate", "diagnose", "replay"])
def test_each_subcommand_has_help_with_config(name, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main_module.main([name, "--help"])
    assert exit_info.value.code == 0
    assert "--config RUN.TOML" in capsys.readouterr().out


def test_simulate_help_records_pending_models_and_control(capsys):
    with pytest.raises(SystemExit):
        main_module.main(["simulate", "--help"])
    out = capsys.readouterr().out
    assert "merton, kou, heston and garch-t" in out
    assert "control variate is" in out and "not a sampling mode" in out


def test_unknown_model_rejected_by_choices():
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["simulate", "--ticker", "AAA", "--model", "heston"])
    assert exit_info.value.code == 2


# -- simulate, risk, replay ---------------------------------------------------

def test_simulate_qmc_publishes_v2_figures_and_replays_identically(saved_v1, tmp_path):
    csv = _csv(tmp_path / "a.csv", saved_v1["historical_data"]["observations"])
    main_module.main(["simulate", "--ticker", "AAA", "--prices-csv", str(csv), "--steps", "4",
              "--n-sims", "128", "--variance-reduction", "qmc", "--qmc-scrambles", "8",
              "--report", "s.json", "--no-plot"])
    report = _report("s")
    assert (report["schema_version"], report["report_kind"]) == (2, "simulation")
    assert report["sampling"]["variance_reduction"] == "qmc"
    assert report["sampling"]["qmc_scrambles"] == 8
    assert "convergence" not in report and "risk_intervals" not in report["results"]
    assert report["run_configuration"]["sources"]["n_sims"] == "cli"
    assert report["run_configuration"]["sources"]["seed"] == "default"
    for name in ("paths.png", "fan-chart.png", "loss-histogram.png", "convergence.png"):
        assert (tmp_path / "s" / name).read_bytes().startswith(PNG)
    main_module.main(["replay", "s/report.json", "--report", "r.json", "--no-plot"])
    assert (tmp_path / "r" / "report.json").read_bytes() == (tmp_path / "s" / "report.json").read_bytes()
    main_module.main(["risk", "s/report.json", "--plots", "plots"])
    assert sorted(path.name for path in (tmp_path / "plots").iterdir()) == [
        "fan-chart.png", "loss-histogram.png"]
    with pytest.raises(FileExistsError):
        main_module.main(["risk", "s/report.json", "--plots", "plots"])


def test_replay_subcommand_of_v1_fixture_matches(saved_v1, tmp_path):
    main_module.main(["replay", str(FIXTURE_V1), "--report", "v1.json", "--no-plot"])
    assert _without_environment(_report("v1")) == _without_environment(saved_v1)


def test_multi_asset_requires_explicit_correlation(saved_v1, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["simulate", "--assets", "AAA,BBB", "--offline", "--cache-dir", "c"])
    assert exit_info.value.code == 2
    for extra in (["--prices-csv", "x.csv"], ["--variance-reduction", "antithetic"]):
        with pytest.raises(SystemExit):
            main_module.main(["simulate", "--assets", "AAA,BBB", "--correlation-from-history", *extra])


def test_multi_asset_offline_from_cache_with_risk_plots(saved_v1, tmp_path):
    observations = saved_v1["historical_data"]["observations"]
    for ticker, scale, shift in (("AAA", 1.0, 0), ("BBB", 0.5, 1)):
        csv = _csv(tmp_path / f"{ticker}.csv", observations, scale, shift)
        main_module.main(["calibrate", "--ticker", ticker, "--prices-csv", str(csv),
                  "--cache-dir", "cache", "--report", f"cal-{ticker}.json"])
    main_module.main(["simulate", "--assets", "AAA,BBB", "--correlation-from-history",
              "--weights", "0.6,0.4", "--offline", "--period", "full_file",
              "--cache-dir", "cache", "--steps", "3", "--n-sims", "100",
              "--report", "m.json", "--no-plot"])
    report = _report("m")
    assert report["model"] == "multi_asset_gbm"
    assert report["portfolio"]["weights"] == [0.6, 0.4]
    for name in ("fan-chart.png", "loss-histogram.png", "correlation-heatmap.png"):
        assert (tmp_path / "m" / name).read_bytes().startswith(PNG)
    main_module.main(["risk", "m/report.json", "--plots", "mp"])
    assert (tmp_path / "mp" / "correlation-heatmap.png").is_file()
    assert not (tmp_path / "mp" / "report.json").exists()


# -- flat --replay of schema v2 (P2-1) ------------------------------------------

def test_flat_replay_of_v2_keeps_sampling(saved_v1, tmp_path):
    config = SimulationConfig(**{**saved_v1["simulation"], "n_sims": 64})
    report, _ = run_simulation(saved_v1["historical_data"], config, schema_version=2,
                               sampling=SamplingConfig("antithetic"))
    write_report(report, tmp_path / "source.json")
    main_module.main(["--replay", "source.json", "--no-calibration-sensitivity", "--no-plot",
              "--report", "flat.json"])
    replayed = _report("flat")
    assert replayed["schema_version"] == 2
    assert replayed["sampling"] == report["sampling"]
    assert replayed["results"] == report["results"]
    assert (tmp_path / "flat" / "convergence.png").read_bytes().startswith(PNG)


def test_flat_replay_refuses_other_v2_kinds(saved_v1, tmp_path):
    write_report(run_calibration(saved_v1["historical_data"]), tmp_path / "cal.json")
    with pytest.raises(ValueError, match="main.py replay"):
        main_module.main(["--replay", "cal.json", "--no-plot", "--report", "x.json"])
    assert not (tmp_path / "x").exists()


# -- price ----------------------------------------------------------------------

@pytest.mark.parametrize("extra", [[], ["--vol", "0.2", "--vol-from-history"],
                                   ["--vol", "0.2"]])
def test_price_volatility_source_rules(extra):
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["price", "--kind", "call", "--strike", "100", "--maturity", "1",
                  "--rate", "0.05", *extra])
    assert exit_info.value.code == 2


def test_price_from_history_warns_and_records_measure(saved_v1, tmp_path, capsys):
    csv = _csv(tmp_path / "a.csv", saved_v1["historical_data"]["observations"])
    main_module.main(["price", "--kind", "put", "--strike", "100", "--maturity", "0.5",
              "--rate", "0.03", "--vol-from-history", "--ticker", "AAA",
              "--prices-csv", str(csv), "--report", "p.json"])
    out = capsys.readouterr().out
    assert "volatilidade histórica não é volatilidade implícita" in out
    assert "historical_proxy" in out
    report = _report("p")
    assert report["measure"] == "risk_neutral"
    assert report["pricing_metadata"]["sigma_source"] == "historical_proxy"


# -- --config --------------------------------------------------------------------

@pytest.mark.skipif(sys.version_info < (3, 11), reason="--config needs tomllib (3.11+)")
def test_config_precedence_cli_file_default(saved_v1, tmp_path):
    csv = _csv(tmp_path / "a.csv", saved_v1["historical_data"]["observations"])
    (tmp_path / "run.toml").write_text(
        f'[simulate]\nticker = "AAA"\nprices_csv = "{csv.name}"\nsteps = 3\n'
        'n_sims = 512\nno_plot = true\n[price]\nkind = "call"\n', encoding="utf-8")
    main_module.main(["simulate", "--config", "run.toml", "--n-sims", "32", "--report", "c.json"])
    report = _report("c")
    assert report["simulation"]["n_sims"] == 32 and report["simulation"]["steps"] == 3
    provenance = report["run_configuration"]
    assert provenance["config_file"] == "run.toml"
    assert len(provenance["config_sha256"]) == 64
    assert provenance["sources"]["n_sims"] == "cli"
    assert provenance["sources"]["steps"] == "file"
    assert provenance["sources"]["horizon"] == "default"


@pytest.mark.parametrize("content", ['[simulate]\nbogus = 1\n', '[simulate]\nn_sims = 1.5\n',
                                     '[other]\nx = 1\n', '[simulate]\noffline = "yes"\n',
                                     'n_sims = 3\n'])
def test_config_rejects_invalid_entries(tmp_path, content):
    (tmp_path / "bad.toml").write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["simulate", "--config", "bad.toml"])
    assert exit_info.value.code == 2


def test_config_on_python_310_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(run_config, "sys", types.SimpleNamespace(version_info=(3, 10, 14)))
    with pytest.raises(ValueError, match=r"Python 3\.11\+.*tomli is not used"):
        run_config.load_toml(tmp_path / "missing.toml")


# ============================================================================
# Extended coverage (testador_quant, E9.1 at 502423f). Same offline fixture:
# providers raise, sockets are blocked, data come from CSV/cache/fixtures.
# ============================================================================

import math  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from calibration.cache import SnapshotCache  # noqa: E402
from calibration.estimation import estimate_gbm_params  # noqa: E402
from pricing.black_scholes import bs_price  # noqa: E402
from simulation.report import (historical_snapshot, run_diagnostics,  # noqa: E402
                               run_multi_asset_simulation, run_pricing)

ROOT = Path(__file__).resolve().parents[1]
RETRIEVED_AT = "2026-01-02T00:00:00+00:00"


def _files(directory) -> list[str]:
    return sorted(path.name for path in Path(directory).iterdir())


def _synthetic_snapshot(ticker: str, log_returns, *, s0=100.0, period="2y") -> dict:
    """Snapshot of ``s0 * exp(cumsum(log_returns))`` on business days."""
    closes = s0 * np.exp(np.concatenate([[0.0], np.cumsum(log_returns)]))
    index = pd.bdate_range("2025-01-02", periods=closes.size)
    return historical_snapshot(pd.Series(closes, index=index), ticker=ticker, period=period,
                               retrieved_at=RETRIEVED_AT, source="yfinance")


def _store_cache(directory: Path, period="2y") -> dict:
    """Write two synthetic tickers to a SnapshotCache; return the snapshots."""
    rng = np.random.default_rng(20261206)
    common = rng.normal(0.0, 0.010, 120)
    snapshots = {
        "AAA": _synthetic_snapshot("AAA", 0.0004 + common + rng.normal(0, 0.006, 120),
                                   period=period),
        "BBB": _synthetic_snapshot("BBB", 0.0001 + 0.5 * common + rng.normal(0, 0.012, 120),
                                   s0=40.0, period=period),
    }
    cache = SnapshotCache(directory)
    for snapshot in snapshots.values():
        cache.store(snapshot)
    return snapshots


def _csv_from_log_returns(path: Path, log_returns, s0=100.0) -> Path:
    closes = s0 * np.exp(np.concatenate([[0.0], np.cumsum(log_returns)]))
    dates = pd.bdate_range("2025-01-02", periods=closes.size)
    rows = "".join(f"{date.date().isoformat()},{close!r}\n"
                   for date, close in zip(dates, closes.tolist()))
    path.write_text("date,close\n" + rows, encoding="utf-8")
    return path


@pytest.fixture
def fixture_csv(saved_v1, tmp_path) -> Path:
    return _csv(tmp_path / "fixture.csv", saved_v1["historical_data"]["observations"])


# -- 1. flat-mode compatibility ---------------------------------------------------

def test_flat_help_is_exactly_the_flat_parser_help(capsys):
    expected = main_module.build_parser().format_help()
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["--help"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out == expected


def test_main_py_help_process_matches_flat_parser(monkeypatch):
    """The real ``python main.py --help`` prints the flat parser, not subcommands."""
    monkeypatch.setenv("COLUMNS", "100")
    parser = main_module.build_parser()
    parser.prog = "main.py"
    env = {**os.environ, "COLUMNS": "100", "MPLBACKEND": "Agg"}
    completed = subprocess.run([sys.executable, "main.py", "--help"], cwd=ROOT, env=env,
                               capture_output=True, text=True, timeout=120, check=True)
    assert completed.stdout == parser.format_help()
    assert "SUBCOMMAND" not in completed.stdout and "--config" not in completed.stdout


@pytest.mark.parametrize("arguments", [
    ["--steps", "0"], ["--n-sims", "-1"],
    ["--horizon", "nan"], ["--horizon", "inf"],
    ["--confidence", "0"], ["--confidence", "1"], ["--seed", "-1"],
])
def test_flat_invalid_values_of_test_main_rejected_through_main(arguments, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(arguments)
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "SUBCOMMAND" not in err and "--replay" in err  # flat usage line


@pytest.mark.parametrize("tokens", [["simulation"], ["Simulate"], ["prices"],
                                    ["--no-plot", "simulate"], ["--ticker", "AAA", "replay"]])
def test_non_subcommand_first_token_falls_back_to_flat_mode(tokens, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(tokens)
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments" in err
    assert "--replay" in err and "SUBCOMMAND" not in err


# -- 2. flat --replay of v2 (P2-1) ----------------------------------------------

@pytest.mark.parametrize("mode,scrambles", [("antithetic", 16), ("qmc", 8)])
def test_flat_replay_of_v2_variance_reduction_is_byte_identical(saved_v1, tmp_path, mode,
                                                                scrambles):
    config = SimulationConfig(**{**saved_v1["simulation"], "n_sims": 64})
    report, _ = run_simulation(saved_v1["historical_data"], config, schema_version=2,
                               sampling=SamplingConfig(mode, scrambles))
    write_report(report, tmp_path / "source.json")
    main_module.main(["--replay", "source.json", "--no-plot", "--report", "flat.json"])
    replayed = _report("flat")
    assert replayed["schema_version"] == 2
    assert replayed["sampling"] == report["sampling"]
    assert replayed["sampling"]["variance_reduction"] == mode
    assert replayed["results"] == report["results"]
    assert replayed["convergence_estimator"] == report["convergence_estimator"]
    assert (tmp_path / "flat" / "report.json").read_bytes() == \
        (tmp_path / "source.json").read_bytes()
    assert _files("flat") == ["convergence.png", "final-distribution.png", "paths.png",
                              "report.json"]


def test_flat_replay_of_subcommand_report_keeps_run_configuration(fixture_csv, tmp_path):
    main_module.main(["simulate", "--ticker", "AAA", "--prices-csv", str(fixture_csv), "--steps", "3",
              "--n-sims", "32", "--variance-reduction", "antithetic", "--report", "s.json",
              "--no-plot"])
    main_module.main(["--replay", "s/report.json", "--no-plot", "--report", "flat.json"])
    assert (tmp_path / "flat" / "report.json").read_bytes() == \
        (tmp_path / "s" / "report.json").read_bytes()


def _other_v2_reports(saved_v1, tmp_path) -> dict[str, Path]:
    snapshot = saved_v1["historical_data"]
    multi = _store_cache(tmp_path / "multi-cache")
    reports = {
        "pricing": run_pricing(kind="call", strike=100.0, maturity=1.0, rate=0.03,
                               dividend_yield=0.0, spot=100.0, sigma=0.2),
        "calibration": run_calibration(snapshot),
        "diagnostics": run_diagnostics(snapshot),
        "multi_asset": run_multi_asset_simulation(
            {"tickers": ["AAA", "BBB"], "assets": multi},
            SimulationConfig(0.5, 2, 20, 1, 0.95))[0],
    }
    paths = {}
    for name, report in reports.items():
        paths[name] = tmp_path / f"{name}.json"
        write_report(report, paths[name])
    return paths


def test_flat_replay_refuses_every_other_v2_kind_with_clear_error(saved_v1, tmp_path):
    for name, path in _other_v2_reports(saved_v1, tmp_path).items():
        with pytest.raises(ValueError, match="main.py replay") as error:
            main_module.main(["--replay", path.name, "--no-plot", "--report", f"x-{name}.json"])
        assert "single-asset simulation" in str(error.value)
        assert not (tmp_path / f"x-{name}").exists()
        with pytest.raises(SystemExit, match="^Erro:.*main.py replay"):
            main_module.cli(["--replay", path.name, "--no-plot", "--report", f"y-{name}.json"])


def test_flat_replay_of_v1_fixture_matches_except_environment(saved_v1, tmp_path):
    # The fixture's ``environment`` records the versions that wrote it; CI runs
    # other Python/numpy/pandas/scipy versions, so only that key is excluded.
    main_module.main(["--replay", str(FIXTURE_V1), "--no-plot", "--report", "v1.json"])
    replayed = _report("v1")
    assert replayed["schema_version"] == 1 and "environment" in replayed
    assert _without_environment(replayed) == _without_environment(saved_v1)
    assert _files("v1") == ["convergence.png", "final-distribution.png", "paths.png",
                            "report.json"]


# -- 3. simulate -----------------------------------------------------------------

@pytest.mark.parametrize("extra", [
    ["--assets", "AAA,BBB", "--offline", "--cache-dir", "c"],                       # no correlation
    ["--assets", "AAA,BBB", "--correlation-from-history", "--prices-csv", "x.csv"],
    ["--assets", "AAA,BBB", "--correlation-from-history", "--variance-reduction", "qmc"],
    ["--assets", "AAA,BBB", "--correlation-from-history", "--variance-reduction",
     "antithetic"],
    ["--assets", "AAA,BBB", "--correlation-from-history", "--qmc-scrambles", "4"],
    ["--assets", "AAA,BBB", "--correlation-from-history", "--weights", "1"],
    ["--assets", "AAA,BBB", "--correlation-from-history", "--weights", "0.2,0.3,0.5"],
    ["--assets", "AAA,BBB", "--correlation-from-history", "--weights", "0.5,nan"],
    ["--assets", "AAA,BBB", "--correlation-from-history", "--ticker", "CCC"],
    ["--assets", "AAA", "--correlation-from-history"],                               # one ticker
    ["--assets", "AAA,AAA", "--correlation-from-history"],                           # duplicated
    ["--ticker", "AAA", "--weights", "1"],
    ["--ticker", "AAA", "--correlation-from-history"],
    ["--ticker", "AAA", "--model", "merton"],
    ["--ticker", "AAA", "--model", "kou"],
    ["--ticker", "AAA", "--model", "garch-t"],
    ["--ticker", "AAA", "--model", "t"],
    ["--ticker", "AAA", "--variance-reduction", "control"],
    ["--ticker", "AAA", "--variance-reduction", "antithetic", "--n-sims", "101"],
    ["--ticker", "AAA", "--variance-reduction", "qmc", "--n-sims", "100"],           # 100/16
    ["--ticker", "AAA", "--variance-reduction", "qmc", "--n-sims", "96",
     "--qmc-scrambles", "8"],                                                        # 12 points
    ["--ticker", "AAA", "--qmc-scrambles", "8"],                                     # without qmc
    ["--ticker", "AAA", "--offline"],                                                # no cache dir
    ["--ticker", "AAA", "--offline", "--cache-dir", "c", "--prices-csv", "x.csv"],
    [],                                                                              # no asset
])
def test_simulate_rejects_invalid_combinations_before_any_data(extra, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["simulate", *extra, "--report", "never.json", "--no-plot"])
    assert exit_info.value.code == 2
    assert "usage: main.py simulate" in capsys.readouterr().err
    assert not (tmp_path / "never").exists() and not (tmp_path / "c").exists()


def test_simulate_weights_not_summing_to_one_is_an_error(tmp_path):
    _store_cache(tmp_path / "cache")
    with pytest.raises(ValueError, match="sum to 1"):
        main_module.main(["simulate", "--assets", "AAA,BBB", "--correlation-from-history",
                  "--weights", "0.7,0.7", "--offline", "--period", "2y", "--cache-dir", "cache",
                  "--steps", "2", "--n-sims", "20", "--report", "w.json", "--no-plot"])
    assert not (tmp_path / "w").exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".w-")] == []


def test_simulate_multi_asset_offline_from_store_built_cache(tmp_path, capsys):
    snapshots = _store_cache(tmp_path / "cache")
    main_module.main(["simulate", "--assets", "aaa,BBB", "--correlation-from-history",
              "--weights", "0.25,0.75", "--offline", "--period", "2y", "--cache-dir", "cache",
              "--horizon", "0.5", "--steps", "4", "--n-sims", "200", "--seed", "7",
              "--report", "m.json", "--no-plot"])
    out = capsys.readouterr().out
    assert "Modo offline: AAA" in out and "Modo offline: BBB" in out
    report = _report("m")
    assert (report["schema_version"], report["report_kind"], report["model"]) == (
        2, "simulation", "multi_asset_gbm")
    assert report["historical_data"] == {"tickers": ["AAA", "BBB"], "assets": snapshots}
    parameters = report["model_parameters"]["multi_asset_gbm"]
    assert parameters["tickers"] == ["AAA", "BBB"]
    assert parameters["correlation_source"] == "historical_sample"
    assert report["portfolio"]["weights"] == [0.25, 0.75]
    assert report["portfolio"]["weights_source"] == "user_supplied"
    assert report["simulation"] == {"horizon": 0.5, "steps": 4, "n_sims": 200, "seed": 7,
                                    "confidence": 0.95}
    contributions = report["results"]["cvar_contributions"]
    assert math.isclose(contributions["sum_of_contributions"], contributions["cvar"],
                        rel_tol=1e-9, abs_tol=1e-12)
    assert report["run_configuration"]["sources"]["assets"] == "cli"
    assert _files("m") == ["correlation-heatmap.png", "fan-chart.png", "loss-histogram.png",
                           "report.json"]
    for name in ("correlation-heatmap.png", "fan-chart.png", "loss-histogram.png"):
        assert (tmp_path / "m" / name).read_bytes().startswith(PNG)
    # The cache is read-only for --offline: no new entries.
    assert len(list((tmp_path / "cache").iterdir())) == 2


def test_simulate_offline_missing_cache_entry_is_an_error(tmp_path):
    _store_cache(tmp_path / "cache")
    with pytest.raises(FileNotFoundError, match="CCC"):
        main_module.main(["simulate", "--assets", "AAA,CCC", "--correlation-from-history",
                  "--offline", "--period", "2y", "--cache-dir", "cache", "--steps", "2",
                  "--n-sims", "10", "--report", "m.json", "--no-plot"])
    assert not (tmp_path / "m").exists()


@pytest.mark.parametrize("mode,extra", [("none", []), ("antithetic", []),
                                        ("qmc", ["--qmc-scrambles", "4"])])
def test_simulate_single_asset_figures(fixture_csv, tmp_path, mode, extra):
    main_module.main(["simulate", "--ticker", "AAA", "--prices-csv", str(fixture_csv), "--steps", "3",
              "--n-sims", "64", "--variance-reduction", mode, *extra, "--report", "s.json",
              "--no-plot"])
    assert _files("s") == ["convergence.png", "fan-chart.png", "loss-histogram.png",
                           "paths.png", "report.json"]
    for name in ("convergence.png", "fan-chart.png", "loss-histogram.png", "paths.png"):
        assert (tmp_path / "s" / name).read_bytes().startswith(PNG)
    report = _report("s")
    assert report["sampling"]["variance_reduction"] == mode
    assert ("risk_intervals" in report["results"]) == (mode == "none")


def test_simulate_occupied_destination_is_not_overwritten(fixture_csv, tmp_path):
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "keep.txt").write_text("keep", encoding="utf-8")
    (tmp_path / "taken.json").write_text("taken", encoding="utf-8")
    base = ["simulate", "--ticker", "AAA", "--prices-csv", str(fixture_csv), "--steps", "2",
            "--n-sims", "10", "--no-plot"]
    for name in ("busy.json", "taken.json"):
        with pytest.raises(FileExistsError, match="Choose another --report"):
            main_module.main([*base, "--report", name])
        with pytest.raises(SystemExit, match="^Erro:.*already exists"):
            main_module.cli([*base, "--report", name])
    assert _files("busy") == ["keep.txt"]
    assert (tmp_path / "taken.json").read_text(encoding="utf-8") == "taken"
    assert not (tmp_path / "taken").exists()


# -- 4. price --------------------------------------------------------------------

def _bs_reference(spot, strike, maturity, r, q, sigma, kind) -> float:
    """Independent Black-Scholes-Merton with continuous yield (drift r - q)."""
    def cdf(x):
        return 0.5 * math.erfc(-x / math.sqrt(2.0))
    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma ** 2) * maturity) / (
        sigma * math.sqrt(maturity))
    d2 = d1 - sigma * math.sqrt(maturity)
    forward_spot, discounted_strike = spot * math.exp(-q * maturity), strike * math.exp(-r * maturity)
    if kind == "call":
        return forward_spot * cdf(d1) - discounted_strike * cdf(d2)
    return discounted_strike * cdf(-d2) - forward_spot * cdf(-d1)


@pytest.mark.parametrize("extra", [
    ["--vol", "0.2"],                                                  # no spot
    ["--vol", "0.2", "--spot", "100", "--ticker", "AAA"],              # data with --vol
    ["--vol", "0.2", "--spot", "100", "--period", "1y"],
    ["--vol-from-history"],                                            # no ticker
    ["--vol-from-history", "--ticker", "AAA", "--offline"],            # no cache dir
    ["--vol", "0", "--spot", "100"],
    ["--vol", "-0.1", "--spot", "100"],
])
def test_price_rejects_invalid_volatility_and_data_options(extra, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["price", "--kind", "call", "--strike", "100", "--maturity", "1",
                  "--rate", "0.05", *extra, "--report", "p.json"])
    assert exit_info.value.code == 2
    assert not (tmp_path / "p").exists()


@pytest.mark.parametrize("missing", ["--kind", "--strike", "--maturity", "--rate"])
def test_price_requires_option_terms(missing, capsys):
    terms = {"--kind": "put", "--strike": "100", "--maturity": "1", "--rate": "0.01"}
    tokens = [token for key, value in terms.items() if key != missing for token in (key, value)]
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["price", *tokens, "--vol", "0.2", "--spot", "100"])
    assert exit_info.value.code == 2
    assert missing in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["call", "put"])
def test_price_equals_bs_price_with_r_minus_q_and_records_measure(kind, tmp_path, capsys):
    spot, strike, maturity, r, q, sigma = 95.0, 100.0, 0.75, 0.04, 0.025, 0.3
    main_module.main(["price", "--kind", kind, "--strike", repr(strike), "--maturity", repr(maturity),
              "--rate", repr(r), "--dividend-yield", repr(q), "--spot", repr(spot),
              "--vol", repr(sigma), "--report", "p.json"])
    out = capsys.readouterr().out
    assert "volatilidade histórica não é volatilidade implícita" not in out
    report = _report("p")
    price = report["results"]["price"]
    assert price == bs_price(spot, strike, maturity, r, q, sigma, kind)
    assert math.isclose(price, _bs_reference(spot, strike, maturity, r, q, sigma, kind),
                        rel_tol=1e-12)
    # q matters (drift r - q): the q = 0 price differs.
    assert not math.isclose(price, bs_price(spot, strike, maturity, r, 0.0, sigma, kind),
                            rel_tol=1e-6)
    metadata = report["pricing_metadata"]
    assert report["measure"] == metadata["measure"] == "risk_neutral"
    assert (metadata["r"], metadata["q"], metadata["sigma"]) == (r, q, sigma)
    assert metadata["sigma_source"] == "user_supplied"
    assert report["inputs"]["spot_source"] == "user_supplied"
    assert "historical_data" not in report
    assert _files("p") == ["report.json"]


def test_price_from_history_warns_on_stdout(fixture_csv, tmp_path, capsys):
    main_module.main(["price", "--kind", "call", "--strike", "100", "--maturity", "1", "--rate", "0.02",
              "--dividend-yield", "0.01", "--vol-from-history", "--ticker", "AAA",
              "--prices-csv", str(fixture_csv), "--report", "p.json"])
    out = capsys.readouterr().out
    assert out.index("Aviso: --vol-from-history") < out.index("Black-Scholes-Merton")
    assert "medida física P" in out and "medida risco-neutra Q" in out
    report = _report("p")
    metadata = report["pricing_metadata"]
    assert (report["measure"], metadata["r"], metadata["q"]) == ("risk_neutral", 0.02, 0.01)
    assert metadata["sigma_source"] == "historical_proxy"
    prices = pd.read_csv(fixture_csv, index_col="date", parse_dates=True)["close"]
    assert math.isclose(metadata["sigma"], estimate_gbm_params(prices)[1], rel_tol=1e-12)
    assert report["inputs"]["spot"] == float(prices.iloc[-1])
    assert report["inputs"]["spot_source"] == "snapshot_last_close"
    assert report["results"]["price"] == bs_price(float(prices.iloc[-1]), 100.0, 1.0, 0.02,
                                                  0.01, metadata["sigma"], "call")


@pytest.mark.parametrize("kind,true_sigma", [("call", 0.35), ("put", 0.12)])
def test_price_market_price_implied_volatility_recovers_sigma(kind, true_sigma, tmp_path):
    spot, strike, maturity, r, q = 100.0, 105.0, 0.5, 0.03, 0.01
    market = bs_price(spot, strike, maturity, r, q, true_sigma, kind)
    main_module.main(["price", "--kind", kind, "--strike", repr(strike), "--maturity", repr(maturity),
              "--rate", repr(r), "--dividend-yield", repr(q), "--spot", repr(spot),
              "--vol", "0.2", "--market-price", repr(market), "--report", "iv.json"])
    implied = _report("iv")["results"]["implied_volatility"]
    assert implied["market_price"] == market
    # Brent xtol 1e-12; at-the-money-ish vega ~ 20-30, so 1e-8 is generous.
    assert abs(implied["implied_volatility"] - true_sigma) < 1e-8


@pytest.mark.parametrize("kind,strike,market", [
    ("call", "50", "101"),   # above the upper bound S e^{-qT} = 100
    ("call", "50", "52"),    # below the lower bound S - K e^{-rT} = 52.44
    ("call", "100", "4"),    # below the lower bound 100 - 100 e^{-0.05} = 4.88
    ("put", "50", "48"),     # above the upper bound K e^{-rT} = 47.56
    ("put", "150", "40"),    # below the lower bound 150 e^{-0.05} - 100 = 42.69
])
def test_price_market_price_outside_no_arbitrage_is_an_error(kind, strike, market, tmp_path):
    # S = 100, T = 1, r = 0.05, q = 0; strict bounds of implied_volatility.
    tokens = ["price", "--kind", kind, "--strike", strike, "--maturity", "1", "--rate", "0.05",
              "--spot", "100", "--vol", "0.2", "--market-price", market, "--report", "na.json"]
    with pytest.raises(ValueError, match="arbitrage"):
        main_module.main(tokens)
    assert not (tmp_path / "na").exists()
    with pytest.raises(SystemExit, match="^Erro:"):
        main_module.cli(tokens)


def test_price_does_not_depend_on_historical_drift(tmp_path):
    rng = np.random.default_rng(11)
    shocks = rng.normal(0.0, 0.012, 250)
    shocks -= shocks.mean()
    files = {"up": _csv_from_log_returns(tmp_path / "up.csv", 0.0015 + shocks),
             "down": _csv_from_log_returns(tmp_path / "down.csv", -0.0010 + shocks)}
    estimates = {}
    for name, path in files.items():
        prices = pd.read_csv(path, index_col="date", parse_dates=True)["close"]
        estimates[name] = estimate_gbm_params(prices)
        main_module.main(["price", "--kind", "call", "--strike", "100", "--maturity", "1",
                  "--rate", "0.03", "--spot", "100", "--vol-from-history", "--ticker", "AAA",
                  "--prices-csv", str(path), "--report", f"{name}.json"])
    # Drifts differ by 252 * 0.0025 = 0.63 per year; volatilities agree.
    assert estimates["up"][0] - estimates["down"][0] == pytest.approx(0.63, rel=1e-6)
    assert estimates["up"][1] == pytest.approx(estimates["down"][1], rel=1e-10)
    up, down = _report("up"), _report("down")
    assert up["pricing_metadata"]["sigma"] == pytest.approx(down["pricing_metadata"]["sigma"],
                                                            rel=1e-10)
    assert up["results"]["price"] == pytest.approx(down["results"]["price"], rel=1e-10)
    assert up["results"]["greeks"] == pytest.approx(down["results"]["greeks"], rel=1e-9)
    assert "mu" not in up["inputs"] and "mu" not in up["pricing_metadata"]
    assert "mu" not in up["inputs"]["sigma_estimation"]


# -- 5. risk ---------------------------------------------------------------------

def test_risk_of_v1_fixture_prints_risk_and_intervals(saved_v1, tmp_path, capsys):
    before = FIXTURE_V1.read_bytes()
    main_module.main(["risk", str(FIXTURE_V1)])
    out = capsys.readouterr().out
    assert "schema v1, single_asset_gbm" in out
    risk = saved_v1["results"]["risk"]
    assert f"VaR: {risk['var']:.6g}" in out and f"CVaR: {risk['cvar']:.6g}" in out
    assert "IC 95% do estimador Monte Carlo" in out
    for label in ("P(perda):", "VaR:", "CVaR:"):
        assert f"  {label}" in out
    assert FIXTURE_V1.read_bytes() == before
    assert list(tmp_path.iterdir()) == []  # no JSON or figures written


@pytest.mark.parametrize("mode,has_intervals", [("none", True), ("antithetic", False)])
def test_risk_of_v2_prints_risk_and_intervals_or_omission(fixture_csv, tmp_path, capsys,
                                                          mode, has_intervals):
    main_module.main(["simulate", "--ticker", "AAA", "--prices-csv", str(fixture_csv), "--steps", "3",
              "--n-sims", "64", "--variance-reduction", mode, "--report", "s.json", "--no-plot"])
    capsys.readouterr()
    main_module.main(["risk", "s/report.json"])
    out = capsys.readouterr().out
    assert "schema v2, single_asset_gbm" in out
    assert f"Amostragem: {mode}" in out
    assert ("IC 95% do estimador Monte Carlo" in out) is has_intervals
    assert ("Intervalos de risco omitidos" in out) is (not has_intervals)


def test_risk_rejects_tampered_report(saved_v1, tmp_path):
    tampered = json.loads(json.dumps(saved_v1))
    tampered["results"]["risk"]["var"] += 1.0
    (tmp_path / "bad.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        main_module.main(["risk", "bad.json"])
    with pytest.raises(ValueError, match="mismatch"):
        main_module.main(["risk", "bad.json", "--plots", "plots"])
    assert not (tmp_path / "plots").exists()
    with pytest.raises(SystemExit, match="^Erro:.*mismatch"):
        main_module.cli(["risk", "bad.json"])


def test_risk_rejects_tampered_v2_snapshot(fixture_csv, tmp_path):
    main_module.main(["simulate", "--ticker", "AAA", "--prices-csv", str(fixture_csv), "--steps", "2",
              "--n-sims", "16", "--report", "s.json", "--no-plot"])
    report = _report("s")
    report["historical_data"]["observations"][3]["close"] *= 1.01
    (tmp_path / "bad.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        main_module.main(["risk", "bad.json"])


def test_risk_refuses_non_simulation_report(saved_v1, tmp_path):
    write_report(run_calibration(saved_v1["historical_data"]), tmp_path / "cal.json")
    with pytest.raises(ValueError, match="'calibration' report"):
        main_module.main(["risk", "cal.json"])


@pytest.mark.parametrize("existing", ["dir", "file"])
def test_risk_plots_into_existing_path_is_an_error(existing, tmp_path):
    target = tmp_path / "plots"
    if existing == "dir":
        target.mkdir()
    else:
        target.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError, match="--plots"):
        main_module.main(["risk", str(FIXTURE_V1), "--plots", "plots"])
    if existing == "dir":
        assert list(target.iterdir()) == []
    else:
        assert target.read_text(encoding="utf-8") == "x"


def test_risk_v1_plots_new_directory(tmp_path):
    main_module.main(["risk", str(FIXTURE_V1), "--plots", "plots"])
    assert _files("plots") == ["fan-chart.png", "loss-histogram.png"]


def test_risk_multi_asset_prints_contributions(tmp_path, capsys):
    _store_cache(tmp_path / "cache")
    main_module.main(["simulate", "--assets", "AAA,BBB", "--correlation-from-history",
              "--offline", "--period", "2y", "--cache-dir", "cache", "--steps", "2",
              "--n-sims", "100", "--report", "m.json", "--no-plot"])
    capsys.readouterr()
    main_module.main(["risk", "m/report.json"])
    out = capsys.readouterr().out
    contributions = _report("m")["results"]["cvar_contributions"]
    assert "schema v2, multi_asset_gbm" in out
    assert "Contribuições ao CVaR" in out
    for ticker, value in zip(contributions["tickers"], contributions["contributions"]):
        assert f"  {ticker}: {value:.6g}" in out
    assert f"Soma: {contributions['sum_of_contributions']:.6g}" in out
    assert "IC 95% do estimador Monte Carlo" in out


# -- 6. calibrate and diagnose -----------------------------------------------------

def test_calibrate_writes_replayable_v2(fixture_csv, tmp_path, capsys):
    main_module.main(["calibrate", "--ticker", "AAA", "--prices-csv", str(fixture_csv), "--level",
              "0.9", "--seed", "5", "--report", "cal.json"])
    out = capsys.readouterr().out
    assert "Calibração GBM" in out and "IC 90%" in out
    report = _report("cal")
    assert (report["schema_version"], report["report_kind"], report["measure"]) == (
        2, "calibration", "physical")
    assert report["configuration"] == {"level": 0.9, "seed": 5}
    assert report["run_configuration"]["sources"]["level"] == "cli"
    assert _files("cal") == ["report.json"]
    main_module.main(["replay", "cal/report.json", "--report", "again.json"])
    assert (tmp_path / "again" / "report.json").read_bytes() == \
        (tmp_path / "cal" / "report.json").read_bytes()


@pytest.mark.parametrize("holm", [False, True])
def test_diagnose_writes_replayable_v2_with_holm_recorded(fixture_csv, tmp_path, capsys, holm):
    main_module.main(["diagnose", "--ticker", "AAA", "--prices-csv", str(fixture_csv),
              *(["--holm"] if holm else []), "--report", "d.json"])
    out = capsys.readouterr().out
    assert ("p-valor Holm" in out) is holm
    report = _report("d")
    assert (report["schema_version"], report["report_kind"]) == (2, "diagnostics")
    assert report["configuration"]["holm"] is holm
    assert report["run_configuration"]["sources"]["holm"] == ("cli" if holm else "default")
    holm_values = report["results"]["gbm_diagnostics"]["multiple_testing"].get("holm")
    assert bool(holm_values) is holm
    main_module.main(["replay", "d/report.json", "--report", "again.json"])
    assert (tmp_path / "again" / "report.json").read_bytes() == \
        (tmp_path / "d" / "report.json").read_bytes()


@pytest.mark.parametrize("name", ["calibrate", "diagnose"])
def test_calibrate_and_diagnose_require_ticker(name):
    with pytest.raises(SystemExit) as exit_info:
        main_module.main([name, "--prices-csv", "x.csv"])
    assert exit_info.value.code == 2


# -- 7. replay subcommand: byte-identical for every kind ---------------------------

def _make_source(kind: str, tmp_path: Path, csv: Path) -> tuple[Path, list[str]]:
    """Create one saved report of ``kind``; return its path and expected files."""
    sim = ["--steps", "3", "--n-sims", "64", "--no-plot"]
    figures = ["convergence.png", "fan-chart.png", "loss-histogram.png", "paths.png"]
    if kind == "v1":
        return FIXTURE_V1, figures
    if kind in ("none", "antithetic", "qmc"):
        extra = ["--qmc-scrambles", "4"] if kind == "qmc" else []
        main_module.main(["simulate", "--ticker", "AAA", "--prices-csv", str(csv), *sim,
                  "--variance-reduction", kind, *extra, "--report", "src.json"])
    elif kind == "multi":
        _store_cache(tmp_path / "cache")
        main_module.main(["simulate", "--assets", "AAA,BBB", "--correlation-from-history",
                  "--offline", "--period", "2y", "--cache-dir", "cache", *sim,
                  "--report", "src.json"])
        figures = ["correlation-heatmap.png", "fan-chart.png", "loss-histogram.png"]
    elif kind == "price_user":
        main_module.main(["price", "--kind", "call", "--strike", "100", "--maturity", "1", "--rate",
                  "0.03", "--spot", "101", "--vol", "0.25", "--market-price", "12",
                  "--report", "src.json"])
        figures = []
    elif kind == "price_history":
        main_module.main(["price", "--kind", "put", "--strike", "100", "--maturity", "0.5", "--rate",
                  "0.03", "--dividend-yield", "0.01", "--vol-from-history", "--ticker", "AAA",
                  "--prices-csv", str(csv), "--report", "src.json"])
        figures = []
    elif kind == "calibration":
        main_module.main(["calibrate", "--ticker", "AAA", "--prices-csv", str(csv),
                  "--report", "src.json"])
        figures = []
    elif kind == "diagnostics":
        main_module.main(["diagnose", "--ticker", "AAA", "--prices-csv", str(csv), "--holm",
                  "--report", "src.json"])
        figures = []
    else:  # pragma: no cover
        raise AssertionError(kind)
    return tmp_path / "src" / "report.json", figures


@pytest.mark.parametrize("kind", ["v1", "none", "antithetic", "qmc", "multi", "price_user",
                                  "price_history", "calibration", "diagnostics"])
def test_replay_subcommand_reproduces_every_kind(kind, fixture_csv, tmp_path,
                                                            capsys):
    source, figures = _make_source(kind, tmp_path, fixture_csv)
    before = source.read_bytes()
    capsys.readouterr()
    main_module.main(["replay", str(source), "--report", "out.json", "--no-plot"])
    assert "Replay offline de" in capsys.readouterr().out
    replayed = tmp_path / "out" / "report.json"
    if kind == "v1":
        # Frozen fixture written elsewhere: compare the JSON without ``environment``.
        assert _without_environment(json.loads(replayed.read_text(encoding="utf-8"))) == \
            _without_environment(json.loads(before))
    else:
        # Source generated in this same test run (same environment): bytes.
        assert replayed.read_bytes() == before
    assert source.read_bytes() == before
    assert _files("out") == sorted(["report.json", *figures])
    with pytest.raises(FileExistsError):
        main_module.main(["replay", str(source), "--report", "out.json", "--no-plot"])


def test_replay_subcommand_rejects_tampered_v2(fixture_csv, tmp_path):
    source, _ = _make_source("calibration", tmp_path, fixture_csv)
    report = json.loads(source.read_text(encoding="utf-8"))
    report["parameters"]["sigma"] *= 1.001
    (tmp_path / "bad.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        main_module.main(["replay", "bad.json", "--report", "out.json"])
    assert not (tmp_path / "out").exists()



# ============================================================================
# Regressions of the independent E9.1 review (P3-1, P3-2, P3-4, P3-5, P3-7).
# ============================================================================

from gbm_cli import output  # noqa: E402

SA_TICKERS = ["PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "ABEV3.SA", "BBAS3.SA"]


def _alternating_csv(path: Path, count: int = 61) -> Path:
    """Closes alternating 100/101: constant squared log returns (undefined p-values)."""
    dates = pd.bdate_range("2025-01-02", periods=count)
    rows = "".join(f"{date.date().isoformat()},{100.0 if i % 2 == 0 else 101.0}\n"
                   for i, date in enumerate(dates))
    path.write_text("date,close\n" + rows, encoding="utf-8")
    return path


@pytest.mark.parametrize("holm", [False, True])
def test_p3_1_diagnose_prints_undefined_pvalues(tmp_path, capsys, holm):
    csv = _alternating_csv(tmp_path / "alt.csv")
    main_module.main(["diagnose", "--ticker", "ALT", "--prices-csv", str(csv),
                      "--report", "d.json", *(["--holm"] if holm else [])])
    out = capsys.readouterr().out
    tests = _report("d")["results"]["gbm_diagnostics"]["tests"]
    undefined = [test["name"] for test in tests if test["pvalue"] is None]
    assert undefined  # the scenario of the finding: constant squared returns
    for name in undefined:
        line = next(line for line in out.splitlines() if line.startswith(f"  {name}:"))
        assert line == f"  {name}: indefinido" + (" | indefinido" if holm else "")
    main_module.main(["replay", "d/report.json", "--report", "r.json"])
    assert (tmp_path / "r" / "report.json").read_bytes() == \
        (tmp_path / "d" / "report.json").read_bytes()


def test_p3_2_multi_asset_single_path_summary_risk_and_plots(tmp_path, capsys):
    _store_cache(tmp_path / "cache")
    main_module.main(["simulate", "--assets", "AAA,BBB", "--correlation-from-history",
                      "--offline", "--period", "2y", "--cache-dir", "cache", "--steps", "2",
                      "--n-sims", "1", "--report", "one.json", "--no-plot"])
    rows = _report("one")["results"]["terminal_mean_by_asset"]
    assert all(row["standard_error"] is None for row in rows)
    out = capsys.readouterr().out
    for row in rows:
        assert f"  {row['ticker']}: {row['estimate']:.6g} vs {row['theoretical']:.6g} " \
               "(EP indefinido)" in out
    main_module.main(["risk", "one/report.json", "--plots", "plots"])
    assert "(EP indefinido)" in capsys.readouterr().out
    assert _files("plots") == ["correlation-heatmap.png", "fan-chart.png",
                               "loss-histogram.png"]


def test_p3_2_formatters_accept_undefined_estimates():
    """Every optional SE/interval field that a report may hold as null."""
    intervals = {"level": 0.95, "prob_loss": {"estimate": None, "lower": None, "upper": None},
                 "var": {"estimate": 1.0, "lower": None, "upper": None, "note": "few"},
                 "cvar": {"estimate": 2.0, "lower": None, "upper": None}}
    lines = output.interval_lines(intervals, scope="s", unit_note="u")
    assert lines[1] == "  P(perda): indefinido indefinido"
    calibration = {
        "parameters": {"n_returns": 3, "trading_days_per_year": 252, "mu": 0.1, "sigma": 0.2},
        "historical_data": {"ticker": "AAA"}, "configuration": {"level": 0.95},
        "results": {"drift_standard_error": {"method": "m", "interval": [None, None],
                                             "se_mu": None},
                    "sigma_chi2_interval": {"method": "c", "interval": None},
                    "sigma_block_bootstrap_interval": {"method": "b",
                                                       "interval": [0.1, None]}}}
    text = output.calibration_summary(calibration)
    assert "IC 95% de mu (m): indefinido (EP indefinido)" in text
    assert "IC 95% de sigma (c): indefinido" in text
    assert "IC 95% de sigma (b): indefinido" in text


def _v2_source(saved_v1, tmp_path, sensitivity=None) -> Path:
    config = SimulationConfig(**{**saved_v1["simulation"], "n_sims": 32})
    report, _ = run_simulation(saved_v1["historical_data"], config, None, sensitivity,
                               schema_version=2, sampling=SamplingConfig("none"))
    write_report(report, tmp_path / "v2.json")
    return tmp_path / "v2.json"


@pytest.mark.parametrize("extra", [
    ["--calibration-sensitivity"],
    ["--out-of-sample", "--calibration-observations", "30"],
])
def test_p3_4_flat_replay_of_v2_refuses_overrides(saved_v1, tmp_path, capsys, extra):
    _v2_source(saved_v1, tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["--replay", "v2.json", "--no-plot", "--report", "x.json", *extra])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "run_configuration" in err and "main.py simulate" in err
    assert not (tmp_path / "x").exists()


def test_p3_4_flat_replay_of_v2_refuses_removing_saved_sensitivity(saved_v1, tmp_path, capsys):
    source = _v2_source(saved_v1, tmp_path, {"mu_delta": 0.02, "sigma_relative_delta": 0.2,
                                             "scenario_levels": 3})
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["--replay", "v2.json", "--no-calibration-sensitivity", "--no-plot",
                          "--report", "x.json"])
    assert exit_info.value.code == 2
    assert "main.py simulate" in capsys.readouterr().err
    main_module.main(["--replay", "v2.json", "--no-plot", "--report", "same.json"])
    assert (tmp_path / "same" / "report.json").read_bytes() == source.read_bytes()


def test_p3_4_flat_replay_of_v1_still_accepts_overrides(tmp_path):
    main_module.main(["--replay", str(FIXTURE_V1), "--calibration-sensitivity",
                      "--scenario-levels", "3", "--no-plot", "--report", "v1.json"])
    replayed = _report("v1")
    assert replayed["schema_version"] == 1
    assert len(replayed["calibration_sensitivity"]["scenarios"]) == 9


def _title_inside_figure(figure) -> bool:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    box = figure.axes[0].title.get_window_extent(canvas.get_renderer())
    width, height = canvas.get_width_height()
    return box.x0 >= 0 and box.x1 <= width and box.y0 >= 0 and box.y1 <= height


def test_p3_5_multi_asset_titles_fit_with_many_tickers(tmp_path):
    rng = np.random.default_rng(5)
    common = rng.normal(0.0, 0.01, 80)
    assets = {ticker: _synthetic_snapshot(ticker, common + rng.normal(0, 0.01, 80))
              for ticker in SA_TICKERS}
    report, _, values = run_multi_asset_simulation(
        {"tickers": SA_TICKERS, "assets": assets}, SimulationConfig(1.0, 3, 1000, 1, 0.95))
    import matplotlib.pyplot as plt
    for name, build in output.multi_asset_figure_jobs(report, values)[:2]:
        figure = build(tmp_path / name)
        try:
            title = figure.axes[0].get_title()
            assert "PETR4.SA, VALE3.SA, ITUB4.SA +3" in title and "BBAS3.SA" not in title
            assert _title_inside_figure(figure), (name, title)
        finally:
            plt.close(figure)


def test_p3_5_ticker_label_abbreviates_after_three():
    assert output.ticker_label(["A", "B"]) == "A, B"
    assert output.ticker_label(["A", "B", "C"]) == "A, B, C"
    assert output.ticker_label(["A", "B", "C", "D", "E"]) == "A, B, C +2"


def test_p3_7_cli_package_is_gbm_cli_not_app():
    import gbm_cli
    from gbm_cli import commands

    assert Path(gbm_cli.__file__).resolve().parent == ROOT / "src" / "gbm_cli"
    assert not (ROOT / "src" / "app").exists()
    assert commands.run is not None
    source = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "from gbm_cli" in source and "from app" not in source
