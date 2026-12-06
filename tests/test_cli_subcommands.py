"""E9.1: subcommands of main.py, --config precedence and flat --replay of v2 (offline).

Every test runs without network: providers are monkeypatched to raise and
``socket`` creation is blocked. Data come from local CSV files, the snapshot
cache and the frozen v1 fixture.
"""

from __future__ import annotations

import json
from pathlib import Path
import socket
import types

import pytest

import main as app
from app import config as run_config
from app import sources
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
    for module in (app, sources):
        monkeypatch.setattr(module, "download_prices", _refuse)
    monkeypatch.setattr(sources, "download_prices_multi", _refuse)
    monkeypatch.setattr(app, "download_company", _refuse)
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
        app.main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "--replay" in out and "--config" not in out


@pytest.mark.parametrize("name", ["simulate", "price", "risk", "calibrate", "diagnose", "replay"])
def test_each_subcommand_has_help_with_config(name, capsys):
    with pytest.raises(SystemExit) as exit_info:
        app.main([name, "--help"])
    assert exit_info.value.code == 0
    assert "--config RUN.TOML" in capsys.readouterr().out


def test_simulate_help_records_pending_models_and_control(capsys):
    with pytest.raises(SystemExit):
        app.main(["simulate", "--help"])
    out = capsys.readouterr().out
    assert "merton, kou, heston and garch-t" in out
    assert "control variate is" in out and "not a sampling mode" in out


def test_unknown_model_rejected_by_choices():
    with pytest.raises(SystemExit) as exit_info:
        app.main(["simulate", "--ticker", "AAA", "--model", "heston"])
    assert exit_info.value.code == 2


# -- simulate, risk, replay ---------------------------------------------------

def test_simulate_qmc_publishes_v2_figures_and_replays_identically(saved_v1, tmp_path):
    csv = _csv(tmp_path / "a.csv", saved_v1["historical_data"]["observations"])
    app.main(["simulate", "--ticker", "AAA", "--prices-csv", str(csv), "--steps", "4",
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
    app.main(["replay", "s/report.json", "--report", "r.json", "--no-plot"])
    assert (tmp_path / "r" / "report.json").read_bytes() == (tmp_path / "s" / "report.json").read_bytes()
    app.main(["risk", "s/report.json", "--plots", "plots"])
    assert sorted(path.name for path in (tmp_path / "plots").iterdir()) == [
        "fan-chart.png", "loss-histogram.png"]
    with pytest.raises(FileExistsError):
        app.main(["risk", "s/report.json", "--plots", "plots"])


def test_replay_subcommand_of_v1_fixture_matches(saved_v1, tmp_path):
    app.main(["replay", str(FIXTURE_V1), "--report", "v1.json", "--no-plot"])
    assert _without_environment(_report("v1")) == _without_environment(saved_v1)


def test_multi_asset_requires_explicit_correlation(saved_v1, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        app.main(["simulate", "--assets", "AAA,BBB", "--offline", "--cache-dir", "c"])
    assert exit_info.value.code == 2
    for extra in (["--prices-csv", "x.csv"], ["--variance-reduction", "antithetic"]):
        with pytest.raises(SystemExit):
            app.main(["simulate", "--assets", "AAA,BBB", "--correlation-from-history", *extra])


def test_multi_asset_offline_from_cache_with_risk_plots(saved_v1, tmp_path):
    observations = saved_v1["historical_data"]["observations"]
    for ticker, scale, shift in (("AAA", 1.0, 0), ("BBB", 0.5, 1)):
        csv = _csv(tmp_path / f"{ticker}.csv", observations, scale, shift)
        app.main(["calibrate", "--ticker", ticker, "--prices-csv", str(csv),
                  "--cache-dir", "cache", "--report", f"cal-{ticker}.json"])
    app.main(["simulate", "--assets", "AAA,BBB", "--correlation-from-history",
              "--weights", "0.6,0.4", "--offline", "--period", "full_file",
              "--cache-dir", "cache", "--steps", "3", "--n-sims", "100",
              "--report", "m.json", "--no-plot"])
    report = _report("m")
    assert report["model"] == "multi_asset_gbm"
    assert report["portfolio"]["weights"] == [0.6, 0.4]
    for name in ("fan-chart.png", "loss-histogram.png", "correlation-heatmap.png"):
        assert (tmp_path / "m" / name).read_bytes().startswith(PNG)
    app.main(["risk", "m/report.json", "--plots", "mp"])
    assert (tmp_path / "mp" / "correlation-heatmap.png").is_file()
    assert not (tmp_path / "mp" / "report.json").exists()


# -- flat --replay of schema v2 (P2-1) ------------------------------------------

def test_flat_replay_of_v2_keeps_sampling(saved_v1, tmp_path):
    config = SimulationConfig(**{**saved_v1["simulation"], "n_sims": 64})
    report, _ = run_simulation(saved_v1["historical_data"], config, schema_version=2,
                               sampling=SamplingConfig("antithetic"))
    write_report(report, tmp_path / "source.json")
    app.main(["--replay", "source.json", "--no-calibration-sensitivity", "--no-plot",
              "--report", "flat.json"])
    replayed = _report("flat")
    assert replayed["schema_version"] == 2
    assert replayed["sampling"] == report["sampling"]
    assert replayed["results"] == report["results"]
    assert (tmp_path / "flat" / "convergence.png").read_bytes().startswith(PNG)


def test_flat_replay_refuses_other_v2_kinds(saved_v1, tmp_path):
    write_report(run_calibration(saved_v1["historical_data"]), tmp_path / "cal.json")
    with pytest.raises(ValueError, match="main.py replay"):
        app.main(["--replay", "cal.json", "--no-plot", "--report", "x.json"])
    assert not (tmp_path / "x").exists()


# -- price ----------------------------------------------------------------------

@pytest.mark.parametrize("extra", [[], ["--vol", "0.2", "--vol-from-history"],
                                   ["--vol", "0.2"]])
def test_price_volatility_source_rules(extra):
    with pytest.raises(SystemExit) as exit_info:
        app.main(["price", "--kind", "call", "--strike", "100", "--maturity", "1",
                  "--rate", "0.05", *extra])
    assert exit_info.value.code == 2


def test_price_from_history_warns_and_records_measure(saved_v1, tmp_path, capsys):
    csv = _csv(tmp_path / "a.csv", saved_v1["historical_data"]["observations"])
    app.main(["price", "--kind", "put", "--strike", "100", "--maturity", "0.5",
              "--rate", "0.03", "--vol-from-history", "--ticker", "AAA",
              "--prices-csv", str(csv), "--report", "p.json"])
    out = capsys.readouterr().out
    assert "volatilidade histórica não é volatilidade implícita" in out
    assert "historical_proxy" in out
    report = _report("p")
    assert report["measure"] == "risk_neutral"
    assert report["pricing_metadata"]["sigma_source"] == "historical_proxy"


# -- --config --------------------------------------------------------------------

def test_config_precedence_cli_file_default(saved_v1, tmp_path):
    csv = _csv(tmp_path / "a.csv", saved_v1["historical_data"]["observations"])
    (tmp_path / "run.toml").write_text(
        f'[simulate]\nticker = "AAA"\nprices_csv = "{csv.name}"\nsteps = 3\n'
        'n_sims = 512\nno_plot = true\n[price]\nkind = "call"\n', encoding="utf-8")
    app.main(["simulate", "--config", "run.toml", "--n-sims", "32", "--report", "c.json"])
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
        app.main(["simulate", "--config", "bad.toml"])
    assert exit_info.value.code == 2


def test_config_on_python_310_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(run_config, "sys", types.SimpleNamespace(version_info=(3, 10, 14)))
    with pytest.raises(ValueError, match=r"Python 3\.11\+.*tomli is not used"):
        run_config.load_toml(tmp_path / "missing.toml")
