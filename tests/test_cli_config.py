"""E9.1 ``--config run.toml``: precedence, provenance, validation and Python 3.10.

Offline like ``test_cli_subcommands.py``: providers raise, sockets are
blocked, data come from a local CSV (the frozen v1 fixture's closes) or a
snapshot cache; every destination is under ``tmp_path``.
"""

from __future__ import annotations

import builtins
import hashlib
import json
from pathlib import Path
import socket
import sys
import types

import pytest

import main as main_module
from gbm_cli import config as run_config
from gbm_cli import sources
from gbm_cli.commands import build_parser as build_subcommand_parser

FIXTURE_V1 = Path(__file__).resolve().parent / "fixtures" / "report_v1_synthetic.json"

#: Tests that parse a real TOML file need ``tomllib`` (Python 3.11+). On 3.10
#: ``--config`` is refused by design; that path is covered by the simulated
#: 3.10 tests at the end of this file, which run on every version.
requires_tomllib = pytest.mark.skipif(sys.version_info < (3, 11),
                                      reason="--config needs tomllib (Python 3.11+)")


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


@pytest.fixture
def csv(tmp_path) -> Path:
    observations = json.loads(FIXTURE_V1.read_text(encoding="utf-8"))["historical_data"][
        "observations"]
    path = tmp_path / "prices.csv"
    path.write_text("date,close\n" + "".join(f"{row['date']},{row['close']!r}\n"
                                             for row in observations), encoding="utf-8")
    return path


def _report(name: str) -> dict:
    return json.loads((Path(name) / "report.json").read_text(encoding="utf-8"))


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _option_names(subcommand: str) -> set[str]:
    _, subparsers = build_subcommand_parser()
    return set(run_config.option_actions(subparsers[subcommand]))


# -- precedence and provenance ----------------------------------------------------

@requires_tomllib
def test_precedence_cli_over_file_over_default_and_sources(csv, tmp_path):
    _write(tmp_path / "run.toml",
                    '[simulate]\nticker = "aaa"\nprices_csv = "prices.csv"\nsteps = 3\n'
                    'n_sims = 512\nseed = 7\nhorizon = 0.25\nno_plot = true\n'
                    '[price]\nkind = "call"\n[diagnose]\nholm = true\n')
    main_module.main(["simulate", "--config", "run.toml", "--n-sims", "32", "--seed", "42",
              "--report", "c.json"])
    report = _report("c")
    # CLI beats file (n_sims, and seed even though 42 equals the default); file
    # beats default (steps, horizon); untouched options keep their default.
    assert report["simulation"] == {"horizon": 0.25, "steps": 3, "n_sims": 32, "seed": 42,
                                    "confidence": 0.95}
    assert report["historical_data"]["ticker"] == "AAA"  # converted by normalize_ticker
    assert report["historical_data"]["requested_period"] == "full_file"
    assert report["sampling"]["variance_reduction"] == "none"
    provenance = report["run_configuration"]
    assert provenance["config_file"] == "run.toml"
    sources_of = provenance["sources"]
    assert set(sources_of) == _option_names("simulate")
    assert {name for name, where in sources_of.items() if where == "cli"} == {
        "n_sims", "seed", "report"}
    assert {name for name, where in sources_of.items() if where == "file"} == {
        "ticker", "prices_csv", "steps", "horizon", "no_plot"}
    assert all(sources_of[name] == "default" for name in
               ("confidence", "variance_reduction", "qmc_scrambles", "model", "period",
                "offline", "cache_dir", "assets", "weights", "correlation_from_history"))


def test_without_config_every_source_is_cli_or_default(csv):
    main_module.main(["simulate", "--ticker", "AAA", "--prices-csv", str(csv), "--steps", "2",
              "--n-sims", "8", "--report", "n.json", "--no-plot"])
    provenance = _report("n")["run_configuration"]
    assert provenance["config_file"] is None and provenance["config_sha256"] is None
    assert set(provenance["sources"].values()) == {"cli", "default"}
    assert {k for k, v in provenance["sources"].items() if v == "cli"} == {
        "ticker", "prices_csv", "steps", "n_sims", "report", "no_plot"}


@requires_tomllib
def test_config_sha256_is_the_sha256_of_the_file_bytes(csv, tmp_path):
    # Comments and non-ASCII text are part of the hashed bytes.
    raw = ('# configuração de teste\n[simulate]\nticker = "AAA"\n'
           'prices_csv = "prices.csv"\nsteps = 2\nn_sims = 8\nno_plot = true\n').encode()
    (tmp_path / "hash.toml").write_bytes(raw)
    main_module.main(["simulate", "--config", "hash.toml", "--report", "h.json"])
    provenance = _report("h")["run_configuration"]
    assert provenance["config_sha256"] == hashlib.sha256(raw).hexdigest()
    assert run_config.load_toml(tmp_path / "hash.toml")[1] == hashlib.sha256(raw).hexdigest()


@requires_tomllib
def test_config_file_and_values_are_recorded_for_price(tmp_path):
    _write(tmp_path / "p.toml", '[price]\nkind = "put"\nstrike = 100\nmaturity = 0.5\n'
                                'rate = 0.02\ndividend_yield = 0.01\nspot = 95\nvol = 0.3\n')
    main_module.main(["price", "--config", "p.toml", "--strike", "110", "--report", "p.json"])
    report = _report("p")
    assert report["inputs"]["strike"] == 110.0           # CLI
    assert report["inputs"]["spot"] == 95.0              # file (integer TOML -> float)
    assert report["pricing_metadata"]["q"] == 0.01
    sources_of = report["run_configuration"]["sources"]
    assert (sources_of["strike"], sources_of["spot"], sources_of["market_price"]) == (
        "cli", "file", "default")
    assert set(sources_of) == _option_names("price")


@requires_tomllib
def test_config_relative_paths_resolve_against_working_directory(csv, tmp_path):
    sub = tmp_path / "configs"
    sub.mkdir()
    _write(sub / "run.toml", '[calibrate]\nticker = "AAA"\nprices_csv = "prices.csv"\n'
                             'level = 0.9\n')
    main_module.main(["calibrate", "--config", "configs/run.toml", "--report", "cal.json"])
    report = _report("cal")
    assert report["configuration"]["level"] == 0.9
    assert report["run_configuration"]["config_file"] == "configs/run.toml"


@requires_tomllib
def test_config_arrays_for_assets_and_weights(tmp_path):
    import numpy as np
    import pandas as pd

    from calibration.cache import SnapshotCache
    from simulation.report import historical_snapshot

    rng = np.random.default_rng(3)
    for ticker, s0 in (("AAA", 100.0), ("BBB", 30.0)):
        closes = s0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 60)))
        snapshot = historical_snapshot(
            pd.Series(closes, index=pd.bdate_range("2025-01-02", periods=60)), ticker=ticker,
            period="1y", retrieved_at="2026-01-02T00:00:00+00:00")
        SnapshotCache(tmp_path / "cache").store(snapshot)
    _write(tmp_path / "m.toml",
           '[simulate]\nassets = ["AAA", "BBB"]\nweights = [0.4, 0.6]\n'
           'correlation_from_history = true\noffline = true\ncache_dir = "cache"\n'
           'period = "1y"\nsteps = 2\nn_sims = 50\nno_plot = true\n')
    main_module.main(["simulate", "--config", "m.toml", "--report", "m.json"])
    report = _report("m")
    assert report["model_parameters"]["multi_asset_gbm"]["tickers"] == ["AAA", "BBB"]
    assert report["portfolio"]["weights"] == [0.4, 0.6]
    sources_of = report["run_configuration"]["sources"]
    assert all(sources_of[name] == "file" for name in
               ("assets", "weights", "correlation_from_history", "offline", "cache_dir"))


# -- booleans ----------------------------------------------------------------------

@requires_tomllib
@pytest.mark.parametrize("holm", [True, False])
def test_toml_boolean_sets_flag(csv, tmp_path, holm):
    _write(tmp_path / "d.toml", f'[diagnose]\nticker = "AAA"\nprices_csv = "prices.csv"\n'
                                f'holm = {str(holm).lower()}\n')
    main_module.main(["diagnose", "--config", "d.toml", "--report", "d.json"])
    report = _report("d")
    assert report["configuration"]["holm"] is holm
    assert report["run_configuration"]["sources"]["holm"] == "file"


@requires_tomllib
def test_cli_flag_overrides_false_boolean_in_file(csv, tmp_path):
    _write(tmp_path / "d.toml", '[diagnose]\nticker = "AAA"\nprices_csv = "prices.csv"\n'
                                'holm = false\n')
    main_module.main(["diagnose", "--config", "d.toml", "--holm", "--report", "d.json"])
    report = _report("d")
    assert report["configuration"]["holm"] is True
    assert report["run_configuration"]["sources"]["holm"] == "cli"


@requires_tomllib
@pytest.mark.parametrize("value", ['"true"', "1", "0", '"yes"'])
def test_flag_requires_toml_boolean(tmp_path, value, capsys):
    _write(tmp_path / "b.toml", f"[diagnose]\nholm = {value}\n")
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["diagnose", "--config", "b.toml"])
    assert exit_info.value.code == 2
    assert "must be a boolean" in capsys.readouterr().err


@requires_tomllib
@pytest.mark.parametrize("content", ['[simulate]\nsteps = true\n',
                                     '[simulate]\nhorizon = false\n'])
def test_valued_option_rejects_boolean(tmp_path, content, capsys):
    _write(tmp_path / "b.toml", content)
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["simulate", "--config", "b.toml"])
    assert exit_info.value.code == 2
    assert "must not be a boolean" in capsys.readouterr().err


# -- invalid files -------------------------------------------------------------------

@requires_tomllib
@pytest.mark.parametrize("content,message", [
    ('[simulate]\nbogus = 1\n', "unknown keys ['bogus']"),
    ('[simulate]\nn-sims = 10\n', "unknown keys ['n-sims']"),
    ('[simulate]\nconfig = "other.toml"\n', "unknown keys ['config']"),
    ('[simulate]\nhelp = true\n', "unknown keys ['help']"),
    ('[simulate]\nholm = true\n', "unknown keys ['holm']"),          # key of another table
    ('[simulation]\nsteps = 3\n', "unknown top-level keys ['simulation']"),
    ('[simulate]\nsteps = 3\n[other]\nx = 1\n', "unknown top-level keys ['other']"),
    ('steps = 3\n[simulate]\n', "unknown top-level keys ['steps']"),
    ('[price]\nkind = "call"\n', "no [simulate] table"),
    ('[simulate]\nn_sims = 1.5\n', "n_sims"),
    ('[simulate]\nn_sims = "many"\n', "n_sims"),
    ('[simulate]\nsteps = 0\n', "steps"),
    ('[simulate]\nhorizon = "nan"\n', "horizon"),
    ('[simulate]\nconfidence = 1.0\n', "confidence"),
    ('[simulate]\nmodel = "heston"\n', "invalid choice"),
    ('[simulate]\nvariance_reduction = "control"\n', "invalid choice"),
    ('[simulate]\nweights = []\n', "non-empty array"),
    ('[simulate]\nassets = [["AAA"], "BBB"]\n', "non-empty array"),
    ('[simulate]\nsteps = [3]\n', "string or a number"),
    ('[simulate]\nsteps = {a = 1}\n', "string or a number"),
    ('[simulate]\nsteps = 3\nsteps = 4\n', "not valid TOML"),
    ('[simulate\n', "not valid TOML"),
])
def test_invalid_config_is_a_usage_error(tmp_path, content, message, capsys):
    _write(tmp_path / "bad.toml", content)
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["simulate", "--config", "bad.toml", "--report", "never.json"])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "usage: main.py simulate" in err and message in err
    assert not (tmp_path / "never").exists()


@requires_tomllib
def test_config_not_utf8_is_a_usage_error(tmp_path, capsys):
    (tmp_path / "latin.toml").write_bytes('[simulate]\nticker = "AÇÃO"\n'.encode("latin-1"))
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["simulate", "--config", "latin.toml"])
    assert exit_info.value.code == 2
    assert "not UTF-8" in capsys.readouterr().err


@requires_tomllib
def test_missing_config_file_is_an_operational_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        main_module.main(["simulate", "--config", "absent.toml"])
    with pytest.raises(SystemExit, match="^Erro:"):
        main_module.cli(["simulate", "--config", "absent.toml"])


@requires_tomllib
def test_invalid_file_value_is_rejected_even_when_cli_overrides_it(tmp_path, capsys):
    """The file is validated as a whole; a CLI value does not hide a bad entry."""
    _write(tmp_path / "bad.toml", '[simulate]\nn_sims = -5\n')
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["simulate", "--config", "bad.toml", "--n-sims", "10"])
    assert exit_info.value.code == 2
    assert "n_sims" in capsys.readouterr().err


# -- Python 3.10 ---------------------------------------------------------------------

def _simulate_python_310(monkeypatch):
    monkeypatch.setattr(run_config, "sys", types.SimpleNamespace(version_info=(3, 10, 14)))
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "tomli" or name.startswith("tomli."):
            raise AssertionError("tomli must not be imported")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.delitem(sys.modules, "tomli", raising=False)


def test_python_310_config_is_a_clear_usage_error_without_tomli(monkeypatch, tmp_path,
                                                                 capsys):
    _write(tmp_path / "run.toml", '[simulate]\nsteps = 3\n')
    _simulate_python_310(monkeypatch)
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["simulate", "--config", "run.toml", "--report", "never.json"])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "requires Python 3.11+" in err and "this is Python 3.10" in err
    assert "tomli is not used" in err
    assert "tomli" not in sys.modules
    assert not (tmp_path / "never").exists()


def test_python_310_refuses_before_reading_the_file(monkeypatch, tmp_path):
    _simulate_python_310(monkeypatch)
    # A missing file still gives the version error (the file is never opened).
    with pytest.raises(ValueError, match=r"Python 3\.11\+.*Python 3\.10"):
        run_config.load_toml(tmp_path / "absent.toml")
    assert "tomli" not in sys.modules


def test_python_310_without_config_still_runs(monkeypatch, csv):
    _simulate_python_310(monkeypatch)
    main_module.main(["calibrate", "--ticker", "AAA", "--prices-csv", str(csv), "--report", "c.json"])
    assert _report("c")["run_configuration"]["config_file"] is None


# -- P3-3: the command line can undo every file value; CLI wins exclusive pairs --------

from gbm_cli import commands  # noqa: E402
from gbm_cli.config import OVERRIDDEN  # noqa: E402


def _parse(tokens):
    args, _, provenance = commands.parse(tokens)
    return args, provenance["sources"]


@requires_tomllib
@pytest.mark.parametrize("table,key,flag,value", [
    ("diagnose", "holm", "--no-holm", False),
    ("diagnose", "offline", "--no-offline", False),
    ("simulate", "no_plot", "--plot", False),
    ("replay", "no_plot", "--plot", False),
    ("simulate", "correlation_from_history", "--no-correlation-from-history", False),
    ("price", "vol_from_history", "--no-vol-from-history", False),
])
def test_p3_3_cli_negates_true_flag_from_file(tmp_path, table, key, flag, value):
    _write(tmp_path / "f.toml", f"[{table}]\n{key} = true\n")
    tokens = [table, *(["source.json"] if table == "replay" else []), "--config", "f.toml"]
    args, sources_of = _parse(tokens)
    assert getattr(args, key) is True and sources_of[key] == "file"
    args, sources_of = _parse([*tokens, flag])
    assert getattr(args, key) is value and sources_of[key] == "cli"


@requires_tomllib
@pytest.mark.parametrize("table,content,flag,key", [
    ("simulate", "weights = [0.4, 0.6]", "--no-weights", "weights"),
    ("price", "spot = 100.0", "--no-spot", "spot"),
    ("price", "market_price = 10.0", "--no-market-price", "market_price"),
])
def test_p3_3_cli_clears_valued_option_from_file(tmp_path, table, content, flag, key):
    _write(tmp_path / "f.toml", f"[{table}]\n{content}\n")
    args, sources_of = _parse([table, "--config", "f.toml"])
    assert getattr(args, key) is not None and sources_of[key] == "file"
    args, sources_of = _parse([table, "--config", "f.toml", flag])
    assert getattr(args, key) is None and sources_of[key] == "cli"


@requires_tomllib
def test_p3_3_cli_assets_overrides_file_ticker(tmp_path):
    _write(tmp_path / "f.toml", '[simulate]\nticker = "AAA"\nprices_csv = "p.csv"\n'
                                'variance_reduction = "qmc"\nqmc_scrambles = 8\n')
    args, sources_of = _parse(["simulate", "--config", "f.toml", "--assets", "AAA,BBB",
                               "--correlation-from-history"])
    assert args.assets == ["AAA", "BBB"] and args.ticker is None and args.prices_csv is None
    assert (args.variance_reduction, args.qmc_scrambles) == ("none", 16)
    assert all(sources_of[name] == OVERRIDDEN
               for name in ("ticker", "prices_csv", "variance_reduction", "qmc_scrambles"))
    assert sources_of["assets"] == "cli"


@requires_tomllib
def test_p3_3_cli_ticker_overrides_file_multi_asset_and_runs(csv, tmp_path):
    _write(tmp_path / "f.toml", '[simulate]\nassets = ["AAA", "BBB"]\nweights = [0.5, 0.5]\n'
                                'correlation_from_history = true\noffline = true\n'
                                'cache_dir = "cache"\nsteps = 2\nn_sims = 8\nno_plot = true\n')
    main_module.main(["simulate", "--config", "f.toml", "--ticker", "AAA", "--prices-csv",
                      str(csv), "--report", "s.json"])
    report = _report("s")
    assert report["model"] == "single_asset_gbm"
    sources_of = report["run_configuration"]["sources"]
    assert all(sources_of[name] == OVERRIDDEN for name in
               ("assets", "weights", "correlation_from_history", "offline"))
    assert sources_of["cache_dir"] == "file" and sources_of["steps"] == "file"


@requires_tomllib
def test_p3_3_cli_vol_overrides_file_history_and_runs(csv, tmp_path):
    _write(tmp_path / "f.toml", '[price]\nkind = "call"\nstrike = 100.0\nmaturity = 1.0\n'
                                'rate = 0.05\nvol_from_history = true\nticker = "AAA"\n'
                                'prices_csv = "prices.csv"\nperiod = "1y"\n')
    main_module.main(["price", "--config", "f.toml", "--vol", "0.2", "--spot", "100",
                      "--report", "p.json"])
    report = _report("p")
    assert report["pricing_metadata"]["sigma_source"] == "user_supplied"
    sources_of = report["run_configuration"]["sources"]
    assert all(sources_of[name] == OVERRIDDEN
               for name in ("vol_from_history", "ticker", "prices_csv", "period"))
    assert sources_of["vol"] == "cli" and sources_of["kind"] == "file"


@requires_tomllib
def test_p3_3_cli_history_overrides_file_vol(tmp_path):
    _write(tmp_path / "f.toml", '[price]\nvol = 0.3\nspot = 90.0\n')
    args, sources_of = _parse(["price", "--config", "f.toml", "--vol-from-history"])
    assert args.vol is None and sources_of["vol"] == OVERRIDDEN
    assert args.spot == 90.0 and sources_of["spot"] == "file"


@requires_tomllib
def test_p3_3_cli_offline_overrides_file_prices_csv(tmp_path):
    _write(tmp_path / "f.toml", '[calibrate]\nprices_csv = "p.csv"\n')
    args, sources_of = _parse(["calibrate", "--config", "f.toml", "--offline"])
    assert args.prices_csv is None and sources_of["prices_csv"] == OVERRIDDEN


@requires_tomllib
def test_p3_3_conflicts_within_the_file_remain_errors(tmp_path, capsys):
    _write(tmp_path / "f.toml", '[price]\nkind = "call"\nstrike = 100.0\nmaturity = 1.0\n'
                                'rate = 0.05\nvol = 0.2\nvol_from_history = true\n')
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["price", "--config", "f.toml", "--spot", "100"])
    assert exit_info.value.code == 2
    assert "exactly one of --vol or --vol-from-history" in capsys.readouterr().err


def test_p3_3_help_documents_override(capsys):
    with pytest.raises(SystemExit):
        main_module.main(["simulate", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "overridden_by_cli" in out and "--no-weights" in out and "--plot" in out


# -- N1: a CLI sampling mode other than qmc discards the file's qmc_scrambles ---------

@requires_tomllib
@pytest.mark.parametrize("mode", ["none", "antithetic"])
def test_n1_cli_variance_reduction_overrides_file_qmc_scrambles(csv, tmp_path, mode):
    _write(tmp_path / "qmc.toml", '[simulate]\nticker = "AAA"\nprices_csv = "prices.csv"\n'
                                  'variance_reduction = "qmc"\nqmc_scrambles = 4\nsteps = 2\n'
                                  'n_sims = 8\nno_plot = true\n')
    main_module.main(["simulate", "--config", "qmc.toml", "--variance-reduction", mode,
                      "--report", "s.json"])
    report = _report("s")
    assert report["sampling"]["variance_reduction"] == mode
    sources_of = report["run_configuration"]["sources"]
    assert sources_of["variance_reduction"] == "cli"
    assert sources_of["qmc_scrambles"] == OVERRIDDEN


@requires_tomllib
def test_n1_file_qmc_scrambles_kept_with_cli_qmc(tmp_path):
    _write(tmp_path / "qmc.toml", '[simulate]\nqmc_scrambles = 4\n')
    args, sources_of = _parse(["simulate", "--config", "qmc.toml", "--variance-reduction", "qmc"])
    assert args.qmc_scrambles == 4 and sources_of["qmc_scrambles"] == "file"


def test_n1_cli_qmc_scrambles_without_qmc_is_still_an_error(csv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["simulate", "--ticker", "AAA", "--prices-csv", str(csv),
                          "--variance-reduction", "none", "--qmc-scrambles", "4",
                          "--report", "x.json"])
    assert exit_info.value.code == 2
    assert "--qmc-scrambles applies only to --variance-reduction qmc" in capsys.readouterr().err
