"""CLI data sources of E7.3: --offline, --prices-csv and --cache-dir.

Every test runs without network: download functions are monkeypatched to
raise and ``socket`` is blocked, so an accidental provider call fails loudly.
"""

import json
import socket
from datetime import datetime, timezone

import pandas as pd
import pytest

import main as app
from calibration.cache import SnapshotCache
from calibration.fundamentals import company_snapshot

FAST = ["--steps", "2", "--n-sims", "10", "--no-calibration-sensitivity", "--no-plot"]
VALID_CSV = ("date,close,volume\n2024-01-02,10.0,5\n2024-01-03,10.5,6\n"
             "2024-01-04,10.25,7\n2024-01-05,10.75,8\n")


class NetworkCalled(AssertionError):
    pass


def _refuse(*args, **kwargs):
    raise NetworkCalled("network/provider access attempted")


class _BlockedSocket(socket.socket):
    def __init__(self, *args, **kwargs):
        raise NetworkCalled("socket creation attempted")


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app, "download_company", lambda ticker: company_snapshot(
        ticker, {"longName": "Test Company", "currency": "USD"},
        retrieved_at="2026-01-09T12:00:00+00:00"))
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("Unexpected prompt"))


@pytest.fixture
def no_network(monkeypatch):
    """Every path to the provider or the network raises."""
    _block_network(monkeypatch)


def _prices(closes=(100.0, 101.0, 100.5, 102.0, 101.5)):
    return pd.Series(closes, index=pd.date_range("2026-01-01", periods=len(closes)))


def _report(path):
    return json.loads((path.with_suffix("") / "report.json").read_text())


def _frozen(moment):
    class FrozenClock:
        @staticmethod
        def now(tz):
            return moment
    return FrozenClock


# -- offline without cache ------------------------------------------------
def test_offline_without_cache_fails_clearly_without_network(no_network, tmp_path):
    destination = tmp_path / "off.json"
    argv = ["--ticker", "TEST", "--offline", "--cache-dir", str(tmp_path / "c"),
            *FAST, "--report", str(destination)]
    with pytest.raises(FileNotFoundError, match="No cached snapshot for TEST"):
        app.main(argv)
    with pytest.raises(SystemExit) as exit_info:
        app.cli(argv)
    message = str(exit_info.value.code)
    assert message.startswith("Erro: ") and "No cached snapshot" in message
    assert "--cache-dir" in message
    assert not destination.exists() and not destination.with_suffix("").exists()
    assert not (tmp_path / "c").exists()
    assert not list(tmp_path.glob(".off-*"))  # no staging left behind


def test_offline_with_other_ticker_in_cache_still_fails(no_network, tmp_path):
    cache = tmp_path / "c"
    from simulation.report import historical_snapshot
    SnapshotCache(cache).store(historical_snapshot(
        _prices(), ticker="OTHER", period="3y", retrieved_at="2026-01-01T00:00:00+00:00"))
    for argv in (["--ticker", "TEST", "--period", "3y"],
                 ["--ticker", "OTHER", "--period", "1y"]):
        with pytest.raises(SystemExit, match="Erro: No cached snapshot"):
            app.cli([*argv, "--offline", "--cache-dir", str(cache), *FAST,
                     "--report", str(tmp_path / "x.json")])
    assert not (tmp_path / "x").exists()


def test_offline_requires_cache_dir(no_network, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        app.main(["--ticker", "TEST", "--offline", *FAST, "--report", str(tmp_path / "r.json")])
    assert exit_info.value.code == 2
    assert "--offline requires --cache-dir" in capsys.readouterr().err
    assert not (tmp_path / "r").exists()


# -- online -> cache -> offline round trip --------------------------------
def test_online_run_populates_cache_and_offline_replays_it_exactly(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    calls = []

    def fake_download(ticker, period):
        calls.append((ticker, period))
        return _prices()

    monkeypatch.setattr(app, "download_prices", fake_download)
    first = tmp_path / "online.json"
    app.main(["--ticker", "TEST", "--period", "1y", "--cache-dir", str(cache), *FAST,
              "--report", str(first)])
    assert calls == [("TEST", "1y")]
    online = _report(first)
    entries = SnapshotCache(cache).entries()
    assert entries == [("TEST", "1y", online["historical_data"]["retrieved_at"])]
    stored = SnapshotCache(cache).load(*entries[0])
    assert stored == online["historical_data"]

    _block_network(monkeypatch)
    second = tmp_path / "offline.json"
    app.main(["--ticker", "TEST", "--period", "1y", "--offline", "--cache-dir", str(cache),
              *FAST, "--report", str(second)])
    offline = _report(second)
    assert offline["historical_data"] == stored
    assert offline["historical_data"]["sha256"] == online["historical_data"]["sha256"]
    assert (offline["historical_data"]["retrieved_at"]
            == online["historical_data"]["retrieved_at"])
    assert offline["parameters"]["mu"] == online["parameters"]["mu"]
    assert offline["parameters"]["sigma"] == online["parameters"]["sigma"]
    assert offline["last_price"] == online["last_price"]
    assert "company_analysis" not in offline
    # The offline run does not add cache entries (nothing new was acquired).
    assert SnapshotCache(cache).entries() == entries


def _block_network(monkeypatch):
    import yfinance

    from calibration import data
    for target, name in ((app, "download_prices"), (app, "download_company"),
                         (data, "download_prices"), (yfinance, "download"),
                         (socket, "create_connection"), (socket, "getaddrinfo")):
        monkeypatch.setattr(target, name, _refuse)
    monkeypatch.setattr(socket, "socket", _BlockedSocket)


def test_offline_uses_latest_instant_not_latest_string(monkeypatch, tmp_path):
    """Two online runs at different clock times; offline picks the later instant."""
    cache = tmp_path / "cache"
    earlier = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    later = datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc)
    for moment, closes, name in ((later, (50.0, 51.0, 52.0, 53.0), "b"),
                                 (earlier, (100.0, 99.0, 98.0, 97.0), "a")):
        monkeypatch.setattr(app, "datetime", _frozen(moment))
        monkeypatch.setattr(app, "download_prices", lambda t, period, c=closes: _prices(c))
        app.main(["--ticker", "TEST", "--cache-dir", str(cache), *FAST,
                  "--report", str(tmp_path / f"{name}.json")])
    _block_network(monkeypatch)
    app.main(["--ticker", "TEST", "--offline", "--cache-dir", str(cache), *FAST,
              "--report", str(tmp_path / "off.json")])
    offline = _report(tmp_path / "off.json")
    assert offline["historical_data"] == _report(tmp_path / "b.json")["historical_data"]
    assert pd.Timestamp(offline["historical_data"]["retrieved_at"]) == pd.Timestamp(later)


def test_offline_rejects_tampered_cache_without_network(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    monkeypatch.setattr(app, "download_prices", lambda t, period: _prices())
    app.main(["--ticker", "TEST", "--cache-dir", str(cache), *FAST,
              "--report", str(tmp_path / "on.json")])
    (path,) = cache.glob("snapshot-*.json")
    stored = json.loads(path.read_text())
    stored["observations"][1]["close"] += 1.0  # sha256 kept
    path.write_text(json.dumps(stored))
    _block_network(monkeypatch)
    with pytest.raises(SystemExit, match="Erro: .*checksum mismatch"):
        app.cli(["--ticker", "TEST", "--offline", "--cache-dir", str(cache), *FAST,
                 "--report", str(tmp_path / "off.json")])
    assert not (tmp_path / "off").exists()


# -- CSV --------------------------------------------------------------------
def test_prices_csv_runs_without_network(no_network, tmp_path):
    csv = tmp_path / "prices.csv"
    csv.write_text(VALID_CSV)
    destination = tmp_path / "csv.json"
    app.main(["--ticker", "TEST", "--period", "1y", "--prices-csv", str(csv), *FAST,
              "--report", str(destination)])
    snapshot = _report(destination)["historical_data"]
    assert snapshot["source"] == "local_csv"
    assert snapshot["requested_period"] == "full_file"
    assert snapshot["count"] == 4
    assert [row["close"] for row in snapshot["observations"]] == [10.0, 10.5, 10.25, 10.75]
    assert snapshot["first_date"].startswith("2024-01-02")
    assert "company_analysis" not in _report(destination)


def test_prices_csv_with_cache_then_offline_full_file(no_network, tmp_path):
    csv = tmp_path / "prices.csv"
    csv.write_text(VALID_CSV)
    cache = tmp_path / "cache"
    app.main(["--ticker", "TEST", "--prices-csv", str(csv), "--cache-dir", str(cache),
              *FAST, "--report", str(tmp_path / "csv.json")])
    original = _report(tmp_path / "csv.json")["historical_data"]
    assert SnapshotCache(cache).entries() == [("TEST", "full_file", original["retrieved_at"])]
    app.main(["--ticker", "TEST", "--period", "full_file", "--offline", "--cache-dir",
              str(cache), *FAST, "--report", str(tmp_path / "off.json")])
    assert _report(tmp_path / "off.json")["historical_data"] == original


# Each invalid case keeps >= 3 valid rows besides the bad one, so a mutant that
# silently drops bad rows cannot hide behind the minimum-length check.
INVALID_CSV = {
    "duplicate_dates": "date,close\n2024-01-02,10\n2024-01-02,11\n2024-01-03,12\n2024-01-05,13\n",
    "unordered_dates": "date,close\n2024-01-03,10\n2024-01-02,11\n2024-01-04,12\n2024-01-05,13\n",
    "negative_close": "date,close\n2024-01-02,10\n2024-01-03,-11\n2024-01-04,12\n2024-01-05,13\n",
    "zero_close": "date,close\n2024-01-02,10\n2024-01-03,0\n2024-01-04,12\n2024-01-05,13\n",
    "nan_close": "date,close\n2024-01-02,10\n2024-01-03,NaN\n2024-01-04,12\n2024-01-05,13\n",
    "empty_close": "date,close\n2024-01-02,10\n2024-01-03,\n2024-01-04,12\n2024-01-05,13\n",
    "text_close": "date,close\n2024-01-02,10\n2024-01-03,abc\n2024-01-04,12\n2024-01-05,13\n",
    "inf_close": "date,close\n2024-01-02,10\n2024-01-03,inf\n2024-01-04,12\n2024-01-05,13\n",
    "missing_close_column": "date,price\n2024-01-02,10\n2024-01-03,11\n2024-01-04,12\n2024-01-05,13\n",
    "missing_date_column": "day,close\n2024-01-02,10\n2024-01-03,11\n2024-01-04,12\n2024-01-05,13\n",
    "two_rows": "date,close\n2024-01-02,10\n2024-01-03,11\n",
    "header_only": "date,close\n",
    "bad_date": "date,close\n2024-01-02,10\nnot-a-date,11\n2024-01-04,12\n2024-01-05,13\n",
    "missing_date": "date,close\n2024-01-02,10\n,11\n2024-01-04,12\n2024-01-05,13\n",
    "tz_aware_dates": ("date,close\n2024-01-02T00:00:00+00:00,10\n"
                      "2024-01-03T00:00:00+00:00,11\n2024-01-04T00:00:00+00:00,12\n"
                      "2024-01-05T00:00:00+00:00,13\n"),
}


@pytest.mark.parametrize("case", sorted(INVALID_CSV))
def test_invalid_csv_is_rejected_without_report_or_cache(no_network, tmp_path, case):
    csv = tmp_path / "bad.csv"
    csv.write_text(INVALID_CSV[case])
    destination = tmp_path / "bad_run.json"
    argv = ["--ticker", "TEST", "--prices-csv", str(csv), "--cache-dir",
            str(tmp_path / "cache"), *FAST, "--report", str(destination)]
    with pytest.raises(ValueError, match=r"(?i)csv"):
        app.main(argv)
    with pytest.raises(SystemExit) as exit_info:
        app.cli(argv)
    message = str(exit_info.value.code)
    assert message.startswith("Erro: ") and str(csv) in message
    assert not destination.exists() and not destination.with_suffix("").exists()
    assert not (tmp_path / "cache").exists()


def test_missing_csv_file_is_rejected(no_network, tmp_path):
    missing = tmp_path / "absent.csv"
    destination = tmp_path / "run.json"
    argv = ["--ticker", "TEST", "--prices-csv", str(missing), *FAST, "--report",
            str(destination)]
    with pytest.raises(FileNotFoundError, match="Price CSV not found"):
        app.main(argv)
    with pytest.raises(SystemExit, match="Erro: Price CSV not found"):
        app.cli(argv)
    assert not destination.with_suffix("").exists()


# -- argument conflicts ---------------------------------------------------
@pytest.mark.parametrize("extra", [
    ["--offline", "--prices-csv", "p.csv", "--cache-dir", "c"],
    ["--prices-csv", "p.csv", "--offline", "--cache-dir", "c"],
])
def test_prices_csv_and_offline_are_mutually_exclusive(no_network, capsys, extra):
    with pytest.raises(SystemExit) as exit_info:
        app.main(["--ticker", "TEST", *extra, *FAST, "--report", "r.json"])
    assert exit_info.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [
    ["--offline"], ["--offline", "--cache-dir", "c"], ["--prices-csv", "p.csv"],
    ["--cache-dir", "c"],
])
def test_replay_rejects_new_data_source_flags(no_network, tmp_path, capsys, extra):
    with pytest.raises(SystemExit) as exit_info:
        app.main(["--replay", str(tmp_path / "old.json"), *extra, *FAST,
                  "--report", str(tmp_path / "r.json")])
    assert exit_info.value.code == 2
    assert "--replay" in capsys.readouterr().err
    assert not (tmp_path / "r").exists() and not (tmp_path / "c").exists()


# -- backward compatibility -----------------------------------------------
def test_default_path_still_downloads_with_period_keyword(monkeypatch, tmp_path):
    calls = []

    def fake_download(*args, **kwargs):
        calls.append((args, kwargs))
        return _prices()

    monkeypatch.setattr(app, "download_prices", fake_download)
    app.main(["--ticker", "TEST", "--period", "2y", *FAST, "--report",
              str(tmp_path / "default.json")])
    assert calls == [(("TEST",), {"period": "2y"})]
    report = _report(tmp_path / "default.json")
    snapshot = report["historical_data"]
    assert snapshot["source"] == "yfinance" and snapshot["requested_period"] == "2y"
    assert report["company_analysis"]["ticker"] == "TEST"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["default"]


def test_offline_after_csv_cache_names_full_file_period(no_network, tmp_path):
    csv = tmp_path / "prices.csv"
    csv.write_text(VALID_CSV)
    cache = tmp_path / "cache"
    app.main(["--ticker", "TEST", "--prices-csv", str(csv), "--cache-dir", str(cache),
              *FAST, "--report", str(tmp_path / "csv.json")])
    destination = tmp_path / "off.json"
    with pytest.raises(SystemExit) as exit_info:
        app.cli(["--ticker", "TEST", "--offline", "--cache-dir", str(cache), *FAST,
                 "--report", str(destination)])
    message = str(exit_info.value.code)
    assert message.startswith("Erro: No cached snapshot for TEST (3y)")
    assert "available periods for TEST: full_file" in message
    assert not destination.exists() and not destination.with_suffix("").exists()


def test_help_explains_csv_cache_period(capsys):
    with pytest.raises(SystemExit):
        app.build_parser().parse_args(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    # Both --offline and --prices-csv say where CSV entries are cached.
    assert help_text.count("cached under period 'full_file'") == 2
