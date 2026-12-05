"""Offline tests of calibration.providers (no network; yfinance is mocked)."""

import socket

import pandas as pd
import pytest

from calibration.providers import CsvPriceProvider, PriceProvider, YFinanceProvider


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _write(tmp_path, text, name="prices.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


VALID = "date,close,volume\n2024-01-02,10.0,5\n2024-01-03,10.5,6\n2024-01-05,10.25,7\n"


def test_both_providers_satisfy_protocol(tmp_path):
    assert isinstance(YFinanceProvider(), PriceProvider)
    assert isinstance(CsvPriceProvider(tmp_path / "x.csv"), PriceProvider)
    assert YFinanceProvider.source == "yfinance"
    assert CsvPriceProvider.source == "local_csv"
    assert not isinstance(object(), PriceProvider)


def test_yfinance_provider_delegates_without_network(monkeypatch, no_network):
    from calibration import data

    expected = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2024-01-01", periods=3))
    calls = []

    def fake(ticker, period="3y"):
        calls.append((ticker, period))
        return expected

    monkeypatch.setattr(data, "download_prices", fake)
    result = YFinanceProvider().fetch("PETR4.SA", "5y")
    assert calls == [("PETR4.SA", "5y")]
    assert result is expected


def test_csv_valid(tmp_path, no_network):
    prices = CsvPriceProvider(_write(tmp_path, VALID)).fetch("XYZ", "ignored-period")
    assert isinstance(prices.index, pd.DatetimeIndex)
    assert list(prices.index) == list(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05"]))
    assert prices.tolist() == [10.0, 10.5, 10.25]
    assert prices.dtype == float and prices.name == "XYZ"


def test_csv_period_is_ignored(tmp_path):
    provider = CsvPriceProvider(_write(tmp_path, VALID))
    pd.testing.assert_series_equal(provider.fetch("X", "1mo"), provider.fetch("X", "10y"))


def test_csv_custom_columns_and_snapshot(tmp_path):
    from simulation.report import historical_snapshot, prices_from_snapshot

    text = "Day;Adj Close\n2024-01-02;1.5\n2024-01-03;1.6\n2024-01-04;1.7\n".replace(";", ",")
    provider = CsvPriceProvider(_write(tmp_path, text), date_column="Day",
                                close_column="Adj Close")
    prices = provider.fetch("X", "3y")
    snap = historical_snapshot(prices, ticker="X", period="3y",
                               retrieved_at="2024-02-01T00:00:00+00:00",
                               source=provider.source)
    assert snap["source"] == "local_csv"
    assert prices_from_snapshot(snap).tolist() == [1.5, 1.6, 1.7]


@pytest.mark.parametrize("body, match", [
    ("2024-01-02,10\n2024-01-02,11\n2024-01-03,12\n", "dates"),            # duplicate
    ("2024-01-03,10\n2024-01-02,11\n2024-01-04,12\n", "dates"),            # out of order
    ("2024-01-02,10\n2024-13-45,11\n2024-01-04,12\n", "unparseable"),      # invalid
    ("2024-01-02,10\nnot-a-date,11\n2024-01-04,12\n", "unparseable"),
    ("2024-01-02,10\n,11\n2024-01-04,12\n", "missing dates"),              # absent
    ("2024-01-02,10\n2024-01-03,0\n2024-01-04,12\n", "positive finite"),   # zero
    ("2024-01-02,10\n2024-01-03,-1\n2024-01-04,12\n", "positive finite"),  # negative
    ("2024-01-02,10\n2024-01-03,\n2024-01-04,12\n", "positive finite"),    # empty
    ("2024-01-02,10\n2024-01-03,NaN\n2024-01-04,12\n", "positive finite"),
    ("2024-01-02,10\n2024-01-03,inf\n2024-01-04,12\n", "positive finite"),
    ("2024-01-02,10\n2024-01-03,abc\n2024-01-04,12\n", "positive finite"),  # text
    ("2024-01-02,10\n2024-01-03,11\n", "at least three"),                   # too short
    ("", "at least three"),
    ("2024-01-02T00:00:00+00:00,10\n2024-01-03T00:00:00+00:00,11\n"
     "2024-01-04T00:00:00+00:00,12\n", "timezone"),                         # aware
    ("2024-01-02T00:00:00+01:00,10\n2024-01-03T00:00:00+00:00,11\n"
     "2024-01-04T00:00:00+00:00,12\n", "(timezone|unparseable)"),           # mixed tz
    ("2024-01-02,10\n2024-01-03T00:00:00+00:00,11\n2024-01-04,12\n",
     "(timezone|unparseable)"),                                             # naive + aware
])
def test_csv_invalid_rows(tmp_path, body, match):
    path = _write(tmp_path, "date,close\n" + body)
    with pytest.raises(ValueError, match=match) as info:
        CsvPriceProvider(path).fetch("X", "3y")
    assert str(path) in str(info.value)


def test_csv_missing_column(tmp_path):
    path = _write(tmp_path, "date,price\n2024-01-02,1\n2024-01-03,2\n2024-01-04,3\n")
    with pytest.raises(ValueError, match=r"lacks required column.*close") as info:
        CsvPriceProvider(path).fetch("X", "3y")
    assert str(path) in str(info.value)


def test_csv_empty_file(tmp_path):
    path = _write(tmp_path, "")
    with pytest.raises(ValueError, match="Cannot read") as info:
        CsvPriceProvider(path).fetch("X", "3y")
    assert str(path) in str(info.value)


def test_csv_missing_file(tmp_path):
    path = tmp_path / "absent.csv"
    with pytest.raises(FileNotFoundError, match="Price CSV not found") as info:
        CsvPriceProvider(path).fetch("X", "3y")
    assert str(path) in str(info.value)
    assert isinstance(info.value, OSError)


def test_csv_same_column_names_rejected(tmp_path):
    with pytest.raises(ValueError):
        CsvPriceProvider(tmp_path / "x.csv", date_column="c", close_column="c")


# -- review E7.3 regressions -------------------------------------------------
@pytest.mark.parametrize("body", [
    "02/01/2024,10\n03/01/2024,11\n04/01/2024,12\n",   # dd/mm or mm/dd: ambiguous
    "2024-01-02,10\n03/01/2024,11\n2024-01-04,12\n",
    "Jan 2 2024,10\nJan 3 2024,11\nJan 4 2024,12\n",
])
def test_csv_requires_iso_dates(tmp_path, body):
    path = _write(tmp_path, "date,close\n" + body)
    with pytest.raises(ValueError, match="unparseable") as info:
        CsvPriceProvider(path).fetch("X", "3y")
    assert str(path) in str(info.value)


def test_csv_accepts_iso_dates_at_midnight(tmp_path):
    body = "2024-01-02T00:00:00,10\n2024-01-03 00:00:00,11\n2024-01-04,12\n"
    prices = CsvPriceProvider(_write(tmp_path, "date,close\n" + body)).fetch("X", "3y")
    assert list(prices.index) == list(pd.to_datetime(["2024-01-02", "2024-01-03",
                                                      "2024-01-04"]))


def test_csv_rejects_intraday_timestamps(tmp_path):
    body = "2024-01-02 10:00,1\n2024-01-02 15:00,2\n2024-01-03 10:00,3\n"
    path = _write(tmp_path, "date,close\n" + body)
    with pytest.raises(ValueError, match="intraday") as info:
        CsvPriceProvider(path).fetch("X", "3y")
    assert str(path) in str(info.value)


def test_csv_rejects_boolean_closes(tmp_path):
    body = "2024-01-02,True\n2024-01-03,True\n2024-01-04,True\n"
    path = _write(tmp_path, "date,close\n" + body)
    with pytest.raises(ValueError, match="numeric") as info:
        CsvPriceProvider(path).fetch("X", "3y")
    assert str(path) in str(info.value)


def test_csv_timezone_aware_message_is_specific(tmp_path):
    body = ("2024-01-02T00:00:00+00:00,10\n2024-01-03T00:00:00+00:00,11\n"
            "2024-01-04T00:00:00+00:00,12\n")
    path = _write(tmp_path, "date,close\n" + body)
    with pytest.raises(ValueError, match="has timezone-aware dates; require naive calendar"):
        CsvPriceProvider(path).fetch("X", "3y")
