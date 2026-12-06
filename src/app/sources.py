"""Historical price snapshots for the subcommands (network, CSV or cache).

Same sources as the flat interface of ``main.py`` (E7.3): yfinance by
default, ``--prices-csv`` (local CSV, cached under period ``full_file``) or
``--offline`` (latest verified entry of ``--cache-dir``; never the network,
and a missing entry is an error, not a silent download). With
``--cache-dir`` a freshly acquired snapshot is stored without overwriting.
Company fundamentals are never fetched by the subcommands.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from calibration.cache import SnapshotCache
from calibration.data import download_prices, download_prices_multi, multi_asset_snapshot
from simulation.report import historical_snapshot, prices_from_snapshot

#: Requested-period label of CSV data (the whole file is the sample).
CSV_PERIOD_LABEL = "full_file"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def single_snapshot(ticker: str, period: str, *, offline: bool = False,
                    prices_csv: Path | None = None,
                    cache_dir: Path | None = None) -> dict[str, Any]:
    """Return a verified single-asset ``historical_snapshot``."""
    if offline:
        if cache_dir is None:
            raise ValueError("--offline requires --cache-dir.")
        snapshot = SnapshotCache(cache_dir).latest(ticker, period)
        prices_from_snapshot(snapshot)  # verified again before use
        print(f"Modo offline: snapshot em cache de {snapshot['retrieved_at']} "
              f"({snapshot['count']} preços, sha256 {snapshot['sha256'][:12]}...).")
        return snapshot
    retrieved_at = _now()
    if prices_csv is not None:
        from calibration.providers import CsvPriceProvider
        provider = CsvPriceProvider(prices_csv)
        prices = provider.fetch(ticker, CSV_PERIOD_LABEL)
        snapshot = historical_snapshot(prices, ticker=ticker, period=CSV_PERIOD_LABEL,
                                       retrieved_at=retrieved_at, source=provider.source)
    else:
        try:
            prices = download_prices(ticker, period=period)
        except Exception as exc:
            raise ValueError(f"Não foi possível obter preços de {ticker}: {exc}. Confira o "
                             "ticker, o período e a conexão e tente novamente.") from exc
        snapshot = historical_snapshot(prices, ticker=ticker, period=period,
                                       retrieved_at=retrieved_at)
    if cache_dir is not None:
        print(f"Snapshot em cache: {SnapshotCache(cache_dir).store(snapshot)}")
    return snapshot


def multi_snapshot(tickers: list[str], period: str, *, offline: bool = False,
                   cache_dir: Path | None = None) -> dict[str, Any]:
    """Return a multi-asset snapshot ``{"tickers", "assets"}`` (unaligned series).

    Online: ``download_prices_multi`` (one validated request per ticker) and
    ``multi_asset_snapshot``. Offline: the latest cached entry of each
    ticker for ``period``; entries keep their own ``retrieved_at``.
    """
    if offline:
        if cache_dir is None:
            raise ValueError("--offline requires --cache-dir.")
        cache = SnapshotCache(cache_dir)
        assets = {}
        for ticker in tickers:
            entry = cache.latest(ticker, period)
            prices_from_snapshot(entry)
            print(f"Modo offline: {ticker} em cache de {entry['retrieved_at']} "
                  f"({entry['count']} preços, sha256 {entry['sha256'][:12]}...).")
            assets[ticker] = entry
        return {"tickers": list(tickers), "assets": assets}
    try:
        prices = download_prices_multi(tickers, period=period)
    except Exception as exc:
        raise ValueError(f"Não foi possível obter preços de {', '.join(tickers)}: {exc}. "
                         "Confira os tickers, o período e a conexão.") from exc
    snapshot = multi_asset_snapshot(prices, period=period, retrieved_at=_now())
    if cache_dir is not None:
        cache = SnapshotCache(cache_dir)
        for ticker in snapshot["tickers"]:
            print(f"Snapshot em cache: {cache.store(snapshot['assets'][ticker])}")
    return snapshot
