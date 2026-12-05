"""Price providers: interchangeable sources of validated adjusted daily closes.

A provider returns one chronological ``pd.Series`` of adjusted daily closes
with a ``DatetimeIndex``, already checked by
``calibration.prices.validate_prices(..., min_observations=3,
require_dates=True)``: strictly increasing unique dates, positive finite
prices, at least three observations, nothing sorted, imputed or dropped.

* ``YFinanceProvider`` (default, ``source = "yfinance"``) downloads through
  ``calibration.data.download_prices`` and therefore needs the network.
* ``CsvPriceProvider`` (``source = "local_csv"``) reads one asset from a local
  CSV file and never touches the network.

This module does not import ``yfinance`` at import time: ``calibration.data``
(which imports it) is loaded only inside ``YFinanceProvider.fetch``.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd

from calibration.prices import validate_prices


@runtime_checkable
class PriceProvider(Protocol):
    """Source of validated adjusted daily closes for one ticker.

    ``fetch(ticker, period)`` returns a ``pd.Series`` with a
    ``DatetimeIndex`` that satisfies ``validate_prices(...,
    min_observations=3, require_dates=True)`` and raises ``ValueError`` for
    invalid data. ``source`` is the label recorded in historical snapshots
    (``simulation.report.historical_snapshot(..., source=provider.source)``).
    """

    source: str

    def fetch(self, ticker: str, period: str) -> pd.Series: ...


class YFinanceProvider:
    """Default provider: adjusted closes downloaded from yfinance (network)."""

    source = "yfinance"

    def fetch(self, ticker: str, period: str) -> pd.Series:
        # Imported lazily (calibration.data imports yfinance) and resolved at
        # call time, so tests can monkeypatch ``data.download_prices``.
        from calibration import data

        return data.download_prices(ticker, period=period)


class CsvPriceProvider:
    """Adjusted daily closes of a single asset read from a local CSV file.

    The file must contain the columns ``date_column`` and ``close_column``
    (exact names); any other column is allowed and ignored. Rows are used in
    file order: dates must be present, unique and strictly increasing; nothing
    is sorted, imputed or dropped. Closes must be positive finite numbers
    (empty, NaN, text, zero, negative or infinite values are rejected by
    ``validate_prices``; a boolean column is rejected as non-numeric).

    Dates must be ISO 8601 (``YYYY-MM-DD``, parsed with
    ``format="ISO8601"``): day-first or month-first forms such as
    ``02/01/2024`` are ambiguous and rejected. The data are daily
    (snapshots record ``interval="1d"``), so a time of day other than
    midnight is rejected; ``2024-01-02T00:00:00`` is accepted.

    Timezones: dates must be timezone-naive calendar dates (e.g.
    ``2024-01-02``). Any UTC offset or timezone is rejected, mixed or not,
    because converting an offset to UTC can move a daily close to another
    calendar day.

    ``fetch(ticker, period)``: the file holds one asset, so ``ticker`` is only
    a label (the returned Series is named after it) and ``period`` is ignored;
    the whole file is the sample. Every data problem raises ``ValueError``
    citing the path; a missing file raises ``FileNotFoundError``.
    """

    source = "local_csv"

    def __init__(self, path: str | os.PathLike[str], *, date_column: str = "date",
                 close_column: str = "close") -> None:
        if date_column == close_column:
            raise ValueError("date_column and close_column must differ.")
        self.path = Path(path)
        self.date_column = date_column
        self.close_column = close_column

    def fetch(self, ticker: str, period: str) -> pd.Series:
        del period  # Ignored by design: the whole file is the sample.
        path = self.path
        if not path.is_file():
            raise FileNotFoundError(f"Price CSV not found: {path}")
        try:
            table = pd.read_csv(path, dtype={self.date_column: str})
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise ValueError(f"Cannot read price CSV {path}: {exc}") from exc
        missing = [name for name in (self.date_column, self.close_column)
                   if name not in table.columns]
        if missing:
            raise ValueError(f"Price CSV {path} lacks required column(s) {missing}; "
                             f"found {list(table.columns)}.")
        raw_dates = table[self.date_column]
        if raw_dates.isna().any():
            raise ValueError(f"Price CSV {path} has missing dates in column "
                             f"{self.date_column!r}.")
        try:
            with warnings.catch_warnings():
                # Inconsistent formats raise below; the inference warning is noise.
                warnings.simplefilter("ignore", UserWarning)
                parsed = pd.to_datetime(raw_dates, errors="raise", format="ISO8601")
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Price CSV {path} has unparseable dates in column "
                             f"{self.date_column!r} (require ISO 8601 dates such as "
                             f"2024-01-02): {exc}") from exc
        if isinstance(parsed.dtype, pd.DatetimeTZDtype):
            raise ValueError(f"Price CSV {path} has timezone-aware dates; require "
                             f"naive calendar dates such as 2024-01-02.")
        if not pd.api.types.is_datetime64_dtype(parsed.dtype):
            # Mixed offsets (or naive and aware values) parse to objects.
            raise ValueError(f"Price CSV {path} has dates with mixed timezones or types "
                             f"in column {self.date_column!r}.")
        index = pd.DatetimeIndex(parsed, name=self.date_column)
        if (index != index.normalize()).any():
            raise ValueError(f"Price CSV {path} has intraday timestamps in column "
                             f"{self.date_column!r}; require daily dates (interval 1d).")
        closes = table[self.close_column]
        prices = pd.Series(closes.to_numpy(), index=index, name=ticker)
        try:
            validated = validate_prices(prices, min_observations=3, require_dates=True)
        except ValueError as exc:
            raise ValueError(f"Invalid price CSV {path}: {exc}") from exc
        # Checked after validate_prices so text keeps its message; booleans
        # would otherwise be cast silently to 1.0.
        if (pd.api.types.is_bool_dtype(closes.dtype)
                or not pd.api.types.is_numeric_dtype(closes.dtype)):
            raise ValueError(f"Invalid price CSV {path}: column {self.close_column!r} "
                             f"must be numeric, found dtype {closes.dtype}.")
        return validated
