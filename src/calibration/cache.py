"""Local cache of historical price snapshots (offline reproducibility).

Each entry is one ``simulation.report.historical_snapshot`` dictionary
(unchanged format: adjusted closes, dates, metadata and SHA-256 of the
observations), stored as a JSON file keyed by
``(ticker, requested_period, retrieved_at)``. Entries are verified with
``simulation.report.prices_from_snapshot`` both when stored and when loaded,
so a tampered checksum or tampered metadata is rejected (``ValueError``),
and ``source`` must be one of ``KNOWN_SOURCES``.

Integrity, not authentication: the SHA-256 covers only the observations
(dates and closes) and is stored next to them, so it detects accidental
corruption but not deliberate tampering; anyone who can write the directory
can rewrite data and checksum together. Metadata are checked by rebuilding
the snapshot, which also only guards against inconsistency.

Offline mode: this module never imports ``yfinance`` nor ``calibration.data``
and never touches the network. A missing entry raises ``FileNotFoundError``;
callers must not fall back to downloading silently.

Limitation, the cache is not point-in-time: ``retrieved_at`` is the moment of
the download, not an as-of date of the data. yfinance adjusted closes can be
revised retroactively (dividends, splits), so two downloads of the same
ticker and period may differ, and ``requested_period`` (e.g. ``"3y"``) is
relative to the download date. A cached entry reproduces exactly what was
downloaded then, nothing more.

Keys: ``retrieved_at`` must be timezone-aware and is normalized with
``pd.Timestamp(value).isoformat()`` (the format ``historical_snapshot``
records). The same instant written with different UTC offsets gives
different keys; ``latest`` compares instants, not strings.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd

_SUFFIX = ".json"
_TEMP_PREFIX = ".tmp-"
_READABLE_CHARS = 48
KNOWN_SOURCES = frozenset({"yfinance", "local_csv"})


class SnapshotCache:
    """Write-once directory of verified historical snapshots.

    ``directory`` is created only when an entry is stored. ``store`` never
    overwrites: storing a byte-identical entry again is idempotent (returns
    the existing path); a different snapshot under an existing key raises
    ``FileExistsError`` and leaves the original intact.
    """

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = Path(directory)

    # -- keys and paths -------------------------------------------------
    def path_for(self, ticker: str, period: str, retrieved_at: Any) -> Path:
        """Deterministic file path of a key, always directly inside ``directory``.

        The name joins percent-encoded (``quote(..., safe="")``), truncated
        components for readability with a SHA-256 of the full key. The hash
        makes names injective, including on case-insensitive file systems;
        no ``/``, ``\\`` or ``..`` can leave the directory because both
        separators are encoded and every name is ``snapshot-...-<hash>.json``.
        """
        key = _key(ticker, period, retrieved_at)
        digest = sha256(json.dumps(list(key), ensure_ascii=True).encode()).hexdigest()[:32]
        readable = "_".join(_readable(part) for part in key)
        return self.directory / f"snapshot-{readable}-{digest}{_SUFFIX}"

    # -- write ----------------------------------------------------------
    def store(self, snapshot: Mapping[str, Any]) -> Path:
        """Verify and write ``snapshot`` atomically without overwriting.

        The JSON is written to a temporary file in the same directory and
        published with ``os.link`` (fails if the target exists). Where hard
        links are unsupported, an exclusive create (``open(..., "xb")``) is
        used: still no overwrite, but not atomic. If that write fails, the
        target created by this call is removed, so no partial entry remains
        (a crash of the process itself can still leave one, which ``load``
        then rejects).
        """
        _verify(snapshot, where="snapshot to store")
        key = _key(snapshot["ticker"], snapshot["requested_period"],
                   snapshot["retrieved_at"])
        payload = _serialize(snapshot)
        target = self.path_for(*key)
        self.directory.mkdir(parents=True, exist_ok=True)
        temp = self.directory / f"{_TEMP_PREFIX}{os.getpid()}-{os.urandom(8).hex()}.tmp"
        try:
            with open(temp, "xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temp, target)
            except FileExistsError:
                return _existing(target, payload)
            except OSError:
                try:
                    handle = open(target, "xb")
                except FileExistsError:
                    return _existing(target, payload)
                try:
                    with handle:
                        handle.write(payload)
                        handle.flush()
                        os.fsync(handle.fileno())
                except BaseException:
                    # This call created the target, so a partial file is ours.
                    target.unlink(missing_ok=True)
                    raise
        finally:
            temp.unlink(missing_ok=True)
        return target

    # -- read -----------------------------------------------------------
    def load(self, ticker: str, period: str, retrieved_at: Any) -> dict[str, Any]:
        """Return the verified snapshot stored under exactly this key."""
        key = _key(ticker, period, retrieved_at)
        path = self.path_for(*key)
        if not path.is_file():
            raise FileNotFoundError(
                f"No cached snapshot for {key[0]} ({key[1]}) retrieved at {key[2]} "
                f"in {self.directory}.")
        snapshot = _read(path)
        _verify(snapshot, where=str(path))
        found = (snapshot["ticker"], snapshot["requested_period"], snapshot["retrieved_at"])
        if found != key:
            raise ValueError(f"Cached snapshot {path} metadata mismatch: holds {found}, "
                             f"expected {key}.")
        return snapshot

    def entries(self, ticker: str | None = None,
                period: str | None = None) -> list[tuple[str, str, str]]:
        """List keys ``(ticker, requested_period, retrieved_at)``, optionally filtered.

        Only candidate files are parsed (not hash-verified): with ``ticker``
        (and ``period``) given, files whose name does not start with the
        readable prefix of that key are skipped, so an unrelated invalid file
        cannot block other keys. A candidate that is unreadable, has an
        invalid key or is stored under a name that does not match its key
        raises ``ValueError`` (fail closed). Without ``ticker`` every
        ``snapshot-*.json`` file is a candidate. Order: sorted by the key
        strings.
        """
        if not self.directory.is_dir():
            return []
        prefix = "snapshot-"
        if ticker is not None:
            prefix += _readable(ticker) + "_"
            if period is not None:
                prefix += _readable(period) + "_"
        keys = []
        # Temporary files end in ".tmp" and are never matched.
        for path in sorted(self.directory.glob(f"snapshot-*{_SUFFIX}")):
            if not path.name.startswith(prefix):
                continue
            snapshot = _read(path)
            try:
                key = _key(snapshot["ticker"], snapshot["requested_period"],
                           snapshot["retrieved_at"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Cached snapshot {path} has an invalid key: {exc}") from exc
            if self.path_for(*key) != path:
                raise ValueError(f"Cached snapshot {path} is stored under the wrong name.")
            if ((ticker is None or key[0] == ticker)
                    and (period is None or key[1] == period)):
                keys.append(key)
        return sorted(keys)

    def latest(self, ticker: str, period: str) -> dict[str, Any]:
        """Return the verified entry with the latest ``retrieved_at`` instant.

        Instants are compared as timezone-aware timestamps. Every candidate
        is fully verified, so one corrupted entry makes this fail with
        ``ValueError`` instead of being skipped. Ties between different
        snapshots at the same instant are ambiguous and raise ``ValueError``.
        A missing entry raises ``FileNotFoundError``, listing the periods
        cached for ``ticker`` when there are any.
        """
        keys = self.entries(ticker, period)
        if not keys:
            periods = sorted({key[1] for key in self.entries(ticker)})
            if periods:
                raise FileNotFoundError(
                    f"No cached snapshot for {ticker} ({period}) in {self.directory}; "
                    f"available periods for {ticker}: {', '.join(periods)} "
                    f"(select one with --period).")
            raise FileNotFoundError(
                f"No cached snapshot for {ticker} ({period}) in {self.directory}; "
                f"run once online with --cache-dir to populate it.")
        snapshots = [self.load(*key) for key in keys]
        newest = max(pd.Timestamp(item["retrieved_at"]) for item in snapshots)
        best = [item for item in snapshots if pd.Timestamp(item["retrieved_at"]) == newest]
        if len({item["sha256"] for item in best}) > 1:
            raise ValueError(f"Ambiguous cached snapshots for {ticker} ({period}): "
                             f"different data retrieved at the same instant {newest}.")
        return best[0]


def _readable(part: str) -> str:
    return quote(part, safe="")[:_READABLE_CHARS]


def _key(ticker: Any, period: Any, retrieved_at: Any) -> tuple[str, str, str]:
    if not isinstance(ticker, str) or not ticker:
        raise ValueError("ticker must be a nonempty string.")
    if not isinstance(period, str) or not period:
        raise ValueError("period must be a nonempty string.")
    try:
        timestamp = pd.Timestamp(retrieved_at)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid retrieved_at {retrieved_at!r}: {exc}") from exc
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("retrieved_at must include a timezone.")
    return ticker, period, timestamp.isoformat()


def _verify(snapshot: Any, *, where: str) -> None:
    # Imported lazily: simulation.report imports calibration modules.
    from simulation.report import prices_from_snapshot

    if not isinstance(snapshot, Mapping):
        raise ValueError(f"Invalid {where}: require a mapping.")
    try:
        prices_from_snapshot(snapshot)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid {where}: malformed snapshot ({exc!r}).") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid {where}: {exc}") from exc
    _key(snapshot["ticker"], snapshot["requested_period"], snapshot["retrieved_at"])
    if not isinstance(snapshot["source"], str) or snapshot["source"] not in KNOWN_SOURCES:
        raise ValueError(f"Invalid {where}: unknown source {snapshot['source']!r}; "
                         f"expected one of {sorted(KNOWN_SOURCES)}.")


def _serialize(snapshot: Mapping[str, Any]) -> bytes:
    try:
        text = json.dumps(snapshot, allow_nan=False, sort_keys=True, indent=2,
                          ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Snapshot is not JSON serializable: {exc}") from exc
    return (text + "\n").encode("ascii")


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cached snapshot {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Cached snapshot {path} is not a JSON object.")
    return data


def _existing(target: Path, payload: bytes) -> Path:
    if target.read_bytes() == payload:
        return target
    raise FileExistsError(f"Cached snapshot {target} already exists with different "
                          f"content; refusing to overwrite it.")
