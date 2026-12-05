"""Offline tests of calibration.cache.SnapshotCache (no network, tmp_path only)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from calibration.cache import SnapshotCache
from simulation.report import historical_snapshot

PERIOD = "3y"


def _snapshot(ticker="PETR4.SA", period=PERIOD, retrieved_at="2024-05-01T12:00:00+00:00",
              closes=(10.0, 10.5, 10.25)):
    prices = pd.Series(closes, index=pd.date_range("2024-01-01", periods=len(closes)))
    return historical_snapshot(prices, ticker=ticker, period=period,
                               retrieved_at=retrieved_at)


@pytest.mark.parametrize("module", ["calibration.cache", "calibration.providers"])
def test_modules_do_not_import_yfinance(module):
    # Fresh interpreter: other tests may already have imported yfinance.
    code = (f"import sys, {module}, simulation.report; "
            "bad = [m for m in ('yfinance', 'calibration.data') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0


def test_round_trip_verifies_hash(tmp_path):
    snap = _snapshot()
    cache = SnapshotCache(tmp_path / "cache")
    assert not (tmp_path / "cache").exists()  # created only on store
    path = cache.store(snap)
    assert path.parent == tmp_path / "cache"
    loaded = cache.load(snap["ticker"], PERIOD, snap["retrieved_at"])
    assert loaded == snap
    text = path.read_text()
    assert json.loads(text) == snap and "NaN" not in text
    assert cache.entries() == [(snap["ticker"], PERIOD, snap["retrieved_at"])]


def test_load_accepts_equivalent_timestamp_object(tmp_path):
    snap = _snapshot()
    cache = SnapshotCache(tmp_path)
    cache.store(snap)
    assert cache.load(snap["ticker"], PERIOD, pd.Timestamp(snap["retrieved_at"])) == snap


def test_store_rejects_invalid_snapshots(tmp_path):
    cache = SnapshotCache(tmp_path / "c")
    bad = _snapshot()
    bad["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum mismatch"):
        cache.store(bad)
    bad = _snapshot()
    bad["count"] = 99
    with pytest.raises(ValueError, match="metadata mismatch"):
        cache.store(bad)
    with pytest.raises(ValueError, match="malformed"):
        cache.store({"ticker": "X"})
    assert not (tmp_path / "c").exists()


def test_tampered_hash_rejected_on_load(tmp_path):
    snap = _snapshot()
    cache = SnapshotCache(tmp_path)
    path = cache.store(snap)
    data = json.loads(path.read_text())
    data["observations"][0]["close"] = 11.0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum mismatch"):
        cache.load(snap["ticker"], PERIOD, snap["retrieved_at"])
    with pytest.raises(ValueError, match="checksum mismatch"):
        cache.latest(snap["ticker"], PERIOD)


def test_tampered_metadata_rejected_on_load(tmp_path):
    snap = _snapshot()
    cache = SnapshotCache(tmp_path)
    path = cache.store(snap)
    data = json.loads(path.read_text())
    data["count"] = 4  # sha256 covers observations only; metadata are rebuilt
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="metadata mismatch"):
        cache.load(snap["ticker"], PERIOD, snap["retrieved_at"])


def test_entry_moved_under_another_key_rejected(tmp_path):
    cache = SnapshotCache(tmp_path)
    a = _snapshot(ticker="AAA")
    b = _snapshot(ticker="BBB", closes=(1.0, 2.0, 3.0))
    path_a = cache.store(a)
    path_b = cache.store(b)
    path_a.write_bytes(path_b.read_bytes())  # valid snapshot, wrong file
    with pytest.raises(ValueError, match="mismatch"):
        cache.load("AAA", PERIOD, a["retrieved_at"])
    with pytest.raises(ValueError, match="wrong name"):
        cache.latest("AAA", PERIOD)


def test_existing_entry_is_never_overwritten(tmp_path):
    cache = SnapshotCache(tmp_path)
    original = _snapshot()
    path = cache.store(original)
    before = path.read_bytes()
    other = _snapshot(closes=(20.0, 21.0, 22.0))  # same key, different data
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        cache.store(other)
    assert path.read_bytes() == before
    assert cache.load(original["ticker"], PERIOD, original["retrieved_at"]) == original
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]  # no temp left


def test_identical_store_is_idempotent(tmp_path):
    cache = SnapshotCache(tmp_path)
    snap = _snapshot()
    first = cache.store(snap)
    mtime = first.stat().st_mtime_ns
    assert cache.store(dict(snap)) == first
    assert first.stat().st_mtime_ns == mtime
    assert len(list(tmp_path.iterdir())) == 1


def test_store_falls_back_when_hard_links_unsupported(tmp_path, monkeypatch):
    import calibration.cache as module

    def no_link(*args, **kwargs):
        raise PermissionError("hard links unsupported")

    monkeypatch.setattr(module.os, "link", no_link)
    cache = SnapshotCache(tmp_path)
    snap = _snapshot()
    path = cache.store(snap)
    assert cache.store(snap) == path
    with pytest.raises(FileExistsError):
        cache.store(_snapshot(closes=(5.0, 6.0, 7.0)))
    assert cache.load(snap["ticker"], PERIOD, snap["retrieved_at"]) == snap
    assert len(list(tmp_path.iterdir())) == 1


def test_latest_compares_instants_across_timezones(tmp_path):
    cache = SnapshotCache(tmp_path)
    # 09:00-05:00 == 14:00Z is later than 15:00+02:00 == 13:00Z, although
    # the string "...T15:00..." sorts after "...T09:00...".
    earlier = _snapshot(retrieved_at="2024-05-01T15:00:00+02:00", closes=(1.0, 2.0, 3.0))
    later = _snapshot(retrieved_at="2024-05-01T09:00:00-05:00", closes=(4.0, 5.0, 6.0))
    other_period = _snapshot(period="5y", retrieved_at="2024-06-01T00:00:00+00:00")
    other_ticker = _snapshot(ticker="VALE3.SA", retrieved_at="2024-06-01T00:00:00+00:00")
    for snap in (later, earlier, other_period, other_ticker):
        cache.store(snap)
    assert cache.latest("PETR4.SA", PERIOD) == later
    assert len(cache.entries("PETR4.SA")) == 3
    assert len(cache.entries(period=PERIOD)) == 3
    assert cache.entries("PETR4.SA", PERIOD) == sorted(
        [("PETR4.SA", PERIOD, earlier["retrieved_at"]),
         ("PETR4.SA", PERIOD, later["retrieved_at"])])


def test_latest_ambiguous_tie_rejected(tmp_path):
    cache = SnapshotCache(tmp_path)
    cache.store(_snapshot(retrieved_at="2024-05-01T12:00:00+00:00"))
    cache.store(_snapshot(retrieved_at="2024-05-01T14:00:00+02:00", closes=(7.0, 8.0, 9.0)))
    with pytest.raises(ValueError, match="Ambiguous"):
        cache.latest("PETR4.SA", PERIOD)


def test_latest_empty_cache(tmp_path):
    missing = tmp_path / "nowhere"
    with pytest.raises(FileNotFoundError, match="run once online with --cache-dir"):
        SnapshotCache(missing).latest("PETR4.SA", PERIOD)
    assert not missing.exists()
    cache = SnapshotCache(tmp_path)
    cache.store(_snapshot(ticker="OTHER"))
    with pytest.raises(FileNotFoundError, match=r"No cached snapshot for PETR4.SA \(3y\)"):
        cache.latest("PETR4.SA", PERIOD)


def test_load_missing_entry(tmp_path):
    with pytest.raises(FileNotFoundError, match="No cached snapshot"):
        SnapshotCache(tmp_path).load("PETR4.SA", PERIOD, "2024-05-01T12:00:00+00:00")


def test_corrupt_json_makes_latest_fail(tmp_path):
    cache = SnapshotCache(tmp_path)
    path = cache.store(_snapshot())
    path.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        cache.latest("PETR4.SA", PERIOD)


@pytest.mark.parametrize("bad", ["2024-05-01T12:00:00", "not a date", None])
def test_retrieved_at_requires_timezone(tmp_path, bad):
    with pytest.raises(ValueError):
        SnapshotCache(tmp_path).load("PETR4.SA", PERIOD, bad)


def test_dangerous_tickers_stay_inside_and_do_not_collide(tmp_path):
    root = tmp_path / "cache"
    cache = SnapshotCache(root)
    tickers = ["../x", "A/B", "A_B", "a", "A", "..", ".", "C:D", "a b", "a%20b",
               "ação", "acao", "\\..\\y", "x" * 300]
    paths = {}
    for i, ticker in enumerate(tickers):
        snap = _snapshot(ticker=ticker, closes=(1.0 + i, 2.0 + i, 3.0 + i))
        path = cache.store(snap)
        assert path.parent == root and path.resolve().parent == root.resolve()
        assert len(path.name) < 255
        paths[ticker] = path
    # Distinct names even when compared case-insensitively.
    assert len({p.name.lower() for p in paths.values()}) == len(tickers)
    assert sorted(p.name for p in root.iterdir()) == sorted(p.name for p in paths.values())
    assert not (tmp_path / "x").exists() and not list(tmp_path.glob("*.json"))
    for i, ticker in enumerate(tickers):
        loaded = cache.load(ticker, PERIOD, "2024-05-01T12:00:00+00:00")
        assert loaded["ticker"] == ticker
        assert loaded["observations"][0]["close"] == 1.0 + i
        assert cache.latest(ticker, PERIOD)["ticker"] == ticker


def test_dangerous_period_and_timestamp_components(tmp_path):
    cache = SnapshotCache(tmp_path / "c")
    snap = _snapshot(period="../../etc", retrieved_at="2024-05-01T12:00:00.123456+05:30")
    path = cache.store(snap)
    assert path.parent == tmp_path / "c"
    assert cache.latest("PETR4.SA", "../../etc") == snap


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_stray_non_snapshot_files_are_ignored(tmp_path):
    cache = SnapshotCache(tmp_path)
    cache.store(_snapshot())
    (tmp_path / ".tmp-1-abc.tmp").write_text("partial")
    (tmp_path / "notes.txt").write_text("hello")
    assert len(cache.entries()) == 1


# -- review E7.3 regressions -------------------------------------------------
def test_latest_lists_other_cached_periods_of_the_ticker(tmp_path):
    cache = SnapshotCache(tmp_path)
    cache.store(_snapshot(period="full_file"))
    cache.store(_snapshot(period="1y", closes=(4.0, 5.0, 6.0)))
    cache.store(_snapshot(ticker="OTHER", period="5y"))
    with pytest.raises(FileNotFoundError,
                       match=r"No cached snapshot for PETR4.SA \(3y\).*available periods "
                             r"for PETR4.SA: 1y, full_file") as info:
        cache.latest("PETR4.SA", PERIOD)
    assert "5y" not in str(info.value)  # other tickers' periods are not listed


def test_invalid_file_only_blocks_keys_it_could_hold(tmp_path):
    cache = SnapshotCache(tmp_path)
    snap = _snapshot()
    cache.store(snap)
    (tmp_path / "snapshot-notes.json").write_text("{}")
    assert cache.latest("PETR4.SA", PERIOD) == snap
    assert cache.entries("PETR4.SA") == [("PETR4.SA", PERIOD, snap["retrieved_at"])]
    with pytest.raises(ValueError, match="invalid key"):
        cache.entries()  # unfiltered listing: every file is a candidate
    # Fail closed for a corrupted candidate of the requested key.
    (tmp_path / "snapshot-PETR4.SA_3y_garbage.json").write_text("{}")
    with pytest.raises(ValueError, match="invalid key"):
        cache.latest("PETR4.SA", PERIOD)
    assert cache.entries("OTHER") == []


def test_fallback_write_failure_leaves_no_partial_entry(tmp_path, monkeypatch):
    import builtins
    import errno

    import calibration.cache as module

    def no_link(*args, **kwargs):
        raise PermissionError("hard links unsupported")

    class Partial:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def write(self, data):
            self.handle.write(data[:20])
            raise OSError(errno.ENOSPC, "No space left on device")

    def disk_full_open(path, mode="r", *args, **kwargs):
        handle = builtins.open(path, mode, *args, **kwargs)
        if mode == "xb" and not Path(path).name.startswith(".tmp-"):
            return Partial(handle)
        return handle

    monkeypatch.setattr(module.os, "link", no_link)
    monkeypatch.setattr(module, "open", disk_full_open, raising=False)
    cache = SnapshotCache(tmp_path)
    snap = _snapshot()
    with pytest.raises(OSError, match="No space left"):
        cache.store(snap)
    assert list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    path = cache.store(snap)
    assert cache.load(snap["ticker"], PERIOD, snap["retrieved_at"]) == snap
    assert list(tmp_path.iterdir()) == [path]


def test_unknown_source_rejected(tmp_path):
    cache = SnapshotCache(tmp_path)
    snap = _snapshot()
    unknown = historical_snapshot(pd.Series([10.0, 10.5, 10.25],
                                            index=pd.date_range("2024-01-01", periods=3)),
                                  ticker=snap["ticker"], period=PERIOD,
                                  retrieved_at=snap["retrieved_at"], source="someone")
    with pytest.raises(ValueError, match="unknown source 'someone'"):
        cache.store(unknown)
    path = cache.store(snap)
    data = json.loads(path.read_text())
    data["source"] = "someone"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unknown source"):
        cache.load(snap["ticker"], PERIOD, snap["retrieved_at"])
