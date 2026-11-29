"""Property-style tests of SnapshotCache: integrity, write-once and ``latest``."""

import json
import os
import random

import pandas as pd
import pytest

from calibration.cache import SnapshotCache
from simulation.report import historical_snapshot, prices_from_snapshot


def _snapshot(retrieved_at="2024-05-01T12:00:00+00:00", closes=(10.0, 10.5, 10.25),
              ticker="TEST", period="3y"):
    prices = pd.Series(closes, index=pd.date_range("2024-01-01", periods=len(closes)))
    return historical_snapshot(prices, ticker=ticker, period=period,
                               retrieved_at=retrieved_at)


def test_round_trip_is_exact_and_hash_verified(tmp_path):
    snap = _snapshot(closes=(10.0, 10.000000000000002, 1e-300, 1e300))
    cache = SnapshotCache(tmp_path / "c")
    cache.store(snap)
    loaded = cache.load("TEST", "3y", snap["retrieved_at"])
    assert loaded == snap
    pd.testing.assert_series_equal(prices_from_snapshot(loaded), prices_from_snapshot(snap))
    assert cache.latest("TEST", "3y") == snap


@pytest.mark.parametrize("field, row", [("close", 0), ("close", 2), ("date", 1)])
def test_tampered_observation_with_kept_sha256_is_rejected(tmp_path, field, row):
    snap = _snapshot()
    cache = SnapshotCache(tmp_path)
    path = cache.store(snap)
    data = json.loads(path.read_text())
    if field == "close":
        data["observations"][row]["close"] *= 1.0001
    else:
        data["observations"][row]["date"] = "2024-01-02T12:00:00"
    path.write_text(json.dumps(data))
    for read in (lambda: cache.load("TEST", "3y", snap["retrieved_at"]),
                 lambda: cache.latest("TEST", "3y")):
        with pytest.raises(ValueError, match="checksum mismatch"):
            read()
    tampered = dict(snap, observations=[dict(o) for o in snap["observations"]])
    tampered["observations"][0]["close"] = 99.0
    with pytest.raises(ValueError, match="checksum mismatch"):
        SnapshotCache(tmp_path / "other").store(tampered)
    assert not (tmp_path / "other").exists()


def test_existing_entry_is_never_overwritten(tmp_path):
    cache = SnapshotCache(tmp_path)
    original = _snapshot(closes=(10.0, 10.5, 10.25))
    path = cache.store(original)
    old = 1_000_000_000
    os.utime(path, ns=(old, old))
    before = path.read_bytes()
    different = _snapshot(closes=(20.0, 21.0, 22.0))  # same key, valid own hash
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        cache.store(different)
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == old
    assert cache.load("TEST", "3y", original["retrieved_at"]) == original
    assert [p.name for p in tmp_path.iterdir()] == [path.name]  # no temp leftovers
    # Re-storing identical content is idempotent and leaves the file untouched.
    assert cache.store(original) == path
    assert path.stat().st_mtime_ns == old


def test_latest_picks_maximum_instant_among_many(tmp_path):
    """Random instants with mixed UTC offsets: string order != instant order."""
    string_order_differs = []
    rng = random.Random(20261129)
    offsets = ["+00:00", "-05:00", "+09:00", "-03:00", "+05:30"]
    for trial in range(5):
        cache = SnapshotCache(tmp_path / f"c{trial}")
        base = pd.Timestamp("2024-05-01T00:00:00+00:00")
        instants = rng.sample(range(0, 72 * 60), 8)  # distinct minutes
        stamps = []
        for i, minutes in enumerate(instants):
            utc = base + pd.Timedelta(minutes=minutes)
            stamp = _with_offset(utc, offsets[i % len(offsets)])
            assert pd.Timestamp(stamp) == utc
            stamps.append(stamp)
        order = list(range(len(stamps)))
        rng.shuffle(order)
        for i in order:
            cache.store(_snapshot(retrieved_at=stamps[i], closes=(10.0 + i, 11.0, 12.0)))
        # Other tickers/periods never interfere.
        cache.store(_snapshot(retrieved_at="2030-01-01T00:00:00+00:00", ticker="OTHER"))
        cache.store(_snapshot(retrieved_at="2030-01-01T00:00:00+00:00", period="1y"))
        assert len(cache.entries("TEST", "3y")) == len(stamps)
        winner = max(range(len(stamps)), key=lambda i: pd.Timestamp(stamps[i]))
        best = cache.latest("TEST", "3y")
        assert pd.Timestamp(best["retrieved_at"]) == pd.Timestamp(stamps[winner])
        assert best["observations"][0]["close"] == 10.0 + winner
        # The string-wise maximum differs in at least one trial (checked below).
        if max(stamps) != stamps[winner]:
            string_order_differs.append(trial)
    assert string_order_differs, "property not exercised: strings sorted like instants"


def _with_offset(utc, offset):
    sign = 1 if offset[0] == "+" else -1
    hours, minutes = int(offset[1:3]), int(offset[4:6])
    delta = pd.Timedelta(hours=hours, minutes=minutes) * sign
    local = (utc + delta).tz_localize(None)
    return local.isoformat() + offset


def test_latest_explicit_offset_counterexample(tmp_path):
    cache = SnapshotCache(tmp_path)
    early = _snapshot(retrieved_at="2024-05-01T12:00:00+00:00", closes=(1.0, 2.0, 3.0))
    late = _snapshot(retrieved_at="2024-05-01T10:00:00-05:00", closes=(4.0, 5.0, 6.0))
    assert early["retrieved_at"] > late["retrieved_at"]  # strings disagree with instants
    cache.store(late)
    cache.store(early)
    assert cache.latest("TEST", "3y") == late


def test_latest_same_instant_different_data_is_ambiguous(tmp_path):
    cache = SnapshotCache(tmp_path)
    cache.store(_snapshot(retrieved_at="2024-05-01T12:00:00+00:00", closes=(1.0, 2.0, 3.0)))
    cache.store(_snapshot(retrieved_at="2024-05-01T07:00:00-05:00", closes=(4.0, 5.0, 6.0)))
    with pytest.raises(ValueError, match="Ambiguous"):
        cache.latest("TEST", "3y")
