"""Smoke test of benchmarks/run_benchmarks.py (plan E8.1).

Marked ``slow`` so that ``pytest -m "not slow"`` skips it. It runs every case
at tiny sizes (``--smoke``: steps <= 4, n_sims <= 64, one repeat) into a
temporary file; it checks the JSON contract, not timings. The real benchmarks
are never run by the test suite or CI.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "run_benchmarks", ROOT / "benchmarks" / "run_benchmarks.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves string annotations through sys.modules.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


@pytest.mark.slow
def test_smoke_all_cases(tmp_path: Path) -> None:
    bench = _load()
    dest = tmp_path / "smoke.json"
    assert bench.main(["--case", "all", "--smoke", "--output", str(dest)]) == 0
    report = json.loads(dest.read_text())
    assert report["schema"] == "e8-benchmark-v1" and report["smoke"] is True
    env = report["environment"]
    for key in ("python", "numpy", "scipy", "cpu_count", "thread_env", "rng"):
        assert key in env
    assert report["results"]
    for rec in report["results"]:
        assert rec["status"] == "ok", rec["case"]
        assert rec["output_finite"] and rec["repeats"] == 1
        assert rec["estimated_bytes"] <= rec["budget_bytes"]
        assert rec["min_s"] <= rec["median_s"] <= rec["max_s"]
    # Destinations are never overwritten.
    with pytest.raises(SystemExit):
        bench.main(["--case", "gbm_terminal_none", "--smoke", "--output", str(dest)])


@pytest.mark.slow
def test_full_size_estimates_fit_budget() -> None:
    bench = _load()
    for case in bench._cases():
        if case.available():
            assert case.estimate(case.config) <= bench.BUDGET, case.name
