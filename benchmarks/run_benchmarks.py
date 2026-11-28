"""Reproducible time and peak-memory benchmarks for the simulators (plan E8.1).

Usage (from the repository root)::

    python benchmarks/run_benchmarks.py --list
    python benchmarks/run_benchmarks.py --case gbm_paths_none
    python benchmarks/run_benchmarks.py --case all --repeats 5
    python benchmarks/run_benchmarks.py --case all --smoke   # tiny sizes, 1 repeat

What is measured, per case (one case at a time, sequentially, in this process):

* **Time**: ``time.perf_counter`` around one call of the case, which
  constructs a fresh simulator with the same seed (the same work every
  repeat) and samples; construction is included but costs ~0.1 ms, far below
  every measured median. One untimed warm-up call precedes ``--repeats``
  timed calls. Reported: median, min, max, interquartile range (the full
  range when ``repeats < 4``) and sample standard deviation, in seconds.
* **Peak memory**: one extra call under ``tracemalloc`` (not timed, because
  tracing slows allocation). ``tracemalloc`` sees the Python and NumPy
  allocations (NumPy registers its data buffers), not the full process RSS,
  BLAS/OpenMP thread buffers or allocator fragmentation.
* **Estimated bytes**: the case's array-storage estimate, computed *before*
  any simulation and compared with ``BaseStochasticSimulator.MAX_WORKING_BYTES``
  (256 MiB); a case above the budget is refused, not run.

Sizes are fixed per case and recorded in the output (``config``). The output
is a JSON file with the environment (Python, NumPy, SciPy, CPU, thread
variables, git commit), the configuration, the seed and the RNG convention.
The destination must not exist (it is opened with mode ``"x"``): results are
never overwritten. The default destination is
``benchmarks/results/<UTC timestamp>-<case>.json``.

These scripts are not part of the test suite or CI. Timings depend on the
machine, the number of threads and system load; run nothing else heavy at the
same time (AGENTS.md: one benchmark at a time).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from simulation.base import BaseStochasticSimulator  # noqa: E402
from simulation.garch import _TERMINAL_WORK_VECTORS as GARCH_TERMINAL_VECTORS  # noqa: E402
from simulation.garch import GarchTSimulator  # noqa: E402
from simulation.gbm import GbmSimulator  # noqa: E402
from simulation.heston import _WORK_VECTORS as HESTON_WORK_VECTORS  # noqa: E402
from simulation.heston import HestonSimulator  # noqa: E402
from simulation.jump_diffusion import KouJumpSimulator, MertonJumpSimulator  # noqa: E402
from simulation.multi_asset import MultiAssetGbmSimulator  # noqa: E402
from simulation.variance_reduction import qmc_sobol_bytes  # noqa: E402

SCHEMA = "e8-benchmark-v1"
SEED = 20261128
BUDGET = BaseStochasticSimulator.MAX_WORKING_BYTES

# Common model parameters (annual units unless stated).
S0 = 100.0
HORIZON = 1.0
GBM: dict[str, Any] = {"mu": 0.05, "sigma": 0.2}
MERTON: dict[str, Any] = {"mu": 0.05, "sigma": 0.2, "jump_intensity": 1.0, "jump_mean": -0.1,
          "jump_std": 0.15}
KOU: dict[str, Any] = {"mu": 0.05, "sigma": 0.2, "jump_intensity": 1.0, "p_up": 0.4,
       "eta_up": 10.0, "eta_down": 5.0}
HESTON: dict[str, Any] = {"mu": 0.05, "v0": 0.04, "kappa": 1.5, "theta": 0.04, "xi": 0.5,
          "rho": -0.7}
# Daily decimal units (mu = daily log-return location, omega daily variance).
GARCH: dict[str, Any] = {"mu": 2e-4, "omega": 2e-6, "alpha": 0.08, "beta": 0.9, "nu": 6.0}
MULTI_CORR = 0.3

# Full-size dimensions (chosen so every estimate fits the 256 MiB budget).
PATH_STEPS = 252
PATH_SIMS = 65_536            # 2^16: also R=16 scrambles x N=4096 for QMC
TERMINAL_SIMS = 1_048_576     # exact terminal laws (8 MiB output)
STREAM_SIMS = 65_536          # streamed terminals of path-dependent models
STREAM_BATCH = 16_384
MULTI_ASSETS = 4
MULTI_PATH_SIMS = 16_384
MULTI_TERMINAL_SIMS = 262_144


@dataclass
class Case:
    name: str
    description: str
    config: dict[str, Any]
    estimate: Callable[[dict[str, Any]], int]
    run: Callable[[dict[str, Any]], Any]
    estimate_note: str
    available: Callable[[], bool] = field(default=lambda: True)


# --------------------------------------------------------------- builders
def _gbm(c: dict[str, Any]) -> GbmSimulator:
    return GbmSimulator(S0, HORIZON, c["steps"], c["n_sims"], c["seed"], **GBM,
                        df=c.get("df"))


def _merton(c: dict[str, Any]) -> MertonJumpSimulator:
    return MertonJumpSimulator(S0, HORIZON, c["steps"], c["n_sims"], c["seed"], **MERTON)


def _kou(c: dict[str, Any]) -> KouJumpSimulator:
    return KouJumpSimulator(S0, HORIZON, c["steps"], c["n_sims"], c["seed"], **KOU)


def _heston(c: dict[str, Any]) -> HestonSimulator:
    return HestonSimulator(S0, HORIZON, c["steps"], c["n_sims"], c["seed"], **HESTON,
                           scheme=c["scheme"])


def _garch(c: dict[str, Any]) -> GarchTSimulator:
    return GarchTSimulator.from_days(S0, c["steps"], c["n_sims"], c["seed"], **GARCH)


def _multi(c: dict[str, Any]) -> MultiAssetGbmSimulator:
    k = c["n_assets"]
    corr = np.full((k, k), MULTI_CORR)
    np.fill_diagonal(corr, 1.0)
    return MultiAssetGbmSimulator(np.full(k, S0), HORIZON, c["steps"], c["n_sims"],
                                  c["seed"], mu=np.full(k, GBM["mu"]),
                                  sigma=np.full(k, GBM["sigma"]), correlation=corr)


# --------------------------------------------------------------- estimates
def _paths_bytes(c: dict[str, Any], temporaries: int = 0) -> int:
    return 8 * (c["steps"] + 1) * c["n_sims"] + 8 * temporaries * c["steps"] * c["n_sims"]


def _est_qmc(c: dict[str, Any]) -> int:
    points = c["n_sims"] // c["qmc_scrambles"]
    return (_paths_bytes(c) + qmc_sobol_bytes(c["steps"], points)
            + 512 * c["steps"] + 16 * points)


def _est_jump_paths(c: dict[str, Any]) -> int:
    # Output plus <= 6 scratch vectors of a 65_536-element chunk.
    return _paths_bytes(c) + 8 * 6 * min(65_536, c["steps"] * c["n_sims"])


def _est_jump_terminal(c: dict[str, Any]) -> int:
    return 8 * c["n_sims"] + 8 * 6 * min(c["batch_size"], c["n_sims"])


def _est_heston_paths(c: dict[str, Any]) -> int:
    return _heston(c).required_bytes()


def _est_heston_terminal(c: dict[str, Any]) -> int:
    return 8 * c["n_sims"] + 8 * HESTON_WORK_VECTORS * min(c["batch_size"], c["n_sims"])


def _est_garch_paths(c: dict[str, Any]) -> int:
    return _garch(c)._required_bytes(False)


def _est_garch_terminal(c: dict[str, Any]) -> int:
    # Same check as GarchTSimulator.generate_terminal: output + _TERMINAL_WORK_VECTORS
    # vectors of one batch.
    return 8 * c["n_sims"] + 8 * GARCH_TERMINAL_VECTORS * min(c["batch_size"], c["n_sims"])


def _has_garch_terminal() -> bool:
    return hasattr(GarchTSimulator, "generate_terminal")


# --------------------------------------------------------------- registry
def _cases() -> list[Case]:
    p = {"steps": PATH_STEPS, "n_sims": PATH_SIMS, "seed": SEED}
    t = {"steps": 1, "n_sims": TERMINAL_SIMS, "seed": SEED, "batch_size": 10_000}
    st = {"steps": PATH_STEPS, "n_sims": STREAM_SIMS, "seed": SEED,
          "batch_size": STREAM_BATCH}
    cases = [
        Case("gbm_paths_none", "GbmSimulator.generate_paths (normal, exact)",
             dict(p), _paths_bytes, lambda c: _gbm(c).generate_paths(),
             "output (steps+1)*n float64; normal shocks drawn into the output"),
        Case("gbm_paths_t", "GbmSimulator.generate_paths(dist_type='t_student', df=5)",
             dict(p, df=5.0), lambda c: _paths_bytes(c, 1),
             lambda c: _gbm(c).generate_paths("t_student"),
             "output + one (steps, n) t-shock matrix (NumPy standard_t)"),
        Case("gbm_paths_antithetic", "GbmSimulator.generate_paths(variance_reduction='antithetic')",
             dict(p), _paths_bytes,
             lambda c: _gbm(c).generate_paths(variance_reduction="antithetic"),
             "output only"),
        Case("gbm_paths_qmc", "GbmSimulator.generate_paths(variance_reduction='qmc', R=16)",
             dict(p, qmc_scrambles=16), _est_qmc,
             lambda c: _gbm(c).generate_paths(variance_reduction="qmc",
                                              qmc_scrambles=c["qmc_scrambles"]),
             "output + SciPy Sobol peak (qmc_sobol_bytes) + bridge plan + 2 N rows"),
        Case("gbm_terminal_none", "GbmSimulator.generate_terminal (exact)",
             dict(t), lambda c: 8 * c["n_sims"],
             lambda c: _gbm(c).generate_terminal(batch_size=c["batch_size"]),
             "8*n_sims output"),
        Case("gbm_terminal_antithetic", "GbmSimulator.generate_terminal(antithetic)",
             dict(t), lambda c: 8 * c["n_sims"],
             lambda c: _gbm(c).generate_terminal(batch_size=c["batch_size"],
                                                 variance_reduction="antithetic"),
             "8*n_sims output"),
        Case("gbm_terminal_qmc", "GbmSimulator.generate_terminal(qmc, R=16)",
             dict(t, qmc_scrambles=16),
             lambda c: 8 * c["n_sims"] + 16 * (c["n_sims"] // c["qmc_scrambles"]),
             lambda c: _gbm(c).generate_terminal(variance_reduction="qmc",
                                                 qmc_scrambles=c["qmc_scrambles"]),
             "8*n_sims + 16*N"),
        Case("merton_paths", "MertonJumpSimulator.generate_paths (exact on grid)",
             dict(p), _est_jump_paths, lambda c: _merton(c).generate_paths(),
             "output + 6 chunk scratch vectors"),
        Case("kou_paths", "KouJumpSimulator.generate_paths (exact on grid)",
             dict(p), _est_jump_paths, lambda c: _kou(c).generate_paths(),
             "output + 6 chunk scratch vectors"),
        Case("merton_terminal", "MertonJumpSimulator.generate_terminal (exact)",
             dict(t), _est_jump_terminal,
             lambda c: _merton(c).generate_terminal(batch_size=c["batch_size"]),
             "8*n_sims + 6 batch scratch vectors"),
        Case("kou_terminal", "KouJumpSimulator.generate_terminal (exact)",
             dict(t), _est_jump_terminal,
             lambda c: _kou(c).generate_terminal(batch_size=c["batch_size"]),
             "8*n_sims + 6 batch scratch vectors"),
    ]
    for scheme, tag in (("andersen_qe", "qe"), ("full_truncation", "ft")):
        cases.append(Case(
            f"heston_{tag}_paths", f"HestonSimulator.generate_paths ({scheme})",
            dict(p, scheme=scheme), _est_heston_paths,
            lambda c: _heston(c).generate_paths(),
            "HestonSimulator.required_bytes(): output + 32 work vectors of n"))
        cases.append(Case(
            f"heston_{tag}_terminal", f"HestonSimulator.generate_terminal ({scheme}), streamed",
            dict(st, scheme=scheme), _est_heston_terminal,
            lambda c: _heston(c).generate_terminal(batch_size=c["batch_size"]),
            "8*n_sims + 32 work vectors of batch_size"))
    cases.append(Case(
        "heston_qe_terminal_steps1008",
        "HestonSimulator.generate_terminal (andersen_qe), 4x steps: memory must not grow",
        dict(st, steps=4 * PATH_STEPS, scheme="andersen_qe"), _est_heston_terminal,
        lambda c: _heston(c).generate_terminal(batch_size=c["batch_size"]),
        "8*n_sims + 32 work vectors of batch_size (independent of steps)"))
    cases.append(Case(
        "garch_paths", "GarchTSimulator.generate_paths (daily GARCH(1,1)-t)",
        dict(p), _est_garch_paths, lambda c: _garch(c).generate_paths(),
        "GarchTSimulator._required_bytes(False): output + bool mask + 8 vectors"))
    cases.append(Case(
        "garch_paths_last_row", "GarchTSimulator.generate_paths()[-1] (terminal via full paths)",
        dict(st, batch_size=None), _est_garch_paths,
        lambda c: _garch(c).generate_paths()[-1].copy(),
        "same as garch_paths: the full matrix is needed to read the last row"))
    for steps, suffix in ((PATH_STEPS, ""), (4 * PATH_STEPS, "_steps1008")):
        cases.append(Case(
            f"garch_terminal{suffix}", "GarchTSimulator.generate_terminal (streamed, E8.2)",
            dict(st, steps=steps), _est_garch_terminal,
            lambda c: _garch(c).generate_terminal(batch_size=c["batch_size"]),
            "8*n_sims + _TERMINAL_WORK_VECTORS (9) vectors of batch_size (independent of steps)",
            available=_has_garch_terminal))
    m = {"steps": PATH_STEPS, "n_sims": MULTI_PATH_SIMS, "n_assets": MULTI_ASSETS,
         "seed": SEED}
    cases.append(Case(
        "multi_asset_paths", "MultiAssetGbmSimulator.generate_paths (exact, 4 assets)",
        m, lambda c: _multi(c).path_bytes(), lambda c: _multi(c).generate_paths(),
        "path_bytes(): output (steps+1)*n*k + 2 per-step blocks + factors + ufunc buffers"))
    mt = dict(m, n_sims=MULTI_TERMINAL_SIMS, steps=1, batch_size=10_000)
    cases.append(Case(
        "multi_asset_terminal", "MultiAssetGbmSimulator.generate_terminal (exact, 4 assets)",
        mt, lambda c: _multi(c).terminal_bytes(c["batch_size"]),
        lambda c: _multi(c).generate_terminal(batch_size=c["batch_size"]),
        "terminal_bytes(batch): output + one shock batch + factors + ufunc buffers"))
    return cases


def _smoke(config: dict[str, Any]) -> dict[str, Any]:
    """Tiny version of a configuration (for the smoke test)."""
    c = dict(config)
    if "steps" in c and c["steps"] > 1:
        c["steps"] = 4
    if "qmc_scrambles" in c:
        c["qmc_scrambles"] = 2
        c["n_sims"] = 2 * 8
    else:
        c["n_sims"] = 64 if c.get("n_assets") is None else 16
    if c.get("batch_size"):
        c["batch_size"] = 16
    return c


# --------------------------------------------------------------- environment
def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, timeout=10, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment() -> dict[str, Any]:
    threads = {k: os.environ.get(k) for k in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    try:
        affinity: int | None = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = None
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": affinity,
        "thread_env": threads,
        "numpy_bufsize": int(np.getbufsize()),
        "git_commit": _git_commit(),
        "rng": "NumPy default_rng/PCG64 (per-simulator SeedSequence streams); "
               "QMC: scipy.stats.qmc.Sobol scrambled",
        "timer": "time.perf_counter",
        "memory_tool": "tracemalloc (Python/NumPy allocations; not RSS)",
    }


# --------------------------------------------------------------- measurement
def _summary(times: list[float]) -> dict[str, float]:
    ordered = sorted(times)
    if len(ordered) >= 4:
        q = statistics.quantiles(ordered, n=4, method="inclusive")
        iqr = q[2] - q[0]
    else:
        iqr = ordered[-1] - ordered[0]
    return {
        "median_s": statistics.median(ordered),
        "min_s": ordered[0],
        "max_s": ordered[-1],
        "iqr_s": iqr,
        "stdev_s": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
    }


def run_case(case: Case, repeats: int, smoke: bool) -> dict[str, Any]:
    config = _smoke(case.config) if smoke else dict(case.config)
    estimate = int(case.estimate(config))
    record: dict[str, Any] = {
        "case": case.name, "description": case.description, "config": config,
        "seed": config.get("seed"), "estimated_bytes": estimate,
        "estimate_note": case.estimate_note, "budget_bytes": BUDGET,
    }
    if estimate > BUDGET:
        record["status"] = "refused_over_budget"
        return record
    gc.collect()
    result = case.run(config)  # warm-up (untimed)
    shape = list(np.shape(result))
    finite = bool(np.isfinite(result).all())
    del result
    times = []
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        out = case.run(config)
        times.append(time.perf_counter() - start)
        del out
    gc.collect()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        out = case.run(config)
        peak = tracemalloc.get_traced_memory()[1] - base
        out_bytes = int(np.asarray(out).nbytes)
        del out
    finally:
        tracemalloc.stop()
    n_elem = config["n_sims"] * max(config.get("steps", 1), 1) * config.get("n_assets", 1)
    summary = _summary(times)
    record.update({
        "status": "ok", "output_shape": shape, "output_finite": finite,
        "output_bytes": out_bytes, "repeats": repeats, "times_s": times,
        **summary,
        "ns_per_path_step": 1e9 * summary["median_s"] / n_elem,
        "tracemalloc_peak_bytes": int(peak),
        "peak_over_estimate": peak / estimate if estimate else None,
    })
    return record


def default_destination(case: str) -> Path:
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return ROOT / "benchmarks" / "results" / f"{stamp}-{case}.json"


def main(argv: list[str] | None = None) -> int:
    cases = {c.name: c for c in _cases()}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--case", default=None,
                        help="case name, or 'all' (run sequentially)")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--smoke", action="store_true",
                        help="tiny sizes for a functional check (timings meaningless)")
    parser.add_argument("--output", type=Path, default=None,
                        help="new JSON file (must not exist)")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    if args.list or args.case is None:
        for c in cases.values():
            flag = "" if c.available() else "  [unavailable]"
            print(f"{c.name:32s} {c.description}{flag}")
        return 0
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.case == "all":
        selected = [c for c in cases.values() if c.available()]
        skipped = [c.name for c in cases.values() if not c.available()]
    elif args.case in cases:
        if not cases[args.case].available():
            parser.error(f"case {args.case!r} is not available in this checkout")
        selected, skipped = [cases[args.case]], []
    else:
        parser.error(f"unknown case {args.case!r}; use --list")
    dest = args.output or default_destination(args.case)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        parser.error(f"{dest} exists; results are never overwritten")
    started = _dt.datetime.now(_dt.timezone.utc).isoformat()
    results = []
    for case in selected:
        print(f"running {case.name} ...", file=sys.stderr, flush=True)
        try:
            rec = run_case(case, 1 if args.smoke else args.repeats, args.smoke)
        except Exception as exc:  # keep the other cases' results
            rec = {"case": case.name, "status": "error",
                   "error": f"{type(exc).__name__}: {exc}"}
        results.append(rec)
        if rec["status"] == "ok":
            print(f"  median {rec['median_s']:.4f} s  peak "
                  f"{rec['tracemalloc_peak_bytes'] / 2**20:.1f} MiB  est "
                  f"{rec['estimated_bytes'] / 2**20:.1f} MiB", file=sys.stderr, flush=True)
        else:
            print(f"  {rec['status']}", file=sys.stderr, flush=True)
    report = {
        "schema": SCHEMA, "started_utc": started,
        "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "smoke": bool(args.smoke), "environment": environment(),
        "model_parameters": {"s0": S0, "horizon_years": HORIZON, "gbm": GBM,
                             "merton": MERTON, "kou": KOU, "heston": HESTON,
                             "garch_daily": GARCH, "multi_asset_correlation": MULTI_CORR},
        "skipped_unavailable": skipped, "results": results,
    }
    with open(dest, "x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(str(dest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
