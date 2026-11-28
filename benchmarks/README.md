# Benchmarks (plan E8.1)

`run_benchmarks.py` measures wall time (`time.perf_counter`, one warm-up plus
`--repeats` timed calls; median, min, max, IQR, standard deviation) and the
`tracemalloc` peak of one extra call, for fixed, declared sizes of every
simulator: GBM paths/terminal (plain, Student-t, antithetic, QMC), Merton and
Kou, Heston (QE-M and full truncation, paths and streamed terminal), GARCH-t
(paths and streamed terminal) and the multi-asset GBM.

```sh
python benchmarks/run_benchmarks.py --list
python benchmarks/run_benchmarks.py --case heston_qe_paths
python benchmarks/run_benchmarks.py --case all --repeats 5
```

* Each case's array-storage estimate is computed **before** simulating and
  compared with `MAX_WORKING_BYTES` (256 MiB); cases above it are refused.
* Output: JSON with environment (Python, NumPy, SciPy, CPU, thread variables,
  git commit), configuration, seed and RNG convention. The destination must
  not exist; the default is `benchmarks/results/<UTC timestamp>-<case>.json`.
  `benchmarks/results/` is ignored by Git except for curated summaries.
* Run one benchmark at a time and never together with a full test suite
  (AGENTS.md). Numbers depend on the machine, thread count and load;
  `tracemalloc` counts Python/NumPy allocations, not the process RSS.
* Not part of CI or the default suite. `tests/test_benchmarks_smoke.py`
  (marker `slow`) only runs every case at tiny sizes and checks the JSON.
