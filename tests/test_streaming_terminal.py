"""Law, determinism and memory tests of the streamed ``generate_terminal`` (E8.2).

Targets: ``GarchTSimulator.generate_terminal(batch_size=...)`` and
``HestonSimulator.generate_terminal(batch_size=...)`` (schemes
``"andersen_qe"`` with martingale correction and ``"full_truncation"``).

1. **Law.** The streamed terminal sample uses many batches (``n = 40_000``,
   ``batch = 3_000``, not a divisor of ``n``: 13 full batches and a last one
   of 1_000 paths) and is compared with ``generate_paths()[-1]`` of an
   instance with a DIFFERENT seed, so the two samples are independent.
   Statistic: ``y = ln(S_T / s0)``.

   * Two-sample mean difference: ``|ybar_a - ybar_b| <= 4 SE`` with
     ``SE = sqrt(s_a^2/n_a + s_b^2/n_b)``.
   * Two-sample variance difference: ``|s_a^2 - s_b^2| <= 4 SE`` with the
     asymptotic ``Var(s^2) ~ (m4 - s^4)/n`` (sample fourth central moment
     ``m4``; it is finite for the parameters below, see each section).
   * Two-sample Kolmogorov-Smirnov (``scipy.stats.ks_2samp``) with ``p > 1e-3``
     (plan section 2.5).

   ``k = 4``: false alarm ~6e-5 per assertion under asymptotic normality.
   With ``n = 40_000`` per sample the SE of the mean difference is about
   ``0.7 %`` of one standard deviation of ``y``, so a law defect at the level
   of a few percent of a standard deviation (e.g. a lost or duplicated step,
   a batch restarted with a wrong state) is detected.

   Independent theory is also checked (4 SE, streamed sample only):

   * GARCH-t: ``E[ln(S_T/s0)] = steps * mu`` exactly (``e_t`` has mean 0) and
     ``Var[ln(S_T/s0)] = sum_{t=1..steps} E[h_t]`` (martingale differences are
     uncorrelated), ``E[h_t] = s2inf + (alpha + beta)^{t-1} (h0 - s2inf)``,
     ``s2inf = omega / (1 - alpha - beta)``. ``E[S_T]`` is infinite with t
     innovations, so price means are never compared. Fourth moment of
     ``ln S_T``: needs ``E[h^2] < inf``, i.e.
     ``beta^2 + 2 alpha beta + alpha^2 kappa_z < 1`` with
     ``kappa_z = 3 + 6/(nu - 4)``; here 0.81 + 0.09 + 0.0025 * 4.5 = 0.911.
   * Heston: ``E[S_T] = s0 e^{mu T}`` exactly for both schemes (QE-M and
     log-Euler are discrete martingales; module docstring of
     ``simulation.heston``). ``rho < 0`` keeps ``A = K2 + K4/2 <= 0`` so the
     QE martingale correction is always defined. The variance of ``S_T`` is
     finite for these parameters (no moment explosion of order 2 at T = 1
     with rho = -0.7).

2. **Determinism.** Same seed and same ``batch_size`` give identical arrays.
   Different ``batch_size`` values carry no equality promise (plan section
   2.3), so only the law-level checks above apply to them.

3. **Memory** (``tracemalloc``; state saved/restored as in
   ``tests/test_heston.py``). For the same ``n`` and batch, the peak of
   ``generate_terminal`` must not grow with ``steps``:
   ``peak(200) <= 1.10 * peak(10) + 64 KiB``. Justification: a per-step
   leak of one batch vector (``8 * 2000`` B) would add ~3 MB over 190 extra
   steps, and keeping a ``(steps + 1, n)`` matrix would add ~32 MB; the
   10 % + 64 KiB slack (4 batch vectors) only absorbs allocator/tracemalloc
   bookkeeping and Python object noise. The peak must also stay under the
   documented budget ``8 n + 8 * _WORK_VECTORS * batch`` (constants imported
   from the modules).

Sizes: at most 40_000 x 25 price matrices (8 MB) and 40_000 terminal values;
the whole file runs in a few seconds.
"""

from __future__ import annotations

import math
import tracemalloc
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pytest
from scipy import stats

import simulation.garch as garch_module
import simulation.heston as heston_module
from simulation.garch import GarchTSimulator
from simulation.heston import HestonSimulator

S0 = 100.0
K_SE = 4.0
KS_P_MIN = 1e-3
N_LAW = 40_000
BATCH_LAW = 3_000          # 40_000 = 13 * 3_000 + 1_000: last batch is partial
SEED_STREAM = 20261128
SEED_PATHS = 20261129      # different seed -> independent sample

# GARCH-t (daily units): mu log-return location per day, omega/h0 daily
# variances. h0 = 2 * s2inf makes E[h_t] non-constant in t.
GARCH = dict(mu=3e-4, omega=2e-6, alpha=0.05, beta=0.90, nu=8.0)
GARCH_S2INF = GARCH["omega"] / (1.0 - GARCH["alpha"] - GARCH["beta"])
GARCH_H0 = 2.0 * GARCH_S2INF
GARCH_DAYS = 20

# Heston (years; mu, kappa, v, theta, xi in 1/year). Feller is violated
# (2 kappa theta = 0.12 < xi^2 = 0.25), which exercises the QE exponential
# branch and the full-truncation floor.
HESTON = dict(mu=0.05, v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7)
HESTON_T = 1.0
HESTON_STEPS = 24
SCHEMES = ("andersen_qe", "full_truncation")


# ---------------------------------------------------------------- helpers
def _garch(n: int, seed: int, days: int = GARCH_DAYS) -> GarchTSimulator:
    return GarchTSimulator.from_days(S0, days, n, seed=seed, h0=GARCH_H0, **GARCH)


def _heston(n: int, seed: int, scheme: str, steps: int = HESTON_STEPS) -> HestonSimulator:
    return HestonSimulator(S0, HESTON_T, steps, n, seed, scheme=scheme,
                           martingale_correction=True, **HESTON)


def _var_and_se(y: np.ndarray) -> tuple[float, float]:
    """Sample variance and its asymptotic SE ``sqrt((m4 - s^4)/n)``."""
    c = y - y.mean()
    s2 = float(np.mean(c * c))
    m4 = float(np.mean(c ** 4))
    return s2, math.sqrt(max(m4 - s2 * s2, 0.0) / y.size)


def _two_sample(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """z of the mean and variance differences and the KS p-value."""
    se_mean = math.sqrt(a.var() / a.size + b.var() / b.size)
    z_mean = (a.mean() - b.mean()) / se_mean
    va, se_a = _var_and_se(a)
    vb, se_b = _var_and_se(b)
    z_var = (va - vb) / math.hypot(se_a, se_b)
    p_ks = float(stats.ks_2samp(a, b).pvalue)
    return {"z_mean": float(z_mean), "z_var": float(z_var), "p_ks": p_ks}


def _assert_same_law(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    res = _two_sample(a, b)
    assert abs(res["z_mean"]) <= K_SE, res
    assert abs(res["z_var"]) <= K_SE, res
    assert res["p_ks"] > KS_P_MIN, res
    return res


def _peak(fn: Callable[[], Any]) -> int:
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        result = fn()
        peak = tracemalloc.get_traced_memory()[1]
        del result
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return peak


# ---------------------------------------------------------------- 1. law
def test_garch_streamed_terminal_law_matches_paths_and_theory() -> None:
    streamed = _garch(N_LAW, SEED_STREAM).generate_terminal(batch_size=BATCH_LAW)
    reference = _garch(N_LAW, SEED_PATHS).generate_paths()[-1]
    assert streamed.shape == (N_LAW,) and streamed.dtype == np.float64
    y_s = np.log(streamed / S0)
    y_p = np.log(reference / S0)
    _assert_same_law(y_s, y_p)

    # Independent theory for ln(S_T/s0) (module docstring of this file).
    phi = GARCH["alpha"] + GARCH["beta"]
    eh = GARCH_S2INF + phi ** np.arange(GARCH_DAYS) * (GARCH_H0 - GARCH_S2INF)
    mean_theory = GARCH_DAYS * GARCH["mu"]
    var_theory = float(eh.sum())
    z_mean = (y_s.mean() - mean_theory) / (y_s.std() / math.sqrt(N_LAW))
    s2, se_s2 = _var_and_se(y_s)
    z_var = (s2 - var_theory) / se_s2
    assert abs(z_mean) <= K_SE, (z_mean, y_s.mean(), mean_theory)
    assert abs(z_var) <= K_SE, (z_var, s2, var_theory)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_heston_streamed_terminal_law_matches_paths_and_theory(scheme: str) -> None:
    streamed = _heston(N_LAW, SEED_STREAM, scheme).generate_terminal(batch_size=BATCH_LAW)
    reference = _heston(N_LAW, SEED_PATHS, scheme).generate_paths()[-1]
    assert streamed.shape == (N_LAW,) and streamed.dtype == np.float64
    _assert_same_law(np.log(streamed / S0), np.log(reference / S0))

    # E[S_T] = s0 e^{mu T} is exact for QE-M and log-Euler full truncation.
    forward = S0 * math.exp(HESTON["mu"] * HESTON_T)
    for sample in (streamed, reference):
        z = (sample.mean() - forward) / (sample.std() / math.sqrt(N_LAW))
        assert abs(z) <= K_SE, (scheme, z, sample.mean(), forward)
    # Price-level two-sample mean difference (finite variance here).
    se = math.sqrt(streamed.var() / N_LAW + reference.var() / N_LAW)
    assert abs(streamed.mean() - reference.mean()) <= K_SE * se


# ---------------------------------------------------------------- 2. determinism
def test_garch_streamed_terminal_is_deterministic() -> None:
    n, batch = 5_000, 700
    a = _garch(n, 11).generate_terminal(batch_size=batch)
    b = _garch(n, 11).generate_terminal(batch_size=batch)
    np.testing.assert_array_equal(a, b)
    # A different batch size reorders the draws: no equality is promised;
    # only validity is checked here (the law is covered by section 1).
    c = _garch(n, 11).generate_terminal(batch_size=batch + 1)
    assert c.shape == (n,) and np.isfinite(c).all() and (c > 0).all()


@pytest.mark.parametrize("scheme", SCHEMES)
def test_heston_streamed_terminal_is_deterministic(scheme: str) -> None:
    n, batch = 5_000, 700
    a = _heston(n, 11, scheme).generate_terminal(batch_size=batch)
    b = _heston(n, 11, scheme).generate_terminal(batch_size=batch)
    np.testing.assert_array_equal(a, b)
    c = _heston(n, 11, scheme).generate_terminal(batch_size=batch + 1)
    assert c.shape == (n,) and np.isfinite(c).all() and (c > 0).all()


# ---------------------------------------------------------------- 3. memory
N_MEM = 20_000
BATCH_MEM = 2_000
STEPS_SHORT, STEPS_LONG = 10, 200
GROWTH_FACTOR = 1.10
GROWTH_SLACK = 64 * 1024


def _check_memory(make: Callable[[int], Any], work_vectors: int) -> tuple[int, int]:
    budget = 8 * N_MEM + 8 * work_vectors * BATCH_MEM
    peaks: list[int] = []
    for steps in (STEPS_SHORT, STEPS_LONG):
        peaks.append(_peak(partial(make(steps).generate_terminal, batch_size=BATCH_MEM)))
    short, long_ = peaks
    assert long_ <= GROWTH_FACTOR * short + GROWTH_SLACK, (short, long_)
    assert max(peaks) <= budget, (peaks, budget)
    return short, long_


def test_garch_terminal_memory_independent_of_steps() -> None:
    _check_memory(lambda steps: _garch(N_MEM, 5, days=steps), garch_module._TERMINAL_WORK_VECTORS)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_heston_terminal_memory_independent_of_steps(scheme: str) -> None:
    _check_memory(lambda steps: _heston(N_MEM, 5, scheme, steps=steps),
                  heston_module._WORK_VECTORS)
