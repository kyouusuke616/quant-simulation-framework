"""Minimal tests for ``GarchTSimulator.generate_terminal`` (plan E8.2).

Streaming over batches of paths: only ``(h, total)`` of shape ``(n_batch,)``
is kept per step, so memory is O(batch_size). With one batch covering all
paths the draws coincide with ``generate_paths`` (same single stream, same
order), so the terminal prices agree up to ``exp`` rounding (rtol 1e-12).
Parameters are daily (``mu`` log-return location, ``omega``/``h`` variances).
Sizes are small (at most 2000 paths x 50 days); the law (KS) and memory vs
``steps`` checks are left to the extended test suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from simulation.garch import GarchTSimulator

PARAMS = dict(mu=3e-4, omega=2e-6, alpha=0.05, beta=0.90, nu=8.0)


def _sim(n_sims: int = 2000, days: int = 50, seed: int | None = 7, **kw):
    return GarchTSimulator.from_days(100.0, days, n_sims, seed=seed, **{**PARAMS, **kw})


def test_shape_dtype_positive():
    out = _sim().generate_terminal(batch_size=300)
    assert out.shape == (2000,)
    assert out.dtype == np.float64
    assert np.isfinite(out).all() and (out > 0).all()


def test_deterministic_same_batch_size():
    a = _sim().generate_terminal(batch_size=300)
    b = _sim().generate_terminal(batch_size=300)
    np.testing.assert_array_equal(a, b)
    c = _sim().generate_terminal(batch_size=700)
    assert not np.array_equal(a, c)  # different draw order, different sample


def test_single_batch_matches_generate_paths():
    paths = _sim().generate_paths()
    for batch in (None, 2000, 10_000):
        np.testing.assert_allclose(_sim().generate_terminal(batch_size=batch),
                                   paths[-1], rtol=1e-12, atol=0)


@pytest.mark.parametrize("bad", [0, -1, 1.5, 2.0, True, False, "10", np.float64(3)])
def test_batch_size_validation(bad):
    with pytest.raises(ValueError, match="batch_size"):
        _sim().generate_terminal(batch_size=bad)


def test_numpy_integer_batch_size_accepted():
    out = _sim().generate_terminal(batch_size=np.int64(500))
    assert out.shape == (2000,)


def test_memory_error_before_allocating():
    sim = _sim()
    sim.MAX_WORKING_BYTES = 8 * 2000 + 8 * 8 * 10 - 1
    state = sim.rng.bit_generator.state
    with pytest.raises(ValueError, match="bytes"):
        sim.generate_terminal(batch_size=10)
    assert sim.rng.bit_generator.state == state  # nothing drawn
    # The default batch shrinks to fit the same budget.
    sim.MAX_WORKING_BYTES = 8 * 2000 + 8 * 8 * 10
    assert sim.generate_terminal().shape == (2000,)


def test_degenerate_sizes():
    one = _sim(n_sims=1, days=1)
    out = one.generate_terminal()
    assert out.shape == (1,) and out[0] > 0
    np.testing.assert_allclose(out, _sim(n_sims=1, days=1).generate_paths()[-1],
                               rtol=1e-12, atol=0)
    out = _sim(n_sims=5, days=1).generate_terminal(batch_size=1)
    assert out.shape == (5,) and (out > 0).all()


def test_array_drift_adjustment_and_bool_rejected():
    class Adj(GarchTSimulator):
        MEASURE = "physical"
        RISK_NEUTRALIZATION = "test_only"

        def _drift_adjustment(self, step, h):
            assert h.shape in ((300,), (2000 - 6 * 300,)) and not h.flags.writeable
            return -0.5 * h

    sim = Adj.from_days(100.0, 50, 2000, seed=7, **PARAMS)
    assert (sim.generate_terminal(batch_size=300) > 0).all()

    class Bad(GarchTSimulator):
        def _drift_adjustment(self, step, h):
            return np.ones(h.shape, dtype=bool)

    with pytest.raises(ValueError, match="bool"):
        Bad.from_days(100.0, 5, 20, seed=1, **PARAMS).generate_terminal()


def test_overflow_raises():
    sim = _sim(n_sims=10, days=50, h0=1e300)
    with pytest.raises(ValueError, match="finite precision|overflow"):
        sim.generate_terminal()
