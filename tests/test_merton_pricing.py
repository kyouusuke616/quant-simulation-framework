"""Offline checks of the Merton (1976) series price (E4.4).

The Monte Carlo comparison against MertonJumpSimulator under Q is pending
(left to the test specialist once src/simulation/jump_diffusion.py is stable).
"""

import itertools
import math

import numpy as np
import pytest

from pricing.black_scholes import bs_price
from pricing.merton import merton_price, merton_pricing_metadata

GRID = list(itertools.product(
    (70.0, 100.0, 130.0),            # K
    (0.1, 1.0, 3.0),                 # T
    ((0.05, 0.0), (-0.01, 0.03)),    # (r, q)
    (0.0, 0.25),                     # sigma
    ((1.0, -0.1, 0.15), (5.0, 0.05, 0.0), (0.3, -0.4, 0.3)),  # (lambda, m_J, delta)
))


@pytest.mark.parametrize("K,T,rq,sigma", [(K, T, rq, s) for K in (70.0, 100.0, 130.0)
                                          for T in (0.1, 2.0)
                                          for rq in ((0.05, 0.0), (-0.01, 0.03))
                                          for s in (0.0, 0.3)])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_zero_intensity_is_black_scholes(K, T, rq, sigma, kind):
    r, q = rq
    ref = bs_price(100.0, K, T, r, q, sigma, kind)
    got = merton_price(100.0, K, T, r, q, sigma, 0.0, -0.2, 0.3, kind)
    assert got == pytest.approx(ref, rel=1e-12, abs=1e-300)


@pytest.mark.parametrize("K,T,rq,sigma,jumps", GRID)
def test_put_call_parity(K, T, rq, sigma, jumps):
    r, q = rq
    S = 100.0
    c = merton_price(S, K, T, r, q, sigma, *jumps, "call")
    p = merton_price(S, K, T, r, q, sigma, *jumps, "put")
    forward_gap = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert c - p == pytest.approx(forward_gap, abs=1e-11 * max(S, K))
    assert c >= max(forward_gap, 0.0) - 1e-12 and p >= max(-forward_gap, 0.0) - 1e-12


def test_monotone_in_strike_and_vectorized():
    strikes = np.linspace(60.0, 140.0, 17)
    calls = merton_price(100.0, strikes, 1.0, 0.03, 0.01, 0.2, 2.0, -0.05, 0.1, "call")
    puts = merton_price(100.0, strikes, 1.0, 0.03, 0.01, 0.2, 2.0, -0.05, 0.1, "put")
    assert isinstance(calls, np.ndarray) and calls.shape == strikes.shape
    assert np.all(np.diff(calls) < 0.0) and np.all(np.diff(puts) > 0.0)
    scalar = [merton_price(100.0, float(k), 1.0, 0.03, 0.01, 0.2, 2.0, -0.05, 0.1, "call")
              for k in strikes]
    np.testing.assert_allclose(calls, scalar, rtol=1e-14)


def test_monotone_in_diffusion_volatility():
    prices = [merton_price(100.0, 100.0, 1.0, 0.03, 0.0, s, 1.0, -0.1, 0.1, "call")
              for s in (0.0, 0.1, 0.2, 0.4)]
    assert all(b > a for a, b in zip(prices, prices[1:]))


def test_degenerate_cases():
    # T = 0: payoff.
    assert merton_price(100.0, 90.0, 0.0, 0.05, 0.0, 0.2, 3.0, -0.1, 0.1, "call") == 10.0
    assert merton_price(100.0, 90.0, 0.0, 0.05, 0.0, 0.2, 3.0, -0.1, 0.1, "put") == 0.0
    # sigma = 0 and delta = 0: deterministic log-jumps m_J; the price is the
    # Poisson mixture of discounted intrinsic values on each forward.
    S, K, T, r, q, lam, m_j = 100.0, 100.0, 1.0, 0.02, 0.0, 2.0, -0.1
    k = math.expm1(m_j)
    expected = sum(
        math.exp(-lam * T) * (lam * T) ** n / math.factorial(n) * math.exp(-r * T)
        * max(S * math.exp((r - q - lam * k) * T + n * m_j) - K, 0.0)
        for n in range(60))
    got = merton_price(S, K, T, r, q, 0.0, lam, m_j, 0.0, "call")
    assert got == pytest.approx(expected, rel=1e-12)
    # sigma = 0 with delta > 0 is regular and positive.
    assert merton_price(S, K, T, r, q, 0.0, lam, m_j, 0.2, "put") > 0.0


@pytest.mark.parametrize("bad", [
    {"jump_intensity": -1.0}, {"jump_std": -0.1}, {"sigma": -0.2}, {"T": -1.0},
    {"jump_mean": math.nan}, {"tol": 0.0}, {"tol": 1.0}, {"kind": "straddle"},
    {"K": True},
])
def test_invalid_inputs_rejected(bad):
    args = {"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.03, "q": 0.0, "sigma": 0.2,
            "jump_intensity": 1.0, "jump_mean": -0.1, "jump_std": 0.1, "kind": "call"}
    tol = bad.pop("tol", 1e-14)
    args.update(bad)
    with pytest.raises(ValueError):
        merton_price(**args, tol=tol)


def test_metadata():
    meta = merton_pricing_metadata(0.03, 0.01, 0.2, "historical_proxy", 1.0, -0.1, 0.1)
    assert meta["measure"] == "risk_neutral"
    assert meta["model"] == "merton_jump_diffusion"
    assert meta["jump_risk"] == "unpriced"
    assert meta["sigma_source"] == "historical_proxy"
    assert (meta["jump_intensity"], meta["jump_mean"], meta["jump_std"]) == (1.0, -0.1, 0.1)
    with pytest.raises(ValueError):
        merton_pricing_metadata(0.03, 0.01, 0.2, "historical_proxy", -1.0, 0.0, 0.1)


def test_metadata_jump_params_source_and_sigma_role():
    default = merton_pricing_metadata(0.03, 0.01, 0.2, "user_supplied", 1.0, -0.1, 0.1)
    assert default["jump_params_source"] == "historical_P_proxy"   # conservative default
    assert default["sigma_role"] == "diffusive"
    q_meta = merton_pricing_metadata(0.03, 0.01, 0.2, "user_supplied", 1.0, -0.1, 0.1,
                                     jump_params_source="user_supplied_Q")
    assert q_meta["jump_params_source"] == "user_supplied_Q"
    for bad in ("Q", "historical_proxy", None):
        with pytest.raises(ValueError):
            merton_pricing_metadata(0.03, 0.01, 0.2, "user_supplied", 1.0, -0.1, 0.1,
                                    jump_params_source=bad)


# -- regressions for P2-E4.4-1 / P3-E4.4-b (review 2026-11-28) --------------
# With |lambda k T| >~ 700 the weights Pois(n; lambda' T) underflowed where
# BSM(r_n) was huge: the put came out as 3.2e-62 or 0.0 and parity broke in
# 99 combinations; the call exceeded S e^{-qT} by ~1e-10 relative. The
# expected values below follow from put-call parity and the bounds only.

def _bounds_and_parity(S, K, T, r, q, c, p, rtol=1e-12):
    ds, dk = S * math.exp(-q * T), np.asarray(K) * math.exp(-r * T)
    scale = np.maximum(ds, dk)
    np.testing.assert_array_less(np.abs(c - p - (ds - dk)), rtol * scale + 1e-300)
    # No-arbitrage bounds hold exactly (rounding excursions are clipped).
    assert np.all(c <= ds) and np.all(p <= dk)
    assert np.all(c >= np.maximum(ds - dk, 0.0)) and np.all(p >= np.maximum(dk - ds, 0.0))


@pytest.mark.parametrize("args", [
    (100.0, 100.0, 10.0, 0.03, 0.0, 0.2, 100.0, -3.0, 0.0),   # was 3.2e-62
    (100.0, 100.0, 1.0, 0.03, 0.0, 0.2, 1.0, 10.0, 0.1),      # was 0.0
])
def test_review_reproductions_put_matches_parity(args):
    S, K, T, r, q = args[:5]
    c = merton_price(*args, "call")
    p = merton_price(*args, "put")
    _bounds_and_parity(S, K, T, r, q, c, p)
    # Both cases: S_T -> 0 almost surely under Q, so the put is ~ K e^{-rT}.
    assert p == pytest.approx(K * math.exp(-r * T), rel=1e-9)


def test_parity_and_bounds_sweep_extreme_jumps():
    S = 100.0
    strikes = np.array([50.0, 70.0, 100.0, 130.0, 200.0])
    for lam, T, m_j, delta, (r, q) in itertools.product(
            (0.1, 1.0, 10.0, 100.0), (0.1, 1.0, 10.0), np.linspace(-3.0, 8.0, 12),
            (0.0, 0.1), ((0.03, 0.0), (-0.01, 0.04))):
        c = merton_price(S, strikes, T, r, q, 0.2, lam, m_j, delta, "call")
        p = merton_price(S, strikes, T, r, q, 0.2, lam, m_j, delta, "put")
        _bounds_and_parity(S, strikes, T, r, q, c, p)


def test_underflowing_lambda_prime_keeps_compensation():
    # m_J = -800: 1 + k = e^{-800} underflows lambda' T to 0. Only N = 0 keeps
    # S_T > 0 (any jump sends it to ~0), so the call equals
    # e^{-lambda T} e^{-rT} E[(S_T - K)^+ | N = 0] = BS(S, K, T, r + lambda(1 - e^{-800}), q, sigma).
    # The pre-fix code returned plain BS(r) here (9.41 instead of 64.30).
    S, K, T, r, q, sig, lam = 100.0, 100.0, 1.0, 0.03, 0.0, 0.2, 1.0
    c = merton_price(S, K, T, r, q, sig, lam, -800.0, 0.0, "call")
    p = merton_price(S, K, T, r, q, sig, lam, -800.0, 0.0, "put")
    assert c == pytest.approx(bs_price(S, K, T, r + lam, q, sig, "call"), rel=1e-12)
    _bounds_and_parity(S, K, T, r, q, c, p)


def test_poisson_log_weights_accurate_for_large_means():
    from scipy.special import gammaln

    from pricing.merton import _log_poisson_pmf
    for mean in (0.3, 5.0, 40.0, 3.0e4, 3.0e5, 3.0e6):
        sd = math.sqrt(mean)
        n = np.arange(max(0, int(mean - 14 * sd) - 3), int(mean + 14 * sd) + 30, dtype=float)
        weights = np.exp(_log_poisson_pmf(n, mean))
        assert abs(weights.sum() - 1.0) < 1e-14       # naive form: 7e-10 at 3e6
        if mean < 100:
            naive = -mean + n * math.log(mean) - gammaln(n + 1.0)
            np.testing.assert_allclose(_log_poisson_pmf(n, mean), naive, rtol=0, atol=1e-12)
    assert _log_poisson_pmf(np.array([0.0, 1.0]), 0.0).tolist() == [0.0, -math.inf]


@pytest.mark.parametrize("lam, m_j, delta", [
    (2267.6, 18.157, 1.379),   # review repro: lambda' T ~ 6.9e11 (SciPy ppf/isf -> nan)
    (1.0e12, 0.0, 0.0),        # lambda T itself too large
])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_huge_poisson_mean_raises_clear_value_error(lam, m_j, delta, kind):
    # Re-review P3-a: SciPy's Poisson quantiles are nan for means ~1e11-1e12,
    # and int(nan) used to raise "cannot convert float NaN to integer" before
    # the MAX_SERIES_TERMS check. The error must name the series limit.
    with pytest.raises(ValueError, match="MAX_SERIES_TERMS"):
        merton_price(100.0, 100.0, 1.53, 0.03, 0.0, 0.2, lam, m_j, delta, kind)
