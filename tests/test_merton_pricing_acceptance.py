"""Acceptance tests of the Merton (1976) series price (E4.4, review item P2-E4.4-2).

Two references, both independent of ``pricing.merton``:

1. Monte Carlo under Q (plan E4.4: "MC within 4 SE of the series"). Terminal
   prices come from ``MertonJumpSimulator.generate_terminal`` with PRICE drift
   ``mu = r - q`` and the same ``lambda, m_J, delta`` (Merton's unpriced jump
   risk). The price is ``e^{-rT} mean(payoff)`` and its standard error
   ``e^{-rT} std(payoff, ddof=1) / sqrt(N)``; the test requires
   ``|MC - series| <= 4 SE`` per strike. With ~30 comparisons per run and
   Gaussian z the chance of a false alarm is ~30 * 6.3e-5 = 2e-3; the seeds
   are fixed, so the outcome is deterministic. All cases use ``T != 1`` and
   ``delta > 0`` (otherwise ``sigma_n^2 = sigma^2 + n delta^2 / T`` cannot be
   told apart from the version without ``/T``).
2. Gil-Pelaez inversion of the characteristic function of ``X = ln S_T``
   under Q::

       phi(u) = exp(i u [ln S + (r - q - lambda k - sigma^2/2) T]
                    - sigma^2 u^2 T / 2 + lambda T (exp(i u m_J - delta^2 u^2 / 2) - 1))
       C = S e^{-qT} Pi_1 - K e^{-rT} Pi_2,   P = K e^{-rT} (1 - Pi_2) - S e^{-qT} (1 - Pi_1)
       Pi_2 = 1/2 + (1/pi) int_0^inf Re[e^{-iu ln K} phi(u) / (iu)] du
       Pi_1 = 1/2 + (1/pi) int_0^inf Re[e^{-iu ln K} phi(u - i) / (iu phi(-i))] du

   integrated with ``scipy.integrate.quad`` (``epsabs = 1e-15``,
   ``epsrel = 1e-13``). Measured agreement with the series is <= 5e-13
   absolute (prices of order 1-100), so the tolerance of 1e-8 relative
   (plus 1e-10 absolute for small prices) leaves > 4 orders of magnitude of
   margin for quadrature error while still being ~1e6 times smaller than the
   effect of a wrong ``sigma_n`` (mutant M3 moves prices by >= 1e-3).

Extreme cases (``|lambda k T|`` of hundreds or more, where the old series
underflowed) are compared with the characteristic function when ``quad``
converges, and otherwise with an independent log-space mixture reference
(``scipy.stats.poisson.logpmf`` + ``norm.logcdf`` + ``logsumexp``) and with
the no-arbitrage bounds.

Units: prices in the asset's currency, ``T`` in years, ``r, q, lambda`` in
year^-1, ``sigma`` in year^-1/2, ``m_J, delta`` in log-price units.
"""

import math
import warnings

import numpy as np
import pytest
from scipy.integrate import IntegrationWarning, quad
from scipy.special import logsumexp
from scipy.stats import norm, poisson

from pricing.merton import merton_price
from simulation.jump_diffusion import MertonJumpSimulator

S0 = 100.0

# (T, r, q, sigma, lambda, m_J, delta, strikes): T != 1, delta > 0, q > 0 in
# one case, negative and positive mean jumps.
MC_CASES = {
    "T0.5_negative_jumps": (0.5, 0.05, 0.0, 0.20, 3.0, -0.10, 0.15, (80.0, 100.0, 120.0)),
    "T2_positive_jumps_q": (2.0, 0.03, 0.02, 0.25, 1.0, 0.08, 0.12, (70.0, 100.0, 140.0)),
    "T2_rare_large_crash": (2.0, 0.01, 0.0, 0.15, 0.5, -0.30, 0.25, (60.0, 100.0, 130.0)),
}

_MC_SEEDS = {"T0.5_negative_jumps": 20261201, "T2_positive_jumps_q": 20261202,
             "T2_rare_large_crash": 20261203}


def _terminal(case, n_sims, seed):
    T, r, q, sigma, lam, m_j, delta, _ = MC_CASES[case]
    sim = MertonJumpSimulator(S0, T, 1, n_sims, seed, mu=r - q, sigma=sigma,
                              jump_intensity=lam, jump_mean=m_j, jump_std=delta)
    return sim.generate_terminal()


def _check_mc_against_series(case, n_sims, seed):
    T, r, q, sigma, lam, m_j, delta, strikes = MC_CASES[case]
    s_t = _terminal(case, n_sims, seed)
    disc = math.exp(-r * T)
    # Martingale check of the sample itself: E^Q[S_T] = S e^{(r-q)T}.
    fwd_se = s_t.std(ddof=1) / math.sqrt(n_sims)
    assert abs(s_t.mean() - S0 * math.exp((r - q) * T)) <= 4.0 * fwd_se
    report = []
    for kind in ("call", "put"):
        for K in strikes:
            payoff = np.maximum(s_t - K, 0.0) if kind == "call" else np.maximum(K - s_t, 0.0)
            mc = disc * payoff.mean()
            se = disc * payoff.std(ddof=1) / math.sqrt(n_sims)
            series = merton_price(S0, K, T, r, q, sigma, lam, m_j, delta, kind)
            z = (mc - series) / se
            report.append((kind, K, series, mc, se, z))
            assert se > 0.0
            assert abs(z) <= 4.0, (case, kind, K, series, mc, se, z)
    return report


@pytest.mark.parametrize("case", sorted(MC_CASES))
def test_series_within_four_standard_errors_of_monte_carlo(case):
    # N = 2e5: SE between ~0.004 (OTM) and ~0.06 (ATM, T = 2).
    _check_mc_against_series(case, 200_000, _MC_SEEDS[case])


@pytest.mark.slow
@pytest.mark.parametrize("case", sorted(MC_CASES))
def test_series_within_four_standard_errors_of_monte_carlo_large(case):
    # N = 2e6 (SE ~ 3.2 times smaller), different seeds from the fast test.
    _check_mc_against_series(case, 2_000_000, _MC_SEEDS[case] + 1000)


# --- Independent characteristic-function reference ---------------------------

def _cf(u, S, T, r, q, sigma, lam, m_j, delta):
    """Characteristic function of ln S_T under Q (complex ``u`` allowed)."""
    k = math.expm1(m_j + 0.5 * delta * delta)
    drift = math.log(S) + (r - q - lam * k - 0.5 * sigma * sigma) * T
    return np.exp(1j * u * drift - 0.5 * sigma * sigma * u * u * T
                  + lam * T * (np.exp(1j * u * m_j - 0.5 * delta * delta * u * u) - 1.0))


def gil_pelaez_price(S, K, T, r, q, sigma, lam, m_j, delta, kind):
    """European price by Gil-Pelaez inversion; requires ``sigma > 0``."""
    args = (S, T, r, q, sigma, lam, m_j, delta)
    log_k = math.log(K)
    fwd = S * math.exp((r - q) * T)            # phi(-i) = E^Q[S_T]

    def f2(u):
        return (np.exp(-1j * u * log_k) * _cf(u, *args) / (1j * u)).real

    def f1(u):
        return (np.exp(-1j * u * log_k) * _cf(u - 1j, *args) / (1j * u * fwd)).real

    opts = {"limit": 2000, "epsabs": 1e-15, "epsrel": 1e-13}
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        i2, e2 = quad(f2, 0.0, np.inf, **opts)
        i1, e1 = quad(f1, 0.0, np.inf, **opts)
    assert max(e1, e2) < 1e-10, (e1, e2)
    pi1, pi2 = 0.5 + i1 / math.pi, 0.5 + i2 / math.pi
    ds, dk = S * math.exp(-q * T), K * math.exp(-r * T)
    if kind == "call":
        return ds * pi1 - dk * pi2
    return dk * (1.0 - pi2) - ds * (1.0 - pi1)


CF_CASES = [
    # (T, r, q, sigma, lambda, m_J, delta)
    (0.5, 0.05, 0.0, 0.20, 3.0, -0.10, 0.15),
    (2.0, 0.03, 0.02, 0.25, 1.0, 0.08, 0.12),
    (2.0, 0.01, 0.0, 0.15, 0.5, -0.30, 0.25),
    (0.5, 0.04, 0.01, 0.30, 20.0, 0.02, 0.05),
    (2.0, 0.02, 0.0, 0.20, 30.0, 0.60, 0.30),   # lambda k T ~ 54
    (2.0, 0.03, 0.0, 0.20, 10.0, -1.50, 0.20),  # lambda k T ~ -15
    (0.25, 0.0, 0.03, 0.40, 2.0, 0.15, 0.40),
]


def _close(a, b):
    return abs(a - b) <= 1e-8 * abs(b) + 1e-10


@pytest.mark.parametrize("params", CF_CASES)
@pytest.mark.parametrize("K", [70.0, 100.0, 130.0])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_series_matches_characteristic_function(params, K, kind):
    series = merton_price(S0, K, *params, kind)
    ref = gil_pelaez_price(S0, K, *params, kind)
    assert _close(series, ref), (series, ref, abs(series - ref))


# --- Extreme |lambda k T| (P2-E4.4-1 regressions) ---------------------------

def mixture_price(S, K, T, r, q, sigma, lam, m_j, delta, kind, n_max=None):
    """Independent log-space Poisson mixture of conditional normal laws.

    Under Q, given N = n: ln S_T ~ N(mu_n, v_n^2) with
    mu_n = ln S + (r - q - lambda k - sigma^2/2) T + n m_J and
    v_n^2 = sigma^2 T + n delta^2. Under the share measure Q^S (numeraire
    S_T), N ~ Pois(lambda (1+k) T) and ln S_T ~ N(mu_n + v_n^2, v_n^2). Then
    P = K e^{-rT} Q(S_T < K) - S e^{-qT} Q^S(S_T < K) and symmetrically for
    the call; the probabilities are summed in log space.
    """
    k = math.expm1(m_j + 0.5 * delta * delta)
    lam_t, lam_s = lam * T, lam * T * math.exp(m_j + 0.5 * delta * delta)
    # Terms beyond mean + 15 sd + 60 carry Poisson mass < 1e-40 (Chernoff).
    big = max(lam_t, lam_s)
    hi = n_max if n_max is not None else int(big + 15.0 * math.sqrt(big) + 60.0)
    n = np.arange(hi + 1, dtype=float)
    mu_n = math.log(S) + (r - q - 0.5 * sigma * sigma) * T - lam * k * T + n * m_j
    v_n = np.sqrt(sigma * sigma * T + n * delta * delta)
    z_q = (math.log(K) - mu_n) / v_n
    z_s = (math.log(K) - mu_n - v_n * v_n) / v_n
    sign = 1.0 if kind == "put" else -1.0       # put: P(S_T < K); call: P(S_T > K)
    log_pq = logsumexp(poisson.logpmf(n, lam_t) + norm.logcdf(sign * z_q))
    log_ps = logsumexp(poisson.logpmf(n, lam_s) + norm.logcdf(sign * z_s))
    ds, dk = S * math.exp(-q * T), K * math.exp(-r * T)
    if kind == "put":
        return dk * math.exp(log_pq) - ds * math.exp(log_ps)
    return ds * math.exp(log_ps) - dk * math.exp(log_pq)


EXTREME = [
    # (T, r, q, sigma, lambda, m_J, delta), |lambda k T|
    (10.0, 0.03, 0.0, 0.2, 100.0, -3.0, 0.0),    # ~950: review reproduction 1 (delta = 0)
    (1.0, 0.03, 0.0, 0.2, 1.0, 10.0, 0.1),       # ~2.2e4: review reproduction 2
    (4.0, 0.02, 0.01, 0.3, 200.0, -1.0, 0.2),    # ~506
    (1.0, 0.01, 0.0, 0.25, 50.0, 3.0, 0.3),      # ~1.0e3
]


@pytest.mark.parametrize("params", EXTREME)
@pytest.mark.parametrize("K", [50.0, 100.0, 200.0])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_extreme_jump_compensation_matches_mixture_reference(params, K, kind):
    T, r, q = params[:3]
    price = merton_price(S0, K, *params, kind)
    ref = mixture_price(S0, K, *params, kind)
    ds, dk = S0 * math.exp(-q * T), K * math.exp(-r * T)
    assert abs(price - ref) <= 1e-9 * (ds + dk), (price, ref)
    # Put-call parity (model free) and no-arbitrage bounds.
    other = merton_price(S0, K, *params, "put" if kind == "call" else "call")
    call, put = (price, other) if kind == "call" else (other, price)
    assert abs((call - put) - (ds - dk)) <= 1e-9 * (ds + dk)
    assert max(ds - dk, 0.0) <= call <= ds
    assert max(dk - ds, 0.0) <= put <= dk


def test_review_reproductions_against_characteristic_function_and_limits():
    # Reproduction 1 of P2-E4.4-1 (delta = 0, lambda k T ~ -950): quad
    # converges here, so the CF gives a direct reference (was 3.2e-62).
    p = (10.0, 0.03, 0.0, 0.2, 100.0, -3.0, 0.0)
    put = merton_price(S0, 100.0, *p, "put")
    assert _close(put, gil_pelaez_price(S0, 100.0, *p, "put"))
    # Reproduction 2 (lambda k T ~ +2.2e4, was 0.0): S_T is ~0 under Q unless
    # >= ~2200 jumps occur in Pois(1), so P = K e^{-rT} up to < 1e-300 under
    # Q and the share-measure mass Q^S(S_T < K) ~ Pois(2.2e4) <= 2200 ~ 0.
    put = merton_price(S0, 100.0, 1.0, 0.03, 0.0, 0.2, 1.0, 10.0, 0.1, "put")
    assert put == pytest.approx(100.0 * math.exp(-0.03), rel=1e-12)
