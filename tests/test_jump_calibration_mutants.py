"""Tests that kill the surviving mutants of the E4.3 review (P3-E4.3-a).

Mutants (review 2026-11-28): J1 no log-sum-exp, J2/J3/J4 parameter counts in
AIC/BIC, J6 truncation ``n_max``, J7 ``ddof`` of the GBM benchmark, J8
standard errors scaled by 2. Every expected value here is computed
independently of ``calibration.jumps``:

* the Merton daily log-likelihood is rebuilt from ``scipy.stats.poisson``,
  ``scipy.stats.norm.logpdf`` and ``scipy.special.logsumexp`` with
  ``n <= 60`` jumps per day (neglected Poisson mass < 1e-60 for
  ``lambda*dt <= 1``);
* information criteria use the textbook ``AIC = 2k + 2 nll`` and
  ``BIC = k ln n + 2 nll`` with ``k = 5`` (Merton) and ``k = 2`` (GBM);
* the GBM negative log-likelihood is ``-sum log phi(x; xbar, s_0)`` with the
  MLE ``s_0`` (``ddof = 0``);
* standard errors are checked against an independent finite-difference
  observed information and, statistically, by a replication study.

Synthetic data only (no network). Units as in ``calibration.jumps``:
``mu, lambda`` in year^-1, ``sigma`` in year^-1/2, ``m_J, delta`` in log-price
units, ``dt = 1/252`` years.
"""

import math

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import norm, poisson

from calibration.estimation import TRADING_DAYS
from calibration.jumps import (
    PARAM_NAMES,
    fit_merton_jumps_returns,
    merton_daily_loglik,
    truncation_n_max,
)

DT = 1.0 / TRADING_DAYS
_REF_N = 60


def _returns(n, mu, sigma, lam, m_j, delta, seed):
    """Exact daily Merton log-returns (Poisson-normal mixture), NumPy only."""
    rng = np.random.default_rng(seed)
    k = math.expm1(m_j + 0.5 * delta * delta)
    a = mu - 0.5 * sigma * sigma - lam * k
    counts = rng.poisson(lam * DT, n)
    return (a * DT + sigma * math.sqrt(DT) * rng.standard_normal(n)
            + counts * m_j + delta * np.sqrt(counts) * rng.standard_normal(n))


def ref_loglik_terms(x, mu, sigma, lam, m_j, delta, dt=DT, n_max=_REF_N):
    """Per-observation log density of the Poisson mixture of normals."""
    k = math.expm1(m_j + 0.5 * delta * delta)
    a = mu - 0.5 * sigma * sigma - lam * k           # log-return drift
    n = np.arange(n_max + 1, dtype=float)
    log_w = poisson.logpmf(n, lam * dt)
    sd = np.sqrt(sigma * sigma * dt + n * delta * delta)
    comp = log_w[None, :] + norm.logpdf(np.asarray(x)[:, None], a * dt + n * m_j, sd)
    return logsumexp(comp, axis=1)


def ref_nll(theta, x):
    return -float(ref_loglik_terms(x, *theta).sum())


# --- J1: log-sum-exp ---------------------------------------------------------
# The module's likelihood is the mixture truncated at n_max = 16 for every
# parameter value (documented). For |x| of order 1 or less the n > 16 terms
# are negligible (checked below); for absurd outliers (|x| >= 3, a factor 20
# in one day) they are not, so the J1 references use the same truncation.
_N16 = 16


def test_loglik_finite_with_underflowing_mixture_components():
    # A +20 and a -15 daily log-return: every kept mixture component has
    # log density < -2000, so exp() of each underflows to 0 and a likelihood
    # without the log-sum-exp shift would be -inf (merton_daily_loglik would
    # raise). The exact value is finite and must match the reference.
    params = (0.08, 0.2, 10.0, -0.03, 0.04)
    x = np.concatenate([_returns(500, *params, seed=7), [20.0, -15.0]])
    per_obs = ref_loglik_terms(x, *params, n_max=_N16)
    assert per_obs[-2] < -2000.0 and per_obs[-1] < -2000.0
    expected = float(per_obs.sum())
    value = merton_daily_loglik(params, x)
    assert math.isfinite(value)
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-9)


@pytest.mark.parametrize("x_extreme", [3.0, -3.0, 40.0])
def test_single_extreme_return_matches_reference(x_extreme):
    params = (0.05, 0.15, 2.0, -0.05, 0.02)
    x = np.array([0.001, -0.002, x_extreme])
    expected = float(ref_loglik_terms(x, *params, n_max=_N16).sum())
    assert math.isfinite(expected)
    assert merton_daily_loglik(params, x) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("x_big", [1.0, -1.0, 0.5])
def test_default_truncation_negligible_for_realistic_returns(x_big):
    params = (0.05, 0.15, 2.0, -0.05, 0.02)
    x = np.array([0.001, -0.002, x_big])
    # Measured: |diff| = 1.6e-11 at x = -1 (n > 16 terms of a -100% day),
    # 0 at x = 1 and 0.5; 1e-10 relative bounds the truncation effect here.
    assert merton_daily_loglik(params, x) == pytest.approx(
        float(ref_loglik_terms(x, *params).sum()), rel=1e-10)


# --- Fit used by J2/J3/J4/J6/J7 ----------------------------------------------

@pytest.fixture(scope="module")
def active_jumps():
    # lambda*dt = 0.24: P(N >= 2 jumps in a day) = 0.025, so a mixture
    # truncated at n_max = 1 has a visibly different likelihood.
    x = _returns(3000, 0.06, 0.18, 60.0, -0.01, 0.02, seed=31)
    return x, fit_merton_jumps_returns(x, n_starts=2, seed=0)


def _theta(fit):
    return tuple(fit[name] for name in PARAM_NAMES)


def test_information_criteria_use_five_and_two_parameters(active_jumps):
    x, fit = active_jumps
    n = x.size
    nll, gbm_nll = fit["nll"], fit["gbm_nll"]
    assert fit["n_obs"] == n and fit["n_params"] == 5
    # k = 5 (mu, sigma, lambda, m_J, delta); k = 2 (mean, variance).
    assert fit["aic"] == pytest.approx(10.0 + 2.0 * nll, rel=0, abs=1e-9)
    assert fit["bic"] == pytest.approx(5.0 * math.log(n) + 2.0 * nll, rel=0, abs=1e-9)
    assert fit["gbm_aic"] == pytest.approx(4.0 + 2.0 * gbm_nll, rel=0, abs=1e-9)
    assert fit["gbm_bic"] == pytest.approx(2.0 * math.log(n) + 2.0 * gbm_nll, rel=0, abs=1e-9)
    # Differences are free of the nll itself.
    assert (fit["bic"] - fit["aic"]) == pytest.approx(5.0 * math.log(n) - 10.0, abs=1e-8)
    assert (fit["gbm_bic"] - fit["gbm_aic"]) == pytest.approx(2.0 * math.log(n) - 4.0, abs=1e-8)


def test_reported_nll_is_full_mixture_likelihood(active_jumps):
    x, fit = active_jumps
    theta = _theta(fit)
    assert fit["nll"] == pytest.approx(ref_nll(theta, x), rel=1e-11)
    assert fit["nll"] == pytest.approx(-merton_daily_loglik(theta, x), rel=1e-12)


# --- J6: truncation n_max ------------------------------------------------------

def test_n_max_is_minimal_with_poisson_tail_below_1e14(active_jumps):
    _, fit = active_jumps
    lam_max_dt = 252.0 * DT                 # LAMBDA_MAX * dt = 1
    n_max = fit["n_max"]
    assert n_max == truncation_n_max(DT) == 16
    assert poisson.sf(n_max, lam_max_dt) < 1e-14 <= poisson.sf(n_max - 1, lam_max_dt)


def test_truncation_affects_the_likelihood(active_jumps):
    x, fit = active_jumps
    theta = _theta(fit)
    assert fit["jump_intensity"] * DT > 0.05
    full = merton_daily_loglik(theta, x)
    one = merton_daily_loglik(theta, x, n_max=1)
    assert full - one > 1.0                 # dropping N >= 2 loses mass
    # At lambda = LAMBDA_MAX the default truncation is still exact to ~1e-14.
    theta_max = (0.05, 0.1, 252.0, 0.0, 0.01)
    xs = x[:500]
    assert merton_daily_loglik(theta_max, xs) == pytest.approx(
        -ref_nll(theta_max, xs), rel=1e-12)


# --- J7: GBM benchmark with ddof = 0 -----------------------------------------

def test_gbm_nll_is_gaussian_mle_with_ddof_zero(active_jumps):
    x, fit = active_jumps
    sd0 = math.sqrt(float(np.mean((x - x.mean()) ** 2)))
    by_hand = -float(norm.logpdf(x, x.mean(), sd0).sum())
    assert fit["gbm_nll"] == pytest.approx(by_hand, rel=1e-12)
    # The MLE strictly beats the ddof = 1 variance.
    sd1 = sd0 * math.sqrt(x.size / (x.size - 1))
    assert fit["gbm_nll"] < -float(norm.logpdf(x, x.mean(), sd1).sum()) - 1e-6


# --- J8: standard errors ------------------------------------------------------

TRUE = (0.08, 0.2, 10.0, -0.03, 0.04)


def _fd_hessian(f, theta, steps):
    k = theta.size
    h = np.empty((k, k))
    f0 = f(theta)
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = steps[i]
        h[i, i] = (f(theta + ei) - 2.0 * f0 + f(theta - ei)) / steps[i] ** 2
        for j in range(i):
            ej = np.zeros(k)
            ej[j] = steps[j]
            h[i, j] = h[j, i] = (f(theta + ei + ej) - f(theta + ei - ej)
                                 - f(theta - ei + ej) + f(theta - ei - ej)) / (
                4.0 * steps[i] * steps[j])
    return h


def test_standard_errors_match_independent_observed_information():
    x = _returns(5000, *TRUE, seed=12345)
    fit = fit_merton_jumps_returns(x, n_starts=2, seed=0)
    assert fit["std_errors"] is not None
    theta = np.array(_theta(fit))
    # Steps 1e-3 relative (the module uses 1e-4) on the independent nll;
    # truncation error O(h^2) ~ 1e-6 relative, rounding ~ eps*nll/h^2 ~ 1e-5.
    steps = 1e-3 * np.maximum(np.abs(theta), [0.1, 0.01, 1.0, 0.01, 0.01])
    hess = _fd_hessian(lambda t: ref_nll(t, x), theta, steps)
    se_ref = np.sqrt(np.diag(np.linalg.inv(0.5 * (hess + hess.T))))
    se = np.array([fit["std_errors"][name] for name in PARAM_NAMES])
    np.testing.assert_allclose(se, se_ref, rtol=0.02)


def _coverage_z(n_obs, n_reps, first_seed):
    z = []
    for rep in range(n_reps):
        x = _returns(n_obs, *TRUE, seed=first_seed + rep)
        fit = fit_merton_jumps_returns(x, n_starts=2, seed=0)
        se = fit["std_errors"]
        if se is None or any(se[name] is None for name in PARAM_NAMES):
            continue
        z.append([(fit[name] - true) / se[name] for name, true in zip(PARAM_NAMES, TRUE)])
    assert len(z) >= 0.9 * n_reps
    return np.array(z)


def test_standard_error_calibration_by_replication():
    # 30 replications, N = 3000. With valid SE, sd(z) ~ 1 per parameter
    # (measured 0.80-0.99); its sampling sd is ~1/sqrt(2*29) = 0.13. SE
    # inflated x2 halve sd(z) (~0.4-0.5). Pooled band [0.7, 1.35] and
    # per-parameter band [0.55, 1.6] separate the two.
    z = _coverage_z(3000, 30, first_seed=1000)
    per_param = z.std(axis=0, ddof=1)
    assert 0.7 <= float(z.std(ddof=1)) <= 1.35, per_param
    assert np.all((per_param >= 0.55) & (per_param <= 1.6)), per_param


@pytest.mark.slow
def test_standard_error_calibration_by_replication_large():
    # 150 replications, N = 5000 (~65 s): sampling sd of sd(z) ~ 0.058.
    # Measured sd(z) 0.93-1.09; band [0.75, 1.30] is >= 3 sampling sd from
    # every measured value, and x2 SE (sd(z) ~ 0.5) lie far below it.
    z = _coverage_z(5000, 150, first_seed=5000)
    per_param = z.std(axis=0, ddof=1)
    assert np.all((per_param >= 0.75) & (per_param <= 1.30)), per_param
    assert np.all(np.abs(z.mean(axis=0)) <= 4.0 / math.sqrt(len(z))), z.mean(axis=0)


# --- Correlation criterion of the identifiability warning (re-review P3-c) ---

def test_identifiability_warning_fires_on_correlation_alone():
    # Reviewer's case: sigma = 0.1, lambda = 50, m_J = 0, delta = 0.008,
    # N = 5000, data seed 1 (same generator as tests/test_jump_calibration.py),
    # n_starts = 4, seed = 0. Measured SE(lambda)/lambda = 0.384 (< 0.5, so
    # the relative-SE criterion does not fire) and corr(sigma, lambda) =
    # -0.862 (|corr| >= 0.8): only the correlation criterion triggers.
    x = _returns(5000, 0.08, 0.1, 50.0, 0.0, 0.008, seed=1)
    fit = fit_merton_jumps_returns(x, n_starts=4, seed=0)
    se = fit["std_errors"]
    assert se is not None and se["jump_intensity"] is not None
    assert se["jump_intensity"] / fit["jump_intensity"] < 0.5
    poor = [w for w in fit["warnings"]
            if w.startswith("jumps and diffusion are poorly separated")]
    assert len(poor) == 1, fit["warnings"]
    assert "corr(sigma, lambda) = -0.86" in poor[0], poor[0]
