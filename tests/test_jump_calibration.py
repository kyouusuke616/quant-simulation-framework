"""Offline checks of the Merton jump calibration (E4.3); synthetic data only."""

import json
import math
import tracemalloc

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, poisson

from calibration.estimation import TRADING_DAYS
import calibration.jumps as jumps_module
from calibration.jumps import (
    PARAM_NAMES,
    fit_merton_jumps,
    fit_merton_jumps_returns,
    merton_daily_loglik,
)

DT = 1.0 / TRADING_DAYS
TRUE = {"mu": 0.08, "sigma": 0.2, "jump_intensity": 10.0,
        "jump_mean": -0.03, "jump_std": 0.04}


def _merton_returns(n, mu, sigma, lam, m_j, delta, seed):
    """Exact daily log-returns from the Poisson-normal mixture (numpy only)."""
    rng = np.random.default_rng(seed)
    k = math.expm1(m_j + 0.5 * delta**2)
    a = mu - 0.5 * sigma**2 - lam * k
    counts = rng.poisson(lam * DT, n)
    return (a * DT + sigma * math.sqrt(DT) * rng.standard_normal(n)
            + counts * m_j + delta * np.sqrt(counts) * rng.standard_normal(n))


@pytest.fixture(scope="module")
def synthetic():
    x = _merton_returns(5000, *TRUE.values(), seed=12345)
    return x, fit_merton_jumps_returns(x, seed=0)


def test_recovers_parameters_within_four_fisher_standard_errors(synthetic):
    _, fit = synthetic
    assert fit["converged"] and fit["n_obs"] == 5000
    assert fit["std_errors"] is not None
    for name in PARAM_NAMES:
        se = fit["std_errors"][name]
        assert se is not None and se > 0.0
        z = (fit[name] - TRUE[name]) / se
        assert abs(z) <= 4.0, (name, fit[name], se, z)


def test_aic_and_bic_prefer_merton_on_jump_data(synthetic):
    _, fit = synthetic
    assert fit["aic"] < fit["gbm_aic"]
    assert fit["bic"] < fit["gbm_bic"]
    assert fit["nll"] < fit["gbm_nll"]


def test_result_is_json_safe_and_deterministic(synthetic):
    x, fit = synthetic
    json.dumps(fit, allow_nan=False)
    again = fit_merton_jumps_returns(x, seed=0)
    assert again == fit


def test_loglik_matches_independent_mixture_density(synthetic):
    x, _ = synthetic
    params = (0.05, 0.18, 8.0, -0.02, 0.05)
    mu, sigma, lam, m_j, delta = params
    a = mu - 0.5 * sigma**2 - lam * math.expm1(m_j + 0.5 * delta**2)
    dens = sum(poisson.pmf(n, lam * DT)
               * norm.pdf(x, a * DT + n * m_j, math.sqrt(sigma**2 * DT + n * delta**2))
               for n in range(40))
    assert merton_daily_loglik(params, x) == pytest.approx(np.log(dens).sum(), rel=1e-12)


def test_prices_entry_point_matches_returns():
    x = _merton_returns(400, *TRUE.values(), seed=7)
    prices = pd.Series(100.0 * np.exp(np.concatenate([[0.0], np.cumsum(x)])))
    by_prices = fit_merton_jumps(prices, n_starts=3, seed=1)
    by_returns = fit_merton_jumps_returns(np.diff(np.log(prices.to_numpy())),
                                          n_starts=3, seed=1)
    for name in PARAM_NAMES + ("nll",):
        assert by_prices[name] == pytest.approx(by_returns[name], rel=1e-9, abs=1e-12)


def test_pure_diffusion_data_is_flagged():
    x = _merton_returns(3000, 0.08, 0.2, 0.0, 0.0, 0.04, seed=3)
    fit = fit_merton_jumps_returns(x, n_starts=4, seed=0)
    # Jumps are not supported by the data: the fit sits on a boundary or the
    # information criteria do not prefer it; warnings must say so.
    assert fit["warnings"]
    assert fit["bic"] > fit["gbm_bic"]


@pytest.mark.parametrize("bad", [
    np.array([0.01]), np.array([0.01, np.nan, 0.0]), np.zeros(10),
    np.array([True, False, True]), np.ones((3, 2)),
])
def test_invalid_returns_rejected(bad):
    with pytest.raises(ValueError):
        fit_merton_jumps_returns(bad)


@pytest.mark.parametrize("kwargs", [{"n_starts": 0}, {"seed": -1}, {"seed": True},
                                    {"dt": 0.0}])
def test_invalid_options_rejected(kwargs):
    with pytest.raises(ValueError):
        fit_merton_jumps_returns(np.array([0.01, -0.02, 0.005]), **kwargs)


def test_prices_validation():
    with pytest.raises(ValueError):
        fit_merton_jumps(pd.Series([100.0, 101.0]))
    with pytest.raises(ValueError):
        fit_merton_jumps(pd.Series([100.0, -1.0, 101.0]))


# --- Identifiability warning based on estimated uncertainty (P2-E4.3-1) -----

_POOR_SEPARATION = "jumps and diffusion are poorly separated"
_LAMBDA_UNDETERMINED = "jump intensity is poorly determined"


def _poorly_separated(fit):
    return [w for w in fit["warnings"] if w.startswith(_POOR_SEPARATION)]


def _lambda_undetermined(fit):
    return [w for w in fit["warnings"] if w.startswith(_LAMBDA_UNDETERMINED)]


def _identifiability(fit):
    return _poorly_separated(fit) + _lambda_undetermined(fit)


@pytest.mark.parametrize("lam, delta, data_seed, prefix", [
    (200.0, 0.005, 9, _POOR_SEPARATION),        # corr(sigma, lambda) ~ -0.894
    (100.0, 0.004, 13, _LAMBDA_UNDETERMINED),   # corr ~ -0.729: fires via SE/lambda only
])
def test_high_intensity_small_jumps_warns_from_uncertainty(lam, delta, data_seed, prefix):
    # "lambda high, delta small": the mixture is nearly normal, lambda-hat is
    # interior and far below the truth (27 vs 200; 3.2 vs 100), sigma-hat is
    # biased by > 4 reported SE, and no fixed-threshold check fires. Only the
    # uncertainty-based warning (SE(lambda)/lambda ~ 0.8 / 2.1) catches it.
    # Exactly one identifiability warning; its wording depends on whether
    # |corr(sigma, lambda)| reached the threshold (re-review P3-b).
    x = _merton_returns(5000, 0.08, 0.1, lam, 0.0, delta, seed=data_seed)
    fit = fit_merton_jumps_returns(x, n_starts=4, seed=0)
    assert 1.0 < fit["jump_intensity"] < 0.5 * lam
    assert fit["std_errors"] is not None
    ident = _identifiability(fit)
    assert len(ident) == 1, fit["warnings"]
    assert ident[0].startswith(prefix), ident[0]
    if prefix == _POOR_SEPARATION:
        assert "standard errors are not reliable" in ident[0]
    else:
        assert "confounded with diffusion" in ident[0]


def test_few_large_jumps_warns_lambda_undetermined_not_poor_separation():
    # Re-review P3-b: few large jumps (lambda = 1 per year, m_J = -0.1,
    # delta = 0.1, N = 1260, data seed 0). Measured SE(lambda)/lambda ~ 0.742
    # (>= 0.5) with corr(sigma, lambda) ~ -0.026: the warning fires through
    # the relative SE only and must not claim that jumps and diffusion are
    # poorly separated.
    x = _merton_returns(1260, 0.08, 0.2, 1.0, -0.1, 0.1, seed=0)
    fit = fit_merton_jumps_returns(x, n_starts=4, seed=0)
    assert fit["std_errors"] is not None
    assert not _poorly_separated(fit), fit["warnings"]
    assert len(_lambda_undetermined(fit)) == 1, fit["warnings"]


def test_well_identified_fit_does_not_warn(synthetic):
    _, fit = synthetic
    assert not _poorly_separated(fit), fit["warnings"]


def test_unavailable_covariance_warns(synthetic, monkeypatch):
    x, _ = synthetic
    monkeypatch.setattr(jumps_module, "_hessian",
                        lambda f, theta, steps: -np.eye(theta.size))
    fit = fit_merton_jumps_returns(x, n_starts=1, seed=0)
    assert fit["std_errors"] is None
    assert any("not positive definite" in w for w in fit["warnings"])
    assert len(_poorly_separated(fit)) == 1
    assert not _lambda_undetermined(fit)


def test_high_intensity_at_bound_keeps_fixed_small_jump_warning():
    # Same regime, data seed 2: lambda-hat hits LAMBDA_MAX = 252 and the
    # fixed "lambda*dt >= 0.5 with small delta" warning must still fire.
    x = _merton_returns(5000, 0.08, 0.1, 200.0, 0.0, 0.005, seed=2)
    fit = fit_merton_jumps_returns(x, n_starts=4, seed=0)
    assert any(w.startswith("lambda*dt = ") and "small jumps" in w
               for w in fit["warnings"]), fit["warnings"]


# --- Memory budget of one likelihood + gradient evaluation (P3-E4.3-b) -------

def test_gradient_evaluation_peak_memory_within_budget():
    # Budget: _WORK_ARRAYS (n_obs, n_max + 1) float64 arrays. Measured peak is
    # ~7.0 arrays (10.0 before the fix, i.e. 25% above the old budget of 8);
    # the 1-array headroom absorbs NumPy temporaries and O(n_obs) vectors.
    x = np.random.default_rng(0).standard_t(4, 100_000) * 0.01
    prob = jumps_module._Problem(x, DT)
    u = prob.encode(0.05, 0.18, 8.0, -0.02, 0.05)
    prob.nll_and_grad(u)  # warm-up outside the measurement
    budget = 8 * x.size * (prob.n_max + 1) * jumps_module._WORK_ARRAYS
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        nll, grad = prob.nll_and_grad(u)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert math.isfinite(nll) and np.all(np.isfinite(grad))
    assert peak <= budget, (peak / 2**20, budget / 2**20)
