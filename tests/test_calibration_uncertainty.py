import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, norm

from calibration.estimation import TRADING_DAYS, estimate_gbm_params
from calibration.uncertainty import (drift_standard_error,
                                     propagate_parameter_uncertainty,
                                     returns_from_prices, sigma_block_bootstrap_interval,
                                     sigma_chi2_interval, uncertainty_decomposition)


def _returns(n=500, seed=1):
    return np.random.default_rng(seed).normal(0.0004, 0.012, n)


def test_drift_se_matches_formula_and_calibration():
    r = _returns()
    out = drift_standard_error(r, level=0.9)
    n = r.size
    s = r.std(ddof=1) * math.sqrt(TRADING_DAYS)
    prices = pd.Series(100 * np.exp(np.concatenate([[0.0], np.cumsum(r)])))
    mu, sigma = estimate_gbm_params(prices)
    assert out["mu"] == pytest.approx(mu, rel=1e-10)
    assert out["se_annual_log_drift"] == pytest.approx(s / math.sqrt(n / TRADING_DAYS))
    se = math.sqrt(s**2 * TRADING_DAYS / n + s**4 / (2 * (n - 1)))
    assert out["se_mu"] == pytest.approx(se, rel=1e-12)
    z = norm.isf(0.05)
    assert out["interval"] == pytest.approx([mu - z * se, mu + z * se])
    assert "sigma/sqrt(years)" in out["warning"]
    np.testing.assert_allclose(returns_from_prices(prices), r, atol=1e-12)


def test_chi2_interval_matches_manual_formula():
    r = _returns(250)
    out = sigma_chi2_interval(r, level=0.95)
    n, s = r.size, r.std(ddof=1) * math.sqrt(TRADING_DAYS)
    lo = s * math.sqrt((n - 1) / chi2.ppf(0.975, n - 1))
    hi = s * math.sqrt((n - 1) / chi2.ppf(0.025, n - 1))
    assert out["interval"] == pytest.approx([lo, hi], rel=1e-12)


def test_bootstrap_interval_contract_and_determinism():
    r = _returns(400)
    a = sigma_block_bootstrap_interval(r, replicates=300, seed=7)
    b = sigma_block_bootstrap_interval(r, replicates=300, seed=7)
    assert a == b
    assert a["block_length"] == 10
    assert a["interval"][0] < a["sigma"] < a["interval"][1]
    with pytest.warns(RuntimeWarning):
        sigma_block_bootstrap_interval(r[:50], replicates=50, seed=1)
    with pytest.raises(ValueError):
        sigma_block_bootstrap_interval(r[:5], replicates=50)


@pytest.mark.parametrize("method", ["parametric", "block_bootstrap"])
def test_propagation_contract_determinism_and_json(method):
    r = _returns(300)
    kw = dict(draws=200, method=method, seed=3)
    out = propagate_parameter_uncertainty(r, 100.0, 0.5, 0.99, **kw)
    assert out == propagate_parameter_uncertainty(r, 100.0, 0.5, 0.99, **kw)
    assert out["interval_kind"] == "calibration_uncertainty"
    assert "not a Bayesian posterior" in out["meaning"]
    for band in [out["metrics"]["mean"], out["metrics"]["var"],
                 *out["metrics"]["quantiles"].values(), *out["parameters"].values()]:
        assert band["lower"] <= band["median"] <= band["upper"]
    assert set(out["metrics"]["quantiles"]) == {"0.05", "0.5", "0.95"}
    json.dumps(out, allow_nan=False)


def test_constant_returns_are_degenerate_not_nan():
    r = np.full(30, 0.001)
    assert drift_standard_error(r)["se_mu"] == 0
    assert sigma_chi2_interval(r)["interval"] == [0.0, 0.0]
    with pytest.warns(RuntimeWarning):
        boot = sigma_block_bootstrap_interval(r, replicates=10)
    assert boot["interval"] == [0.0, 0.0]
    out = propagate_parameter_uncertainty(r, 50.0, 1.0, draws=20)
    var = out["metrics"]["var"]
    assert var["lower"] == var["upper"] and out["note"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dec = uncertainty_decomposition(r, 50.0, 1.0, draws=20, replicates=10)
    assert dec["model_error"]["diagnostics"] is None
    json.dumps(dec, allow_nan=False)


def test_decomposition_sections_and_mc_label():
    r = _returns(600)
    dec = uncertainty_decomposition(r, 100.0, 1.0, draws=100, replicates=100,
                                    monte_carlo={"interval_kind": "monte_carlo_estimator"})
    assert set(dec) == {"monte_carlo_error", "calibration_uncertainty", "model_error"}
    assert dec["calibration_uncertainty"]["interval_kind"] == "calibration_uncertainty"
    assert dec["model_error"]["diagnostics"] is not None
    assert uncertainty_decomposition(r, 100.0, 1.0, draws=10, replicates=10)[
        "monte_carlo_error"]["intervals"] is None
    with pytest.raises(ValueError):
        uncertainty_decomposition(r, 100.0, 1.0, draws=10,
                                  monte_carlo={"interval_kind": "calibration_uncertainty"})
    json.dumps(dec, allow_nan=False)


@pytest.mark.parametrize("kwargs", [
    {"level": 1.0}, {"level": True}, {"draws": True}, {"draws": 0},
    {"seed": -1}, {"method": "bayes"}, {"alpha": 1.0},
])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        propagate_parameter_uncertainty(_returns(50), 100.0, 1.0, **kwargs)


@pytest.mark.parametrize("bad", [[0.1, 0.2], [0.1, np.nan, 0.2], [[0.1, 0.2, 0.3]],
                                 [True, False, True]])
def test_invalid_returns(bad):
    with pytest.raises(ValueError):
        drift_standard_error(bad)


def test_extreme_draw_raises_clear_value_error():
    with pytest.raises(ValueError, match="parameter draw"):
        propagate_parameter_uncertainty(_returns(10) * 50, 100.0, 1e4, draws=50)
