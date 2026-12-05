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


# --- Regressions for the independent review of E7.2 (P3-1..P3-8) ---


def test_docstrings_state_measured_and_correct_formulas():
    from calibration import uncertainty
    doc = drift_standard_error.__doc__
    assert "252*s_d/sqrt(n) = sigma_a*sqrt(252)/sqrt(n)" in doc
    assert "s_d*sqrt(252)/sqrt(n) = sigma_a/sqrt(years)" not in doc
    prop = propagate_parameter_uncertainty.__doc__
    assert "plug-in percentile" in prop and "0.893 (n = 10)" in prop
    boot = sigma_block_bootstrap_interval.__doc__
    assert "alpha = 0.10, beta = 0.85" in boot and "0.697 +- 0.027" in boot
    assert "0.427 +- 0.029" in sigma_chi2_interval.__doc__
    assert "depends on n and on" in uncertainty._bootstrap_moments.__doc__


@pytest.mark.parametrize("call", [
    lambda: propagate_parameter_uncertainty([1e154, -1e154, 0, 5e153], 100, 1, draws=5),
    lambda: propagate_parameter_uncertainty(_returns(50), 10**400, 1.0, draws=5),
    lambda: propagate_parameter_uncertainty(_returns(50), 100.0, 1.0, level=10**400),
    lambda: drift_standard_error(_returns(50), level=10**400),
])
def test_overflow_is_value_error(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize("kwargs", [
    {"replicates": 0}, {"replicates": True}, {"block_length": 0},
    {"block_length": 2.5}, {"block_length": 10**6}, {"replicates": 10**7},
])
def test_decomposition_propagates_invalid_arguments(kwargs):
    kw = {"draws": 10, "replicates": 10, **kwargs}
    with pytest.raises(ValueError):
        uncertainty_decomposition(_returns(600), 100.0, 1.0, **kw)


def test_decomposition_short_sample_asymmetry_is_documented_behaviour():
    r = _returns(5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dec = uncertainty_decomposition(r, 100.0, 1.0, draws=10, replicates=10)
    assert dec["calibration_uncertainty"]["sigma_block_bootstrap"] is None
    assert "default needs n >= 10" in dec["calibration_uncertainty"]["sigma_block_bootstrap_note"]
    with pytest.raises(ValueError):
        uncertainty_decomposition(r, 100.0, 1.0, draws=10, replicates=10,
                                  method="block_bootstrap")


def test_results_do_not_alias_module_state_or_caller_input():
    r = _returns(300)
    out = propagate_parameter_uncertainty(r, 100.0, 1.0, draws=20)
    out["units"]["mu"] = "changed"
    assert propagate_parameter_uncertainty(r, 100.0, 1.0, draws=20)["units"]["mu"] == "year^-1"
    mc = {"interval_kind": "monte_carlo_estimator", "level": 0.95, "var": {"lower": 1.0}}
    dec = uncertainty_decomposition(r, 100.0, 1.0, draws=10, replicates=10, monte_carlo=mc)
    mc["var"]["lower"] = -99.0
    assert dec["monte_carlo_error"]["intervals"]["var"]["lower"] == 1.0
    assert dec["monte_carlo_error"]["note"] is None


def test_count_ceilings_and_bootstrap_batch_budget():
    from calibration.uncertainty import MAX_DRAWS
    r = _returns(100)
    with pytest.raises(ValueError, match="MAX_DRAWS"):
        propagate_parameter_uncertainty(r, 100.0, 1.0, draws=MAX_DRAWS + 1)
    with pytest.raises(ValueError, match="MAX_DRAWS"):
        sigma_block_bootstrap_interval(r, replicates=MAX_DRAWS + 1)
    big = np.random.default_rng(3).normal(0.0, 0.01, 2_097_153)
    with pytest.raises(ValueError, match="batch budget"):
        sigma_block_bootstrap_interval(big, replicates=2, block_length=200)
    ok = sigma_block_bootstrap_interval(big[:-1], replicates=2, block_length=200)
    assert ok["batch_size"] == 1


def test_warnings_point_to_caller_and_are_not_duplicated():
    r = _returns(50)  # n/L = 5 < 10
    for method in ("parametric", "block_bootstrap"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            uncertainty_decomposition(r, 100.0, 1.0, draws=10, replicates=10, method=method)
        hits = [w for w in caught if "blocks of length" in str(w.message)]
        assert len(hits) == 1, (method, [str(w.message) for w in caught])
        assert hits[0].filename == __file__
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sigma_block_bootstrap_interval(r, replicates=10)
    assert [w.filename for w in caught] == [__file__]


def test_level_mismatch_note_and_library_versions():
    import scipy
    r = _returns(300)
    mc = {"interval_kind": "monte_carlo_estimator", "level": 0.9}
    dec = uncertainty_decomposition(r, 100.0, 1.0, draws=10, replicates=10, monte_carlo=mc)
    assert "differs" in dec["monte_carlo_error"]["note"]
    assert dec["calibration_uncertainty"]["library_versions"] == {
        "numpy": np.__version__, "scipy": scipy.__version__}
    json.dumps(dec, allow_nan=False)


def test_decomposition_validates_replicates_before_skipping_bootstrap():
    # n < 10 skips the default-length bootstrap; invalid replicates must still
    # raise instead of being ignored with the skipped component.
    x = np.random.default_rng(7).normal(0.0, 0.01, size=8)
    for bad in (0, 1, True):
        with pytest.raises(ValueError):
            uncertainty_decomposition(x, 100.0, 1.0, replicates=bad)


def test_foreign_warnings_keep_their_origin(monkeypatch):
    # A warning raised outside calibration.uncertainty inside the captured
    # block is re-issued with its own file, not attributed to the caller.
    import calibration.uncertainty as module

    original = module.drift_standard_error

    def noisy(*args, **kwargs):
        warnings.warn("foreign deprecation", DeprecationWarning, stacklevel=1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "drift_standard_error", noisy)
    x = np.random.default_rng(8).normal(0.0, 0.01, size=300)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Call from a distinct pseudo-file so that "attributed to the caller"
        # and "kept at its origin" are distinguishable.
        exec(compile("uncertainty_decomposition(x, 100.0, 1.0, draws=50, replicates=50)",
                     "<caller>", "exec"),
             {"uncertainty_decomposition": uncertainty_decomposition, "x": x})
    foreign = [w for w in caught if str(w.message) == "foreign deprecation"]
    assert foreign and all(w.filename == __file__ for w in foreign)
