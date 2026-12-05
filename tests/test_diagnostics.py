import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from validation.diagnostics import gbm_diagnostics, holm_adjust

TEST_FIELDS = {"test", "statistic", "pvalue", "df", "null_hypothesis", "reject", "reference"}


def _normal_returns(n=500, seed=12345):
    return np.random.default_rng(seed).normal(0.0003, 0.012, size=n)


def _all_results(result):
    yield result["normality"]["jarque_bera"]
    yield result["normality"]["anderson_darling"]
    yield from result["autocorrelation"]["ljung_box_returns"]
    yield from result["autocorrelation"]["ljung_box_squared"]
    yield result["heteroskedasticity"]["arch_lm"]
    yield result["moments"]["skewness"]
    yield result["moments"]["excess_kurtosis"]


def test_contract_and_json():
    x = _normal_returns()
    before = x.copy()
    result = gbm_diagnostics(pd.Series(x), holm=True)
    np.testing.assert_array_equal(x, before)
    assert result["n"] == 500 and result["alpha"] == 0.05
    assert result["units"] == "daily log return"
    rows = list(_all_results(result))
    assert len(rows) == 2 + 3 + 3 + 1 + 2
    for row in rows:
        assert TEST_FIELDS <= set(row)
        assert 0 <= row["pvalue"] <= 1
        assert row["reject"] == (row["pvalue"] < 0.05)
    assert [r["df"] for r in result["autocorrelation"]["ljung_box_squared"]] == [5, 10, 20]
    assert result["heteroskedasticity"]["arch_lm"]["df"] == 5
    assert result["normality"]["anderson_darling"]["df"] is None
    assert len(result["tests"]) == 11
    mt = result["multiple_testing"]
    assert mt["corrected"] is False and mt["m"] == 11 and "alpha" in mt["warning"]
    assert set(mt["holm"]) == {t["name"] for t in result["tests"]}
    json.dumps(result, allow_nan=False)


def test_jarque_bera_and_anderson_match_scipy():
    x = _normal_returns(n=300, seed=7) ** 3  # non-normal
    result = gbm_diagnostics(x)
    jb = stats.jarque_bera(x)
    assert result["normality"]["jarque_bera"]["statistic"] == pytest.approx(jb.statistic, rel=1e-10)
    assert result["normality"]["jarque_bera"]["pvalue"] == pytest.approx(jb.pvalue, rel=1e-8, abs=1e-300)
    # Manual A^2 with z = (x - mean)/s, ddof=1.
    n = x.size
    z = np.sort((x - x.mean()) / x.std(ddof=1))
    i = np.arange(1, n + 1)
    a2 = -n - np.mean((2 * i - 1) * (stats.norm.logcdf(z) + stats.norm.logsf(z[::-1])))
    ad = result["normality"]["anderson_darling"]
    assert ad["statistic"] == pytest.approx(a2, rel=1e-9)
    assert ad["modified_statistic"] == pytest.approx(a2 * (1 + 0.75 / n + 2.25 / n**2))


def test_ljung_box_manual_reference():
    x = _normal_returns(n=200, seed=3)
    row = gbm_diagnostics(x, lags=(4,))["autocorrelation"]["ljung_box_returns"][0]
    d = x - x.mean()
    rho = [np.dot(d[k:], d[:-k]) / np.dot(d, d) for k in range(1, 5)]
    q = 200 * 202 * sum(r**2 / (200 - k) for k, r in enumerate(rho, 1))
    assert row["statistic"] == pytest.approx(q, rel=1e-10)
    assert row["pvalue"] == pytest.approx(stats.chi2.sf(q, 4), rel=1e-9)


def test_holm_manual_example():
    # sorted 0.01, 0.02, 0.03, 0.04 -> 0.04, 0.06, 0.06, 0.06
    assert holm_adjust([0.03, 0.01, 0.04, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert holm_adjust([0.5, 0.9]) == [1.0, 1.0]
    for bad in ([], [1.2], [-0.1], [math.nan], [True]):
        with pytest.raises(ValueError):
            holm_adjust(bad)


@pytest.mark.parametrize("returns, kwargs", [
    (np.full(50, 0.01), {}),
    (np.arange(7.0), {"lags": (1,), "arch_lags": 1}),
    (np.array([0.1, -0.2, 0.3] * 10), {"lags": (30,)}),
    (np.array([0.1, -0.2, 0.3] * 10), {"lags": (0,)}),
    (np.array([0.1, -0.2, 0.3] * 10), {"lags": ()}),
    (np.array([0.1, -0.2, 0.3] * 10), {"lags": (2.0,)}),
    (np.array([0.1, -0.2, 0.3] * 10), {"lags": (True,)}),
    (np.array([0.1, -0.2, 0.3] * 10), {"lags": (5, 5)}),
    (np.array([0.1, -0.2, 0.3] * 10), {"lags": (2,), "arch_lags": 15}),
    (np.array([0.1, -0.2, 0.3] * 10), {"lags": (2,), "arch_lags": True}),
    (np.array([0.1, -0.2, 0.3] * 10), {"alpha": 0.0}),
    (np.array([0.1, -0.2, 0.3] * 10), {"alpha": 1.0}),
    (np.array([True, False] * 10), {"lags": (2,)}),
    (np.array([0.1, -0.2] * 10) + 0j, {"lags": (2,)}),
    (np.array([0.1, np.nan] * 10), {"lags": (2,)}),
    (np.ones((10, 2)), {"lags": (2,)}),
])
def test_value_errors(returns, kwargs):
    with pytest.raises(ValueError):
        gbm_diagnostics(returns, **kwargs)


def test_constant_squares_are_undefined_not_nan():
    x = np.array([0.01, -0.01] * 50)
    result = gbm_diagnostics(x, holm=True)
    for row in result["autocorrelation"]["ljung_box_squared"] + [result["heteroskedasticity"]["arch_lm"]]:
        assert row["statistic"] is None and row["pvalue"] is None and row["reject"] is None
        assert row["note"]
    assert result["multiple_testing"]["m"] == 11 - 4
    assert not any(k.startswith("ljung_box_squared") or k == "arch_lm"
                   for k in result["multiple_testing"]["holm"])
    json.dumps(result, allow_nan=False)


def test_scale_invariance_for_tiny_and_huge_returns():
    x = _normal_returns(n=250, seed=11)
    base = gbm_diagnostics(x)["tests"]
    for scale in (1e-150, 1e150):
        scaled = gbm_diagnostics(x * scale)["tests"]
        for a, b in zip(base, scaled):
            assert b["pvalue"] == pytest.approx(a["pvalue"], rel=1e-7, abs=1e-12)


# --- Regressions for the independent review of E7.1 (P2-1, P3-1..P3-7) ---


def test_anderson_darling_beyond_table_reports_upper_bound():
    from validation.diagnostics import _anderson_darling_pvalue
    # A* < 10: closed form unchanged.
    p, note = _anderson_darling_pvalue(9.99)
    assert note is None
    assert p == pytest.approx(math.exp(1.2937 - 5.709 * 9.99 + 0.0186 * 9.99**2))
    # A* >= 10: nortest::ad.test bound 3.7e-24, not the extrapolated exponent.
    for a_star in (10.0, 20.0, 153.0, 1e4):
        p, note = _anderson_darling_pvalue(a_star)
        assert p == 3.7e-24 and "3.7e-24" in note
    ad = gbm_diagnostics(stats.t.rvs(4, size=2500, random_state=3))["normality"]["anderson_darling"]
    assert ad["modified_statistic"] >= 10
    assert ad["pvalue"] == 3.7e-24 and ad["pvalue_bound"] == "upper" and ad["note"]
    small = gbm_diagnostics(_normal_returns())["normality"]["anderson_darling"]
    assert "pvalue_bound" not in small and "note" not in small


def test_near_constant_returns_rejected():
    rng = np.random.default_rng(1)
    x = 1.0 + rng.integers(-2, 3, size=300) * np.finfo(float).eps
    with pytest.raises(ValueError, match="constant"):
        gbm_diagnostics(x)


@pytest.mark.parametrize("x, kwargs", [
    # +-0.01 with 1-ulp magnitude jitter (true LB(r^2,20) p ~ 0.98).
    (np.where(np.arange(300) % 2 == 0, 1, -1)
     * (0.01 + np.random.default_rng(1).integers(0, 2, size=300) * np.spacing(0.01)), {}),
    # Alternating around a non-zero mean: eps^2 constant up to rounding.
    (0.001 + 0.002 * np.tile([1.0, -1.0], 125), {"arch_lags": 1}),
    # |mean| >> c (P3-A): centring rounding gives a relative eps^2 spread of
    # ~4*delta/c (100 ulps at m/c = 100, 1e6 ulps at m/c = 1e6), yet eps^2 is
    # exactly constant; before the absolute |eps| check LB(eps^2) gave p ~ 1e-266.
    (0.01 + 0.0001 * np.tile([1.0, -1.0], 125), {}),
    (0.05 + 0.0001 * np.tile([1.0, -1.0], 500), {}),
    (1.0 + 1e-6 * np.tile([1.0, -1.0], 2048), {}),
])
def test_squares_constant_up_to_rounding_are_undefined(x, kwargs):
    result = gbm_diagnostics(x, holm=True, **kwargs)
    rows = result["autocorrelation"]["ljung_box_squared"] + [result["heteroskedasticity"]["arch_lm"]]
    for row in rows:
        assert row["statistic"] is None and row["pvalue"] is None and row["reject"] is None
        assert row["note"]
    assert result["multiple_testing"]["m"] == 11 - 4
    json.dumps(result, allow_nan=False)


def test_docstring_and_warning_wording():
    from validation import diagnostics
    assert "can exceed alpha" in gbm_diagnostics(_normal_returns())["multiple_testing"]["warning"]
    assert "liberal" not in gbm_diagnostics.__doc__
    assert "conservative in small n" in gbm_diagnostics.__doc__
    assert "Validated against" not in diagnostics.__doc__


def test_lags_accept_ndarray_and_iterables():
    x = _normal_returns()
    base = gbm_diagnostics(x, lags=(5, 10))["tests"]
    for lags in (np.array([5, 10]), np.array([5, 10], dtype=np.int32), [np.int64(5), 10],
                 (h for h in (5, 10))):
        assert gbm_diagnostics(x, lags=lags)["tests"] == base
    for bad in (np.array([5.0, 10.0]), np.array([True]), np.array([[5, 10]]),
                np.array(5), "5", b"5", 5):
        with pytest.raises(ValueError):
            gbm_diagnostics(x, lags=bad)


def test_extreme_finite_returns_no_warning():
    rng = np.random.default_rng(77)
    x = np.r_[1.7e308, -1.7e308, rng.normal(size=50)]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        extreme = gbm_diagnostics(x)["tests"]
    assert extreme == gbm_diagnostics(x / 1e300)["tests"]


def test_arch_memory_budget_checked_before_allocation():
    from validation.diagnostics import MAX_WORKING_BYTES
    x = _normal_returns(n=100_000)
    q = 40_000
    assert 2 * 8 * (x.size - q) * (q + 1) > MAX_WORKING_BYTES
    with pytest.raises(ValueError, match="MAX_WORKING_BYTES"):
        gbm_diagnostics(x, lags=(5,), arch_lags=q)


def test_ljung_box_squared_uses_demeaned_squares():
    x = _normal_returns(n=200, seed=3) + 0.01  # mean far from zero
    row = gbm_diagnostics(x, lags=(4,))["autocorrelation"]["ljung_box_squared"][0]
    e2 = (x - x.mean()) ** 2
    d = e2 - e2.mean()
    rho = [np.dot(d[k:], d[:-k]) / np.dot(d, d) for k in range(1, 5)]
    q = 200 * 202 * sum(r**2 / (200 - k) for k, r in enumerate(rho, 1))
    assert row["statistic"] == pytest.approx(q, rel=1e-9)


# --- Regressions for the second review of E7.1 (P3-A, P3-B) ---


def test_arch_memory_budget_boundary_is_strict(monkeypatch):
    from validation import diagnostics
    x = _normal_returns(n=200)
    q = 5
    needed = 2 * 8 * (x.size - q) * (q + 1)
    # Exactly at the budget: allowed (the guard is a strict ">").
    monkeypatch.setattr(diagnostics, "MAX_WORKING_BYTES", needed)
    assert gbm_diagnostics(x, lags=(5,), arch_lags=q)["heteroskedasticity"]["arch_lm"]["pvalue"] is not None
    # One byte below the requirement: rejected before allocation.
    monkeypatch.setattr(diagnostics, "MAX_WORKING_BYTES", needed - 1)
    with pytest.raises(ValueError, match="MAX_WORKING_BYTES"):
        gbm_diagnostics(x, lags=(5,), arch_lags=q)


def test_tiny_relative_spread_stays_defined():
    # Relative spread ~1e-10 (about 4.5e5 ulps) is information, not rounding:
    # every test, including those on eps^2, must stay defined.
    x = 1.0 + 1e-10 * np.random.default_rng(5).normal(size=500)
    assert 1e-11 < np.ptp(x) / np.max(np.abs(x)) < 1e-8
    result = gbm_diagnostics(x, holm=True)
    assert result["multiple_testing"]["m"] == 11
    assert all(t["pvalue"] is not None for t in result["tests"])


def test_spread_between_absolute_tolerance_and_1e_11_stays_defined():
    # Relative spread ~1e-12 (~4.5e3 ulps) lies above the 64*eps absolute
    # tolerance on |eps| (~1.4e-14) and below 1e-11: pins the tolerance there.
    x = 1.0 + 1e-12 * np.random.default_rng(6).normal(size=500)
    assert 1e-13 < np.ptp(x) / np.max(np.abs(x)) < 1e-11
    result = gbm_diagnostics(x, holm=True)
    assert result["multiple_testing"]["m"] == 11
    assert all(t["pvalue"] is not None for t in result["tests"])


@pytest.mark.parametrize("x", [
    # Tick-size prices: ~81% zero returns.
    np.diff(np.log(0.01 * (1000 + np.cumsum(
        np.random.default_rng(0).choice([-1, 0, 0, 0, 0, 0, 0, 0, 0, 1], 2000))))),
    # One and two isolated spikes.
    np.where(np.arange(500) == 100, 0.01, 0.0),
    np.where(np.arange(500) == 100, 0.01, 0.0) - np.where(np.arange(500) == 300, 0.01, 0.0),
    # +-c with unequal counts: eps^2 is not constant.
    0.01 * np.where(np.random.default_rng(0).random(400) < 0.6, 1.0, -1.0),
])
def test_plausible_series_keep_squares_defined(x):
    result = gbm_diagnostics(x)
    assert result["multiple_testing"]["m"] == 11
