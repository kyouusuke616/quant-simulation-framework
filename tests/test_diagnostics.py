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
