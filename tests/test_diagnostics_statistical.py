"""Statistical and independent-reference tests of ``validation.diagnostics`` (E7.1).

Everything here is offline and seeded. Monte Carlo checks use binomial
standard errors: with R independent replicas and true rate p, the observed
rejection rate has SE = sqrt(p(1-p)/R); a +-3 SE band has two-sided coverage
~0.997 per test under the normal approximation. Each seed is fixed, so the
outcome is deterministic for a given NumPy/SciPy version; a different
version may draw different samples (and the band still applies).

The reference implementations below are written from the formulas, not
copied from the module: Ljung-Box from the autocorrelation definition,
ARCH-LM by OLS via the normal equations, JB from biased sample moments,
Anderson-Darling p-values from the ``nortest::ad.test`` branches typed here,
and Holm both as an O(m^2) loop and as the step-down rejection procedure.
"""

import json
import math
from functools import cache

import numpy as np
import pytest
from scipy import stats

from validation.diagnostics import _anderson_darling_pvalue, gbm_diagnostics, holm_adjust

ALPHA = 0.05
N_OBS = 750
TEST_NAMES = (
    "jarque_bera", "anderson_darling",
    "ljung_box_returns_lag5", "ljung_box_returns_lag10", "ljung_box_returns_lag20",
    "ljung_box_squared_lag5", "ljung_box_squared_lag10", "ljung_box_squared_lag20",
    "arch_lm", "skewness_z", "excess_kurtosis_z",
)


def _binomial_band(p, replicas, k=3.0):
    se = math.sqrt(p * (1 - p) / replicas)
    return p - k * se, p + k * se


def _normal_sample(rng, n=N_OBS):
    # Daily log returns of a GBM with mu ~ 0.1/yr, sigma ~ 0.19/yr (dt = 1/252).
    return rng.normal(0.0003, 0.012, size=n)


def _garch_sample(rng, a=0.15, b=0.80, n=N_OBS, burn=500, scale=0.01):
    """GARCH(1,1) with normal innovations and unit unconditional variance.

    h_t = w + a*e_{t-1}^2 + b*h_{t-1}, e_t = sqrt(h_t) z_t, w = 1 - a - b.
    The fourth moment exists because 3a^2 + 2ab + b^2 < 1 (0.9475 for the
    defaults), so r^2 autocorrelations are well defined. The first ``burn``
    draws are discarded to forget the start h_0 = 1.
    """
    w = 1.0 - a - b
    z = rng.standard_normal(n + burn)
    out = np.empty(n + burn)
    h, e = 1.0, 0.0
    for t in range(n + burn):
        h = w + a * e * e + b * h
        e = math.sqrt(h) * z[t]
        out[t] = e
    return scale * out[burn:]


@cache
def _rejection_rates(kind, replicas, seed):
    rng = np.random.default_rng(seed)
    gen = _normal_sample if kind == "normal" else _garch_sample
    counts = dict.fromkeys(TEST_NAMES, 0)
    for _ in range(replicas):
        for row in gbm_diagnostics(gen(rng), alpha=ALPHA)["tests"]:
            counts[row["name"]] += row["pvalue"] < ALPHA
    return {name: c / replicas for name, c in counts.items()}


# --------------------------------------------------------------------------
# 1. Size under H0 (i.i.d. normal returns, n = 750)
# --------------------------------------------------------------------------

def _check_size(replicas, seed):
    lo, hi = _binomial_band(ALPHA, replicas)
    rates = _rejection_rates("normal", replicas, seed)
    bad = {k: v for k, v in rates.items() if not lo <= v <= hi}
    assert not bad, f"size outside [{lo:.4f}, {hi:.4f}] with R={replicas}: {bad}; all: {rates}"


def test_size_under_iid_normal_fast():
    """R = 100, seed 20261129. Band 0.05 +- 3*sqrt(0.05*0.95/100) = [-0.015, 0.115].

    The lower limit is vacuous at R = 100; this fast version guards only
    against gross over-rejection. Measured (SciPy 1.18.1): JB 0.06, AD 0.05,
    LB(r) 0.05/0.04/0.04, LB(r^2) 0.08/0.04/0.05, ARCH 0.07, skew 0.05, kurt 0.04.
    """
    _check_size(100, 20261129)


@pytest.mark.slow
def test_size_under_iid_normal_slow():
    """R = 500, seed 20261128. Band 0.05 +- 3*sqrt(0.05*0.95/500) = [0.0208, 0.0792].

    Measured (SciPy 1.18.1): JB 0.068, AD 0.060, LB(r) 0.044/0.030/0.050,
    LB(r^2) 0.040/0.038/0.050, ARCH 0.046, skew 0.068, kurt 0.060. JB is not
    conservative here (0.068 > 0.05), consistent with its known liberal
    small-sample behaviour; it stays within the band. 11 correlated tests at
    ~0.997 coverage each: a spurious failure for a new seed is possible
    (<~3%), which is why the seed is fixed.
    """
    _check_size(500, 20261128)


# --------------------------------------------------------------------------
# 2. Power under GARCH(1,1) normal (a = 0.15, b = 0.80, n = 750, burn-in 500)
# --------------------------------------------------------------------------

def _check_power(replicas, seed):
    rates = _rejection_rates("garch", replicas, seed)
    for name in ("arch_lm", "ljung_box_squared_lag10"):
        assert rates[name] > 0.80, f"{name} power {rates[name]} <= 0.80 (R={replicas}); {rates}"


def test_power_under_garch_fast():
    """R = 50, seed 7102. Research MC: power ~1.0 for (0.15, 0.80) at n = 750.

    With true power >= 0.97 (lower (0.10, 0.85) case), P(<= 40/50 rejections)
    = Binom(50, 0.97).cdf(40) < 1e-5, so a failure signals a real defect.
    Measured: ARCH-LM(5) 1.00, LB(r^2, 10) 1.00. LB on r is not required to
    accept H0 here: under GARCH it over-rejects (heteroskedastic rho_k).
    """
    _check_power(50, 7102)


@pytest.mark.slow
def test_power_under_garch_slow():
    """R = 500, seed 7101; threshold 0.80 is > 25 SE below the measured 1.00.

    Measured: ARCH-LM(5) 1.000, LB(r^2, 10) 1.000. (Exploratory, not asserted:
    a = 0.10, b = 0.85, seed 7103, R = 500 gave 0.968 and 0.978.)
    """
    _check_power(500, 7101)


# --------------------------------------------------------------------------
# 3. Holm against independent implementations
# --------------------------------------------------------------------------

def _holm_loop(p):
    """O(m^2) Holm: adj_(k) = min(1, max_{j<=k} (m - j + 1) p_(j)), 1-based."""
    m = len(p)
    order = np.argsort(np.asarray(p, dtype=float), kind="mergesort")
    adj = [0.0] * m
    for k in range(m):
        worst = 0.0
        for j in range(k + 1):
            worst = max(worst, (m - j) * p[order[j]])
        adj[order[k]] = min(1.0, worst)
    return adj


def _holm_step_down_rejections(p, alpha):
    """Holm's procedure itself: reject H_(1..k) while p_(j) < alpha/(m - j + 1)."""
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    rejected = set()
    for j, i in enumerate(order):
        if p[i] < alpha / (m - j):
            rejected.add(i)
        else:
            break
    return rejected


_HOLM_CASES = [
    [0.5],
    [0.0],
    [1.0],
    [0.03, 0.01, 0.04, 0.02],
    [0.01, 0.01, 0.01, 0.2, 0.2],          # ties at both ends
    [0.04, 0.04, 0.001, 0.04],             # ties above the minimum
    [0.999, 0.9999, 0.99, 1.0],            # near 1: everything capped at 1
    [0.2, 0.01, 0.3],                      # cumulative max needed: 0.03, 0.4, 0.4
    [0.0, 0.0, 1.0],
]


@pytest.mark.parametrize("p", _HOLM_CASES)
def test_holm_matches_loop_reference_on_edge_cases(p):
    assert holm_adjust(p) == pytest.approx(_holm_loop(p), abs=1e-15)


def test_holm_cumulative_max_case_explicit():
    """Hand-computed: sorted (0.01, 0.2, 0.3), m = 3 -> 0.03, max(0.03, 0.4), max(0.4, 0.3)."""
    assert holm_adjust([0.2, 0.01, 0.3]) == pytest.approx([0.4, 0.03, 0.4], abs=1e-15)


def test_holm_matches_loop_and_step_down_on_random_vectors():
    """Seed 4242; 300 vectors with m in 1..15, ~1/3 with forced ties (rounded).

    Exact agreement to 1e-15 (same floating products). Rejection sets at a
    random alpha must equal Holm's step-down procedure (strict <, matching
    ``reject = p~ < alpha``); alpha is continuous so equality has probability 0.
    """
    rng = np.random.default_rng(4242)
    for case in range(300):
        m = int(rng.integers(1, 16))
        p = rng.uniform(0, 1, m) ** 3
        if case % 3 == 0:
            p = np.round(p, 1)
        p = p.tolist()
        adj = holm_adjust(p)
        assert adj == pytest.approx(_holm_loop(p), abs=1e-15)
        alpha = float(rng.uniform(0.001, 0.2))
        assert {i for i, a in enumerate(adj) if a < alpha} == _holm_step_down_rejections(p, alpha)


def test_holm_weak_fwer_under_global_null():
    """Seed 99, R = 20000, m = 10 i.i.d. U(0,1) p-values (global H0).

    Exact Holm FWER here = 1 - (1 - 0.05/10)^10 = 0.04889. Bound
    0.05 + 3*sqrt(0.05*0.95/20000) = 0.0546. Measured: 0.0491.
    """
    rng = np.random.default_rng(99)
    replicas = 20000
    hits = sum(any(a < ALPHA for a in holm_adjust(rng.uniform(size=10).tolist()))
               for _ in range(replicas))
    _, hi = _binomial_band(ALPHA, replicas)
    assert hits / replicas <= hi, hits / replicas


# --------------------------------------------------------------------------
# 4. Independent references
# --------------------------------------------------------------------------

def _ljung_box_manual(x, h):
    n = len(x)
    xbar = sum(x) / n
    d = [v - xbar for v in x]
    c0 = sum(v * v for v in d)
    q = 0.0
    for k in range(1, h + 1):
        ck = sum(d[t] * d[t - k] for t in range(k, n))
        q += (ck / c0) ** 2 / (n - k)
    return n * (n + 2) * q


def test_ljung_box_matches_from_scratch_formula_on_r_and_r2():
    """Seed 31, GARCH sample (non-trivial rho_k on r^2). rel 1e-9 covers sum order.

    p-values compared to chi2(h).sf of the manual Q (df = h, no fitted params).
    """
    x = _garch_sample(np.random.default_rng(31), n=400)
    res = gbm_diagnostics(x, lags=(1, 7, 15))
    for key, series in (("ljung_box_returns", x), ("ljung_box_squared", x * x)):
        for row in res["autocorrelation"][key]:
            q = _ljung_box_manual(series.tolist(), row["lag"])
            assert row["df"] == row["lag"]
            assert row["statistic"] == pytest.approx(q, rel=1e-9)
            assert row["pvalue"] == pytest.approx(stats.chi2.sf(q, row["lag"]), rel=1e-7, abs=1e-300)


def test_arch_lm_matches_normal_equation_ols():
    """Seed 32, GARCH and normal samples; q in {1, 5, 12}.

    T*R^2 with T = n - q from OLS by (X'X)^-1 X'y (``np.linalg.solve``),
    independent of the module's lstsq. eps^2 is rescaled to O(1) before
    solving so X'X is well conditioned (cond < 1e4 here); rel 1e-7 allows for
    the squared condition number of the normal equations. Single-regressor
    case cross-checked with ``numpy.polyfit``.
    """
    for seed, gen in ((32, _garch_sample), (33, _normal_sample)):
        x = gen(np.random.default_rng(seed))
        eps = x - x.mean()
        e2 = eps * eps / np.mean(eps * eps)
        n = e2.size
        for q in (1, 5, 12):
            y = e2[q:]
            X = np.column_stack([np.ones(n - q)] + [e2[q - j:n - j] for j in range(1, q + 1)])
            beta = np.linalg.solve(X.T @ X, X.T @ y)
            r2 = 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
            if q == 1:
                slope, icpt = np.polyfit(e2[:-1], y, 1)
                assert beta == pytest.approx([icpt, slope], rel=1e-8)
            row = gbm_diagnostics(x, arch_lags=q)["heteroskedasticity"]["arch_lm"]
            assert row["n_regression"] == n - q and row["df"] == q
            assert row["statistic"] == pytest.approx((n - q) * r2, rel=1e-7)
            assert row["pvalue"] == pytest.approx(stats.chi2.sf((n - q) * r2, q), rel=1e-6, abs=1e-300)


def _nortest_ad_pvalue(aa):
    """``nortest::ad.test`` (CRAN) p-value branches, typed independently."""
    if aa < 0.2:
        return 1 - math.exp(-13.436 + 101.14 * aa - 223.73 * aa ** 2)
    if aa < 0.34:
        return 1 - math.exp(-8.318 + 42.796 * aa - 59.938 * aa ** 2)
    if aa < 0.6:
        return math.exp(0.9177 - 4.279 * aa - 1.38 * aa ** 2)
    if aa < 10:
        return math.exp(1.2937 - 5.709 * aa + 0.0186 * aa ** 2)
    return 3.7e-24


@pytest.mark.parametrize("a_star", [0.05, 0.15, 0.2, 0.27, 0.34, 0.45, 0.6, 0.75, 1.0, 2.5, 9.9])
def test_ad_pvalue_matches_nortest_formula(a_star):
    """Every branch and boundary (0.2, 0.34, 0.6) of the 4-branch form; values
    below 0.2 give 1 - exp(<0) in (0, 1] so no clipping occurs. rel 1e-12:
    identical closed forms. A* >= 10 is not compared (nortest returns the
    constant 3.7e-24; the module keeps the formula up to 153 by design).
    """
    p, note = _anderson_darling_pvalue(a_star)
    assert note is None
    assert p == pytest.approx(min(1.0, max(0.0, _nortest_ad_pvalue(a_star))), rel=1e-12)


def test_ad_pvalue_on_data_matches_nortest_and_manual_a_star():
    """Seeds 40..59, normal and t(5) samples, n = 750: the public result's
    A* is rebuilt from a manual A^2 and its p-value is compared with nortest.
    """
    for seed in range(40, 60):
        rng = np.random.default_rng(seed)
        x = rng.standard_t(5, N_OBS) if seed % 2 else _normal_sample(rng)
        ad = gbm_diagnostics(x)["normality"]["anderson_darling"]
        n = x.size
        z = np.sort((x - x.mean()) / x.std(ddof=1))
        i = np.arange(1, n + 1)
        a2 = -n - np.mean((2 * i - 1) * (stats.norm.logcdf(z) + stats.norm.logsf(z[::-1])))
        aa = a2 * (1 + 0.75 / n + 2.25 / n ** 2)
        assert ad["modified_statistic"] == pytest.approx(aa, rel=1e-9)
        assert ad["pvalue"] == pytest.approx(_nortest_ad_pvalue(aa), rel=1e-8)


def test_ad_pvalue_close_to_scipy_table_interpolation():
    """Seed 41, 400 normal/t(10) samples with n = 750; only samples where
    ``scipy.stats.anderson(method='interpolate')`` is strictly inside (0.01, 0.15).

    SciPy interpolates linearly in p between the 5 Stephens table points
    (0.15, 0.10, 0.05, 0.025, 0.01) with critical values rounded to 3
    decimals. The closed form is ~exponential in A*, so the chord error is
    largest mid-interval: ~0.005 on [0.10, 0.15] and ~0.004 on [0.05, 0.10];
    rounding adds < 0.0005*|dp/dA| ~ 3e-4. Tolerance 0.01 = 2x that bound.
    At least 30 samples must fall inside the range so the check is not vacuous.
    """
    rng = np.random.default_rng(41)
    used, worst = 0, 0.0
    for k in range(400):
        x = _normal_sample(rng) if k % 2 else rng.standard_t(10, N_OBS)
        ref = float(stats.anderson(x, dist="norm", method="interpolate").pvalue)
        if not 0.01 < ref < 0.15:
            continue
        p = gbm_diagnostics(x)["normality"]["anderson_darling"]["pvalue"]
        worst = max(worst, abs(p - ref))
        used += 1
    assert used >= 30, used
    assert worst <= 0.01, worst


def test_jarque_bera_matches_manual_moment_formula():
    """Seeds 50..54, normal, t(4) and GARCH data. JB = n/6 (g1^2 + g2^2/4)
    with biased central moments; rel 1e-9 (sum-order rounding only)."""
    gens = (_normal_sample, lambda r: r.standard_t(4, N_OBS), _garch_sample)
    for seed in range(50, 55):
        rng = np.random.default_rng(seed)
        x = gens[seed % 3](rng)
        d = x - x.mean()
        m2, m3, m4 = (np.mean(d ** k) for k in (2, 3, 4))
        g1, g2 = m3 / m2 ** 1.5, m4 / m2 ** 2 - 3
        n = x.size
        jb = n / 6 * (g1 ** 2 + g2 ** 2 / 4)
        res = gbm_diagnostics(x)
        row = res["normality"]["jarque_bera"]
        assert row["df"] == 2
        assert row["statistic"] == pytest.approx(jb, rel=1e-9)
        assert row["pvalue"] == pytest.approx(math.exp(-jb / 2), rel=1e-7, abs=1e-300)  # chi2(2) sf
        assert res["moments"]["skewness"]["statistic"] == pytest.approx(g1, rel=1e-9, abs=1e-14)
        assert res["moments"]["excess_kurtosis"]["statistic"] == pytest.approx(g2, rel=1e-9, abs=1e-14)


def test_moment_standard_errors_match_empirical_dispersion():
    """Seed 2024, R = 4000 normal samples of n = 750 (g1, g2 vectorised).

    The relative SE of an empirical SD is ~ sqrt((kappa + 2)/(4R)), kappa
    being the excess kurtosis of the statistic, estimated from the replicas
    (~0 for g1, ~0.5-1 for g2 at n = 750): ~0.008 for g1 and ~0.009 for g2.
    Tolerance = 4 x that (~0.03-0.04): a false failure has probability
    < 1e-4, while an SE wrong by a factor (e.g. Var g2 with 6n instead of
    24n, or Var g1 off by > 4%) fails. The 0.8% gap between the exact and the
    asymptotic SE is below resolution and is not targeted. Means: g1 ~ 0 and
    E g2 = -6/(n+1) within 4 SE/sqrt(R). Also checks z = (g - E g)/SE.
    """
    rng = np.random.default_rng(2024)
    replicas = 4000
    sample = rng.standard_normal((replicas, N_OBS))
    g1 = stats.skew(sample, axis=1, bias=True)
    g2 = stats.kurtosis(sample, axis=1, fisher=True, bias=True)
    mom = gbm_diagnostics(sample[0])["moments"]
    for g, row in ((g1, mom["skewness"]), (g2, mom["excess_kurtosis"])):
        kappa = float(stats.kurtosis(g))
        tol = 4 * math.sqrt((kappa + 2) / (4 * replicas))
        assert abs(g.std(ddof=1) / row["se"] - 1) <= tol, (g.std(ddof=1), row["se"], tol)
        assert abs(g.mean() - row["expected_under_null"]) <= 4 * row["se"] / math.sqrt(replicas)
        assert row["z"] == pytest.approx((row["statistic"] - row["expected_under_null"]) / row["se"])
    assert mom["excess_kurtosis"]["expected_under_null"] == pytest.approx(-6 / (N_OBS + 1))


# --------------------------------------------------------------------------
# 5. Degenerate inputs and robustness (documented behaviour)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("returns, kwargs", [
    (np.full(40, -0.003), {}),                                # constant
    (np.linspace(-0.01, 0.01, 7), {"lags": (1,), "arch_lags": 1}),  # n = 7 < 8
    (np.linspace(-0.01, 0.01, 30), {"lags": (30,)}),         # lag == n
    (np.linspace(-0.01, 0.01, 30), {"lags": (31,)}),         # lag > n
])
def test_documented_value_errors(returns, kwargs):
    with pytest.raises(ValueError):
        gbm_diagnostics(returns, **kwargs)


def test_minimum_size_and_largest_lag_are_accepted():
    x = np.array([0.01, -0.02, 0.005, 0.03, -0.01, 0.0, 0.02, -0.015])
    res = gbm_diagnostics(x, lags=(7,), arch_lags=1)
    assert res["n"] == 8
    json.dumps(res, allow_nan=False)


def test_constant_r2_gives_undefined_ljung_box_squared_and_arch():
    """Alternating +-c: r^2 and eps^2 constant -> None + note, excluded from m."""
    res = gbm_diagnostics(np.tile([0.02, -0.02], 60), holm=True)
    rows = res["autocorrelation"]["ljung_box_squared"] + [res["heteroskedasticity"]["arch_lm"]]
    for row in rows:
        assert row["statistic"] is None and row["pvalue"] is None and row["reject"] is None
        assert isinstance(row["note"], str) and row["note"]
    assert res["multiple_testing"]["m"] == 7
    json.dumps(res, allow_nan=False)


@pytest.mark.xfail(strict=True, reason=(
    "confirmed defect at 8210c9a: eps^2 that is constant in exact arithmetic "
    "differs by ~1e-16 after rescaling/demeaning, the exact np.ptp(y) == 0 "
    "check misses it and OLS on rounding noise gives a spurious ARCH-LM"))
def test_constant_eps2_only_makes_arch_undefined():
    """x = c + d(-1)^t (c = 0.001, d = 0.002, n = 250, q = 1): r^2 takes two
    values (LB on r^2 defined and, correctly, rejecting), but eps = x - mean =
    +-d so eps^2 is constant and ARCH-LM must be undefined (None + note) as
    documented. At 8210c9a it returns LM ~ 124, p ~ 8e-29, R^2 ~ 0.498.
    strict=True: this xfail turns into a failure once the defect is fixed,
    so the marker must then be removed.
    """
    x = 0.001 + 0.002 * np.tile([1.0, -1.0], 125)
    res = gbm_diagnostics(x, arch_lags=1, holm=True)
    assert all(r["pvalue"] is not None for r in res["autocorrelation"]["ljung_box_squared"])
    arch = res["heteroskedasticity"]["arch_lm"]
    assert arch["pvalue"] is None and arch["note"]
    assert res["multiple_testing"]["m"] == 10 and "arch_lm" not in res["multiple_testing"]["holm"]


def test_heavy_tailed_t3_output_is_strict_json():
    """Seeds 60..79, t(3) (infinite 4th moment) at scales 1e-200..1e200, plus a
    Cauchy sample that drives A* above 153 (p = 0.0 with a ``note``)."""
    for seed in range(60, 80):
        rng = np.random.default_rng(seed)
        x = rng.standard_t(3, N_OBS) * 10.0 ** rng.integers(-200, 201)
        res = gbm_diagnostics(x, holm=True)
        text = json.dumps(res, allow_nan=False)
        assert json.loads(text)["n"] == N_OBS
        for row in res["tests"]:
            assert 0.0 <= row["pvalue"] <= 1.0
    res = gbm_diagnostics(np.random.default_rng(3).standard_cauchy(N_OBS))
    ad = res["normality"]["anderson_darling"]
    assert ad["modified_statistic"] >= 153 and ad["pvalue"] == 0.0 and "note" in ad
    json.dumps(res, allow_nan=False)
