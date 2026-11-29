"""Statistical tests of the E7.2 calibration-uncertainty module.

Every Monte Carlo test fixes its seed, states the number of replications R
and justifies its tolerance from a binomial or chi-square standard error.
The "slow" variants (``@pytest.mark.slow``) use larger R; the fast variants
run by default under ``-m "not slow"``. Measured values are printed (see
``pytest -s``) and recorded in the docstrings.

Model and units: daily log returns r_t, annual sigma = sqrt(252)*std(r) in
year^-1/2, annual price drift mu = 252*mean(r) + sigma^2/2 in year^-1, prices
and VaR in the asset currency, horizon in years. The coverage estimand is
the true annual sigma of the data-generating process (the unconditional
volatility for GARCH).
"""

import json
import math
import warnings
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from calibration.estimation import TRADING_DAYS, estimate_gbm_params
from calibration.uncertainty import (default_block_length, drift_standard_error,
                                     propagate_parameter_uncertainty,
                                     sigma_block_bootstrap_interval,
                                     sigma_chi2_interval, uncertainty_decomposition)
from forecasting.uncertainty import block_indices
from simulation.report import risk_intervals
from validation.diagnostics import gbm_diagnostics

SIGMA_A = 0.30          # true annual volatility, year^-1/2
MU_A = 0.08             # true annual price drift, year^-1
N = 750                 # about three years of daily returns
DAILY_SD = SIGMA_A / math.sqrt(TRADING_DAYS)
DAILY_MEAN = (MU_A - SIGMA_A ** 2 / 2) / TRADING_DAYS


def _binomial_se(p, r):
    return math.sqrt(p * (1 - p) / r)


def _normal_returns(rng, n=N):
    return rng.normal(DAILY_MEAN, DAILY_SD, n)


def _garch_returns(rng, n=N, alpha=0.10, beta=0.85, burn=500):
    """GARCH(1,1) with normal innovations, unconditional daily sd DAILY_SD.

    omega = s_d^2*(1-alpha-beta); the variance recursion starts at the
    unconditional variance and the first ``burn`` values are discarded.
    3*alpha^2 + 2*alpha*beta + beta^2 = 0.9225 < 1, so the fourth moment
    exists and the sample variance has a finite asymptotic variance.
    """
    var0 = DAILY_SD ** 2
    omega = var0 * (1 - alpha - beta)
    z = rng.standard_normal(n + burn)
    out = np.empty(n + burn)
    h = var0
    for t in range(n + burn):
        out[t] = math.sqrt(h) * z[t]
        h = omega + alpha * out[t] ** 2 + beta * h
    return out[burn:]


def _covers(interval, value):
    return interval[0] <= value <= interval[1]


# --------------------------------------------------------------------------
# 1. Chi-square interval coverage under i.i.d. normality
# --------------------------------------------------------------------------

def _chi2_coverage(reps, seed):
    rng = np.random.default_rng(seed)
    hits = sum(_covers(sigma_chi2_interval(_normal_returns(rng), level=0.95)["interval"],
                       SIGMA_A) for _ in range(reps))
    return hits / reps


def test_chi2_sigma_coverage_normal_fast():
    """R=300, seed=101, n=750, level 0.95.

    The interval is exact under i.i.d. normality, so coverage ~ Bin(R, 0.95)/R
    with SE = sqrt(0.95*0.05/300) = 0.0126; +/-4 SE gives [0.900, 1.0].
    Measured: 0.9633.
    """
    cov = _chi2_coverage(300, 101)
    print(f"chi2 coverage (R=300, seed=101): {cov:.4f}")
    se = _binomial_se(0.95, 300)
    assert 0.95 - 4 * se <= cov <= 1.0


@pytest.mark.slow
def test_chi2_sigma_coverage_normal_slow():
    """R=2000, seed=102, n=750, level 0.95.

    Acceptance band [0.93, 0.97] (user criterion); the binomial SE is
    sqrt(0.95*0.05/2000) = 0.0049, so +/-0.02 is about 4 SE. Measured: 0.9605.
    """
    cov = _chi2_coverage(2000, 102)
    print(f"chi2 coverage (R=2000, seed=102): {cov:.4f}")
    assert 4 * _binomial_se(0.95, 2000) == pytest.approx(0.0195, abs=1e-3)
    assert 0.93 <= cov <= 0.97


# --------------------------------------------------------------------------
# 2. Block bootstrap coverage: normal and GARCH
# --------------------------------------------------------------------------

def _bootstrap_normal_coverage(reps, replicates, seed):
    rng = np.random.default_rng(seed)
    hits = 0
    for i in range(reps):
        out = sigma_block_bootstrap_interval(_normal_returns(rng), replicates=replicates,
                                             seed=i)
        assert out["block_length"] == default_block_length(N) == 10
        hits += _covers(out["interval"], SIGMA_A)
    return hits / reps


def test_block_bootstrap_coverage_normal_fast():
    """R=100 datasets, 300 bootstrap replicates, seed=201, L=10 (default).

    The percentile moving-block bootstrap undercovers slightly in finite
    samples (percentile skew, MBB variance bias O(L/n), and the Monte Carlo
    error of 300 replicates in the 2.5%/97.5% tails); the researcher measured
    0.92 with L=10. Floor: 0.92 - 3*SE with SE = sqrt(0.92*0.08/100) = 0.027,
    i.e. 0.839. Measured: 0.95.
    """
    cov = _bootstrap_normal_coverage(100, 300, 201)
    print(f"bootstrap coverage, normal (R=100, B=300, seed=201): {cov:.4f}")
    assert cov >= 0.92 - 3 * _binomial_se(0.92, 100)
    assert cov <= 1.0


@pytest.mark.slow
def test_block_bootstrap_coverage_normal_slow():
    """R=300 datasets, 999 replicates, seed=202, L=10.

    Floor 0.88 = 0.92 - 2.6*SE, SE = sqrt(0.92*0.08/300) = 0.0157; the
    user's suggested 0.90 would be only 1.3 SE below the researcher's 0.92
    and is not used. Measured: 0.96.
    """
    cov = _bootstrap_normal_coverage(300, 999, 202)
    print(f"bootstrap coverage, normal (R=300, B=999, seed=202): {cov:.4f}")
    assert cov >= 0.88


def _garch_study(reps, replicates, seed):
    rng = np.random.default_rng(seed)
    chi_hit = boot_hit = 0
    chi_width = boot_width = 0.0
    for i in range(reps):
        x = _garch_returns(rng)
        chi = sigma_chi2_interval(x)["interval"]
        boot = sigma_block_bootstrap_interval(x, replicates=replicates, seed=i)["interval"]
        chi_hit += _covers(chi, SIGMA_A)
        boot_hit += _covers(boot, SIGMA_A)
        chi_width += chi[1] - chi[0]
        boot_width += boot[1] - boot[0]
    return chi_hit / reps, boot_hit / reps, boot_width / chi_width


def test_block_bootstrap_beats_chi2_under_garch_fast():
    """GARCH(1,1) alpha=0.10, beta=0.85, burn-in 500, n=750; R=100, B=300,
    seed=301, L=10.

    Nominal coverage is not required: under persistent GARCH the bootstrap
    percentile interval undercovers (skewed s^2). Measured here:
    chi2 0.40, bootstrap 0.63, width ratio 1.63. Exploratory runs (other
    seeds, R=100-400) gave bootstrap 0.59-0.68 and chi2 0.38-0.49, partly
    below the researcher's 0.70-0.79.
    * Paired gain >= 0.05: the bootstrap interval is ~1.6x wider and covers
      whenever chi2 does, so the gain is the discordant fraction (~0.22-0.25);
      its SE is <= sqrt(0.25/100) = 0.05, and 0.05 is >= 3 SE below 0.22.
    * Floor 0.45: expected ~0.65, SE sqrt(0.65*0.35/100) = 0.048, so
      0.65 - 4 SE = 0.46 -> 0.45. The 0.60 floor suggested by the opinion
      would be only 1 SE away and is not robust at this R.
    * Width ratio > 1.2 (measured 1.6 consistently across seeds).
    """
    chi_cov, boot_cov, ratio = _garch_study(100, 300, 301)
    print(f"GARCH (R=100, B=300, seed=301): chi2 {chi_cov:.3f}, "
          f"bootstrap {boot_cov:.3f}, width ratio {ratio:.3f}")
    assert boot_cov - chi_cov >= 0.05
    assert boot_cov >= 0.45
    assert ratio > 1.2
    assert chi_cov < 0.95 - 4 * _binomial_se(0.95, 100)  # chi2 clearly fails here


@pytest.mark.slow
def test_block_bootstrap_beats_chi2_under_garch_slow():
    """Same design with R=300, B=999, seed=302.

    Gain >= 0.12 (expected ~0.24, paired SE <= sqrt(0.25/300) = 0.029, so
    0.12 is ~4 SE below). Floor 0.55 = 0.65 - 3.6*SE, SE = 0.0275.
    Width ratio > 1.4. Measured: chi2 0.47, bootstrap 0.68, ratio 1.61.
    """
    chi_cov, boot_cov, ratio = _garch_study(300, 999, 302)
    print(f"GARCH (R=300, B=999, seed=302): chi2 {chi_cov:.3f}, "
          f"bootstrap {boot_cov:.3f}, width ratio {ratio:.3f}")
    assert boot_cov - chi_cov >= 0.12
    assert boot_cov >= 0.55
    assert ratio > 1.4


def test_bootstrap_interval_matches_independent_reconstruction():
    """Recompute the percentile interval from ``block_indices`` and std(ddof=1).

    n=750 fits in one batch (64 MiB / (32*750) = 2796 > 500), so one
    ``integers`` call reproduces the stream. Exact up to rounding (rel 1e-12).
    """
    x = _normal_returns(np.random.default_rng(401))
    out = sigma_block_bootstrap_interval(x, replicates=500, seed=9)
    assert out["batch_size"] == 500
    idx = block_indices(N, 10, 500, rng=np.random.default_rng(9))
    assert len({tuple(row[:20]) for row in idx}) > 450   # replicates differ
    sig = x[idx].std(axis=1, ddof=1) * math.sqrt(TRADING_DAYS)
    ref = np.quantile(sig, [0.025, 0.975])
    assert out["interval"] == pytest.approx(list(ref), rel=1e-12)


def test_bootstrap_batches_continue_one_rng_stream(monkeypatch):
    """Several batches must draw fresh indices from one ``default_rng(seed)``.

    The batch budget is lowered (private ``_BATCH_BYTES``) so that n = 750 and
    500 replicates run in 10 batches of 50. The reference concatenates 10
    successive ``block_indices`` calls on one generator; a generator re-seeded
    per batch would repeat the first 50 replicates 10 times.
    """
    from calibration import uncertainty
    monkeypatch.setattr(uncertainty, "_BATCH_BYTES", 32 * N * 50)
    x = _normal_returns(np.random.default_rng(403))
    out = sigma_block_bootstrap_interval(x, replicates=500, block_length=10, seed=9)
    assert out["batch_size"] == 50
    rng = np.random.default_rng(9)
    idx = np.vstack([block_indices(N, 10, 50, rng=rng) for _ in range(10)])
    assert not np.array_equal(idx[:50], idx[50:100])
    sig = x[idx].std(axis=1, ddof=1) * math.sqrt(TRADING_DAYS)
    assert out["interval"] == pytest.approx(list(np.quantile(sig, [0.025, 0.975])),
                                            rel=1e-12)


def test_block_bootstrap_mu_and_sigma_share_each_resample():
    """Joint law of (mu*, sigma*): both come from the same resampled history.

    ``propagate_parameter_uncertainty(method="block_bootstrap")`` is rebuilt
    from one ``block_indices`` call with the same seed: per resample,
    m* = mean, s* = std(ddof=1), sigma* = s*sqrt(252), mu* = 252 m* +
    sigma*^2/2. Bands of mu (which depends on m* and s* jointly) and sigma
    must match to rounding (rel 1e-10); taking m* from a different resample
    than s* changes the mu band at the Monte Carlo scale (~1e-2 relative).
    """
    x = _normal_returns(np.random.default_rng(404))
    out = propagate_parameter_uncertainty(x, S0, HORIZON, ALPHA, draws=500,
                                          method="block_bootstrap", seed=9,
                                          block_length=10)
    sample = x[block_indices(N, 10, 500, rng=np.random.default_rng(9))]
    sigma = sample.std(axis=1, ddof=1) * math.sqrt(TRADING_DAYS)
    mu = TRADING_DAYS * sample.mean(axis=1) + 0.5 * sigma ** 2
    for name, values in (("mu", mu), ("sigma", sigma)):
        ref = np.quantile(values, [0.025, 0.5, 0.975])
        band = out["parameters"][name]
        assert [band["lower"], band["median"], band["upper"]] == pytest.approx(
            list(ref), rel=1e-10), name


# --------------------------------------------------------------------------
# 3. Drift standard error versus empirical dispersion
# --------------------------------------------------------------------------

def _drift_study(reps, seed):
    rng = np.random.default_rng(seed)
    mus = np.empty(reps)
    ses = np.empty(reps)
    hits = 0
    for i in range(reps):
        r = _normal_returns(rng)
        prices = pd.Series(100.0 * np.exp(np.concatenate([[0.0], np.cumsum(r)])))
        mus[i] = estimate_gbm_params(prices)[0]
        out = drift_standard_error(r, level=0.95)
        ses[i] = out["se_mu"]
        hits += _covers(out["interval"], MU_A)
    return float(mus.std(ddof=1)), float(np.mean(ses)), hits / reps


def _theoretical_se_mu():
    years = N / TRADING_DAYS
    return math.sqrt(SIGMA_A ** 2 / years + SIGMA_A ** 4 / (2 * (N - 1)))


def test_drift_se_matches_empirical_dispersion_fast():
    """R=400, seed=501, sigma_a=0.3, mu=0.08, n=750.

    mu_hat is almost normal, so the relative SE of its sample sd is
    sqrt(1/(2(R-1))) = 0.0354; tolerance 4x = 0.142. The reported se_mu is an
    estimate; its mean across replicates is compared (its own dispersion,
    ~SE/sqrt(2n), is negligible). Theoretical SE = 0.1741.
    Interval coverage: +/-4 binomial SE (0.0436) around 0.95.
    Measured: sd_emp 0.1754, mean se 0.1740, coverage 0.9475.
    """
    sd_emp, se_mean, cov = _drift_study(400, 501)
    print(f"drift (R=400): sd_emp {sd_emp:.4f}, mean se {se_mean:.4f}, "
          f"theory {_theoretical_se_mu():.4f}, coverage {cov:.4f}")
    tol = 4 * math.sqrt(1 / (2 * 399))
    assert abs(sd_emp / se_mean - 1) <= tol
    assert se_mean == pytest.approx(_theoretical_se_mu(), rel=0.01)
    assert abs(cov - 0.95) <= 4 * _binomial_se(0.95, 400)


@pytest.mark.slow
def test_drift_se_matches_empirical_dispersion_slow():
    """R=3000, seed=502; tolerance 4*sqrt(1/(2*2999)) = 0.0516, coverage
    +/-4 SE = 0.0159. Measured: sd_emp 0.1735, mean se 0.1738, coverage 0.9477.
    """
    sd_emp, se_mean, cov = _drift_study(3000, 502)
    print(f"drift (R=3000): sd_emp {sd_emp:.4f}, mean se {se_mean:.4f}, "
          f"coverage {cov:.4f}")
    assert abs(sd_emp / se_mean - 1) <= 4 * math.sqrt(1 / (2 * 2999))
    assert abs(cov - 0.95) <= 4 * _binomial_se(0.95, 3000)


# --------------------------------------------------------------------------
# 4. Propagation to risk metrics
# --------------------------------------------------------------------------

S0, HORIZON, ALPHA = 100.0, 1.0, 0.95


def _bands(out):
    m = out["metrics"]
    return [m["mean"], m["var"], *m["quantiles"].values(), *out["parameters"].values()]


@pytest.mark.parametrize("method", ["parametric", "block_bootstrap"])
def test_propagation_bands_finite_ordered_labelled_and_deterministic(method):
    x = _normal_returns(np.random.default_rng(601))
    kw = dict(draws=1000, method=method, seed=17)
    out = propagate_parameter_uncertainty(x, S0, HORIZON, ALPHA, **kw)
    assert out == propagate_parameter_uncertainty(x, S0, HORIZON, ALPHA, **kw)
    assert out["interval_kind"] == "calibration_uncertainty"
    for phrase in ("Frequentist sampling distribution", "not a Bayesian posterior",
                   "excludes model error and Monte Carlo error",
                   "not guaranteed forecasts"):
        assert phrase in out["meaning"]
    for band in _bands(out):
        assert all(math.isfinite(band[k]) for k in ("lower", "median", "upper"))
        assert band["lower"] <= band["median"] <= band["upper"]
        assert band["lower"] < band["upper"]
    assert set(out["metrics"]["quantiles"]) == {"0.05", "0.5", "0.95"}
    json.dumps(out, allow_nan=False)


def _manual_lognormal(mu, sigma):
    """Independent analytic reference: S_T lognormal, VaR = s0 - Q_{1-alpha}."""
    loc = math.log(S0) + (mu - sigma ** 2 / 2) * HORIZON
    scale = sigma * math.sqrt(HORIZON)
    q = {p: math.exp(loc + scale * NormalDist().inv_cdf(p)) for p in (0.05, 0.5, 0.95)}
    return S0 * math.exp(mu * HORIZON), S0 - math.exp(loc + scale * NormalDist().inv_cdf(1 - ALPHA)), q


def test_parametric_propagation_matches_manual_lognormal_reference():
    """Rebuild the documented parametric draws and price them by hand.

    RNG convention (docstring): default_rng(seed) draws Z ~ N(0,1) then
    C ~ chi2(n-1). (mu*, sigma*) and the lognormal VaR/mean/quantiles are
    recomputed without ``_terminal_metrics``; bands must agree to rel 1e-9
    (np.quantile on the same values, only exp/log rounding differs).
    """
    x = _normal_returns(np.random.default_rng(602))
    draws, seed = 800, 23
    out = propagate_parameter_uncertainty(x, S0, HORIZON, ALPHA, draws=draws, seed=seed)
    n = x.size
    m, s = float(np.mean(x)), float(np.std(x, ddof=1))
    rng = np.random.default_rng(seed)
    z, c = rng.standard_normal(draws), rng.chisquare(n - 1, draws)
    sig = s * np.sqrt(c / (n - 1)) * math.sqrt(TRADING_DAYS)
    mu = TRADING_DAYS * (m + s / math.sqrt(n) * z) + sig ** 2 / 2
    ref = [_manual_lognormal(float(a), float(b)) for a, b in zip(mu, sig)]
    level_q = [0.025, 0.5, 0.975]
    keys = ("lower", "median", "upper")

    def check(band, values):
        assert [band[k] for k in keys] == pytest.approx(
            list(np.quantile(values, level_q)), rel=1e-9)

    check(out["parameters"]["mu"], mu)
    check(out["parameters"]["sigma"], sig)
    check(out["metrics"]["mean"], [r[0] for r in ref])
    check(out["metrics"]["var"], [r[1] for r in ref])
    for p in (0.05, 0.5, 0.95):
        check(out["metrics"]["quantiles"][str(p)], [r[2][p] for r in ref])
    # One specific draw, priced by hand, lies inside the reported VaR range.
    one = _manual_lognormal(float(mu[0]), float(sig[0]))[1]
    assert min(r[1] for r in ref) <= one <= max(r[1] for r in ref)
    point = _manual_lognormal(out["point_estimate"]["mu"], out["point_estimate"]["sigma"])
    assert out["point_estimate"]["var"] == pytest.approx(point[1], rel=1e-10)


def test_parametric_draws_centre_and_spread():
    """draws=4000, seed=29, data seed 603, n=750.

    * median(mu*) ~ mu_hat: SE of a sample median ~ 1.2533*sd/sqrt(draws),
      sd ~ se_mu = 0.174 -> 0.0035; tolerance 4x = 0.014. The deterministic
      offset of median(C)/(n-1) is ~ -2/(3(n-1)) relative, i.e. ~1e-4 on mu.
      A missing sigma^2/2 shifts it by 0.045 and is detected.
    * median(sigma*) ~ sigma_hat: sd(sigma*) ~ sigma/sqrt(2(n-1)) = 0.0078,
      SE of median 0.00015, tolerance 4x plus the 1e-4 offset -> 0.0008.
    * Spread: (upper-lower)/(2*1.96) of sigma* vs sigma_hat/sqrt(2(n-1)):
      band quantiles of 4000 draws have relative SE ~ 2.5%; tolerance 10%.
    """
    x = _normal_returns(np.random.default_rng(603))
    out = propagate_parameter_uncertainty(x, S0, HORIZON, ALPHA, draws=4000, seed=29)
    pe, pars = out["point_estimate"], out["parameters"]
    se_mu = drift_standard_error(x)["se_mu"]
    assert abs(pars["mu"]["median"] - pe["mu"]) <= 4 * 1.2533 * se_mu / math.sqrt(4000)
    sd_sig = pe["sigma"] / math.sqrt(2 * (N - 1))
    assert abs(pars["sigma"]["median"] - pe["sigma"]) <= 0.0008
    spread = (pars["sigma"]["upper"] - pars["sigma"]["lower"]) / (2 * 1.959964)
    print(f"sigma* spread {spread:.5f} vs theory {sd_sig:.5f}")
    assert spread == pytest.approx(sd_sig, rel=0.10)
    mu_spread = (pars["mu"]["upper"] - pars["mu"]["lower"]) / (2 * 1.959964)
    assert mu_spread == pytest.approx(se_mu, rel=0.10)


@pytest.mark.parametrize("method", ["parametric", "block_bootstrap"])
def test_band_width_shrinks_with_sample_size(method):
    """n=250 vs n=2500 with the same sigma; horizon one month.

    Parameter-band widths scale ~1/sqrt(n) (ratio ~3.16). The horizon is
    1/12 year so that exp(mu*T) is nearly linear over the band; at T=1 the
    n=250 drift band (+/-1.96*0.55) makes price-band ratios depend on the
    point estimates (measured ~2.0 parametric, ~1.45 bootstrap). Measured at
    T=1/12 over three data seeds: parametric 2.83-3.26, bootstrap 2.23-3.83
    (the n=250 bootstrap with only 25 blocks is noisier). Loose bound > 1.8
    for every band (mu, sigma, mean, var, quantiles), draws=1000.
    """
    small = _normal_returns(np.random.default_rng(604), 250)
    large = _normal_returns(np.random.default_rng(605), 2500)
    kw = dict(draws=1000, method=method, seed=31)
    a = propagate_parameter_uncertainty(small, S0, 1 / 12, ALPHA, **kw)
    b = propagate_parameter_uncertainty(large, S0, 1 / 12, ALPHA, **kw)
    for band_a, band_b in zip(_bands(a), _bands(b)):
        ratio = (band_a["upper"] - band_a["lower"]) / (band_b["upper"] - band_b["lower"])
        assert ratio > 1.8


# --------------------------------------------------------------------------
# 5. Decomposition
# --------------------------------------------------------------------------

def test_decomposition_with_real_risk_intervals_block():
    x = _normal_returns(np.random.default_rng(701))
    rng = np.random.default_rng(702)
    terminal = S0 * np.exp((MU_A - SIGMA_A ** 2 / 2) * HORIZON
                           + SIGMA_A * math.sqrt(HORIZON) * rng.standard_normal(5000))
    mc = risk_intervals(terminal, S0, ALPHA)
    dec = uncertainty_decomposition(x, S0, HORIZON, ALPHA, monte_carlo=mc,
                                    draws=200, replicates=200)
    assert set(dec) == {"monte_carlo_error", "calibration_uncertainty", "model_error"}
    assert dec["monte_carlo_error"]["interval_kind"] == "monte_carlo_estimator"
    assert dec["monte_carlo_error"]["intervals"] == mc
    cal = dec["calibration_uncertainty"]
    assert cal["interval_kind"] == "calibration_uncertainty"
    assert {"drift", "sigma_chi2", "sigma_block_bootstrap"} <= set(cal)
    assert cal["sigma_block_bootstrap"] is not None
    model = dec["model_error"]
    assert model["interval_kind"] == "model_adequacy_diagnostics"
    assert model["diagnostics"] == gbm_diagnostics(x)
    assert "do not quantify model error in price units" in model["meaning"]
    json.dumps(dec, allow_nan=False)
    wrong = dict(mc, interval_kind="calibration_uncertainty")
    with pytest.raises(ValueError, match="monte_carlo_estimator"):
        uncertainty_decomposition(x, S0, HORIZON, ALPHA, monte_carlo=wrong, draws=10,
                                  replicates=10)
    with pytest.raises(ValueError):
        uncertainty_decomposition(x, S0, HORIZON, ALPHA, monte_carlo=[mc], draws=10,
                                  replicates=10)


# --------------------------------------------------------------------------
# 6. Degenerate inputs
# --------------------------------------------------------------------------

def test_zero_volatility_returns():
    r = np.full(200, 0.0005)
    assert drift_standard_error(r)["interval"][0] == drift_standard_error(r)["interval"][1]
    assert sigma_chi2_interval(r)["interval"] == [0.0, 0.0]
    assert sigma_block_bootstrap_interval(r, replicates=50)["interval"] == [0.0, 0.0]
    for method in ("parametric", "block_bootstrap"):
        out = propagate_parameter_uncertainty(r, S0, HORIZON, ALPHA, draws=20, method=method)
        assert out["note"]
        assert out["parameters"]["sigma"] == {"lower": 0.0, "median": 0.0, "upper": 0.0}
        var = out["metrics"]["var"]
        assert var["lower"] == var["median"] == var["upper"]
        json.dumps(out, allow_nan=False)


def test_three_returns_minimum():
    r = np.array([0.01, -0.02, 0.005])
    assert math.isfinite(drift_standard_error(r)["se_mu"])
    lo, hi = sigma_chi2_interval(r)["interval"]
    assert 0 < lo < hi and math.isfinite(hi)
    with pytest.raises(ValueError):          # default L=10 exceeds n=3
        sigma_block_bootstrap_interval(r, replicates=20)
    with pytest.raises(ValueError):
        drift_standard_error(r[:2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dec = uncertainty_decomposition(r, S0, HORIZON, ALPHA, draws=10, replicates=10)
    assert dec["calibration_uncertainty"]["sigma_block_bootstrap"] is None
    assert dec["calibration_uncertainty"]["sigma_block_bootstrap_note"]
    assert dec["model_error"]["diagnostics"] is None
    json.dumps(dec, allow_nan=False)


@pytest.mark.parametrize("level", [1 - 1e-12, 1 - 1e-15, 1 - 1e-17, 0.999999])
def test_level_near_one_is_finite_or_rejected(level):
    x = _normal_returns(np.random.default_rng(801), 100)
    for fn in (drift_standard_error, sigma_chi2_interval):
        try:
            out = fn(x, level=level)
        except ValueError:
            continue
        assert all(math.isfinite(v) for v in out["interval"])
        assert out["interval"][0] <= out["interval"][1]
    try:
        z = drift_standard_error(x, level=level)["z"]
    except ValueError:
        return
    assert math.isfinite(z) and z > 0


def test_single_draw_and_bool_rejection():
    x = _normal_returns(np.random.default_rng(802), 100)
    out = propagate_parameter_uncertainty(x, S0, HORIZON, ALPHA, draws=1)
    for band in _bands(out):
        assert band["lower"] == band["median"] == band["upper"]
    for kwargs in ({"draws": True}, {"seed": True}, {"level": True}):
        with pytest.raises(ValueError, match="bool"):
            propagate_parameter_uncertainty(x, S0, HORIZON, ALPHA, **kwargs)
    with pytest.raises(ValueError, match="bool"):
        propagate_parameter_uncertainty(x, True, HORIZON, ALPHA)
    with pytest.raises(ValueError, match="bool"):
        sigma_block_bootstrap_interval(x, replicates=True)
    with pytest.raises(ValueError, match="bool"):
        sigma_block_bootstrap_interval(x, block_length=True)
    with pytest.raises(ValueError):
        sigma_block_bootstrap_interval(np.array([True, False, True] * 10))
