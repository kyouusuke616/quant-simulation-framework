"""Goodness-of-fit diagnostics for the i.i.d. normal log-return hypothesis of GBM.

Under constant-parameter GBM, daily log returns
``r_t = ln(S_t) - ln(S_{t-1})`` are i.i.d. N((mu - sigma^2/2)*dt, sigma^2*dt)
with dt = 1/252 years. These diagnostics test that hypothesis on historical
returns (for example, the output of ``calibration.estimation.log_returns``):
normality (Jarque-Bera, Anderson-Darling, skewness and excess kurtosis),
linear dependence (Ljung-Box on r) and volatility clustering (Ljung-Box on the
squared demeaned returns eps^2 = (r - mean r)^2 and Engle's ARCH-LM on the
same eps^2).

They measure **model error** (adequacy of the i.i.d. normal GBM law). They are
not Monte Carlo error (sampling noise of simulated estimators) and not
calibration uncertainty (sampling distribution of fitted mu and sigma).
A non-rejection is not evidence that GBM is correct, and several p-values from
the same data are not corrected for multiple testing unless ``holm=True``.

Implemented and checked with SciPy 1.18.1 and NumPy 2.5.3 (the Jarque-Bera
statistic and p-value and the Anderson-Darling A^2 were compared with
SciPy/manual references; the other tests with manual formulas). Units: the input is a
dimensionless daily log return; every statistic is invariant to rescaling of
the data, which is used internally (division by max|r|) to keep r^4 finite.
No RNG, simulation, network access or persistence is used in this module.
"""

import inspect
import math
from collections.abc import Iterable, Sequence
from numbers import Integral, Real
from typing import Any

import numpy as np
from scipy import stats

from simulation.base import BaseStochasticSimulator

MIN_OBSERVATIONS = 8

# Memory budget for the ARCH-LM auxiliary regression, shared with the
# simulators (256 MiB). The design matrix (n - q) x (q + 1) float64 plus the
# copy LAPACK's least squares makes are estimated before allocation.
MAX_WORKING_BYTES = BaseStochasticSimulator.MAX_WORKING_BYTES

# A scaled series (max|y| = 1) whose spread is at most this many float64 ulps
# of max|y| is treated as constant. Rounding of the scaling, squaring and the
# centring y - mean(y) (pairwise summation: error of order log2(n) ulps, i.e.
# < 64 for any n below 2^64) produces spreads of a few ulps; variation of
# that size carries no information, and its autocorrelation is an artefact.
_DEGENERATE_ULPS = 64

_REF_JB = ("Jarque & Bera (1980), Economics Letters 6(3):255-259, "
           "doi:10.1016/0165-1765(80)90024-5; Jarque & Bera (1987), International "
           "Statistical Review 55(2):163-172, doi:10.2307/1403192")
_REF_AD = ("Anderson & Darling (1952), Annals of Mathematical Statistics 23(2):193-212, "
           "doi:10.1214/aoms/1177729437; Stephens (1974), JASA 69(347):730-737, "
           "doi:10.1080/01621459.1974.10480196; D'Agostino & Stephens (1986), "
           "Goodness-of-Fit Techniques, Marcel Dekker, Table 4.9")
_REF_LB = ("Ljung & Box (1978), Biometrika 65(2):297-303, doi:10.1093/biomet/65.2.297")
_REF_ML = ("McLeod & Li (1983), Journal of Time Series Analysis 4(4):269-273, "
           "doi:10.1111/j.1467-9892.1983.tb00373.x; " + _REF_LB)
_REF_ARCH = ("Engle (1982), Econometrica 50(4):987-1007, doi:10.2307/1912773")
_REF_MOM = ("Joanes & Gill (1998), Journal of the Royal Statistical Society D "
            "47(1):183-189, doi:10.1111/1467-9884.00122")
_REF_HOLM = ("Holm (1979), Scandinavian Journal of Statistics 6(2):65-70, "
             "doi:10.2307/4615733")

# The D'Agostino & Stephens (1986) table behind the closed form ends at
# A* = 10; beyond it the p-value is reported as the upper bound 3.7e-24, the
# same convention as R's nortest::ad.test.
_AD_TABLE_MAX = 10.0
_AD_PVALUE_BOUND = 3.7e-24

_ANDERSON_ACCEPTS_METHOD = "method" in inspect.signature(stats.anderson).parameters


def _as_returns(returns: Any) -> np.ndarray:
    try:
        raw = np.asarray(returns)
    except (TypeError, ValueError) as exc:
        raise ValueError("returns must be a 1D array of finite real numbers") from exc
    if raw.dtype.kind == "b":
        raise ValueError("returns must be real numbers, not booleans")
    if raw.dtype.kind == "c":
        raise ValueError("returns must be real numbers, not complex")
    if raw.dtype.kind not in "iuf":
        raise ValueError("returns must be a 1D array of finite real numbers")
    if raw.ndim != 1:
        raise ValueError(f"returns must be one-dimensional, got shape {raw.shape}")
    # A float64 copy: the caller's array or Series is never modified.
    x = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(x)):
        raise ValueError("returns must be finite (no nan or inf)")
    n = x.size
    if n < MIN_OBSERVATIONS:
        raise ValueError(f"at least {MIN_OBSERVATIONS} returns are required, got {n}")
    # Scale invariance: dividing by max|r| keeps r^2 and r^4 within [0, 1],
    # avoids overflow/underflow and makes the spread check below safe.
    scale = float(np.max(np.abs(x)))
    if scale == 0 or _is_constant(x / scale):
        raise ValueError("returns are constant up to rounding (zero sample "
                         "variance); the normality and dependence tests are undefined")
    return x / scale


def _is_constant(y: np.ndarray) -> bool:
    """True if ptp(y) <= _DEGENERATE_ULPS * eps * max|y| (y must be finite)."""
    top = float(np.max(np.abs(y)))
    return top == 0 or float(np.ptp(y)) <= _DEGENERATE_ULPS * np.finfo(np.float64).eps * top


def _squares_constant(eps2: np.ndarray) -> bool:
    """True if eps^2 = (x - mean x)^2 of the scaled series is constant up to rounding.

    The relative test ``_is_constant(eps2)`` misses alternating m + c, m - c
    with |m| >> c: computing eps = x - mean(x) is ill-conditioned there. The
    rounding error of mean(x) (pairwise summation) and of the subtraction is
    an *absolute* error of a few ulps of max|x|, while |eps| ~ c is small, so
    the relative spread of eps^2 is about 4*delta/c and grows without bound as
    |m|/c grows (100 ulps at m/c = 100). The rounding of |eps| itself is
    absolute, hence |eps| is also compared with an absolute tolerance
    ``_DEGENERATE_ULPS * eps * max|x|``; here max|x| = 1 after scaling (see
    ``_as_returns``) and |eps| = sqrt(eps^2) adds only relative rounding.
    """
    if _is_constant(eps2):
        return True
    abs_eps = np.sqrt(eps2)
    return float(np.ptp(abs_eps)) <= _DEGENERATE_ULPS * np.finfo(np.float64).eps


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer (not bool), got {value!r}")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _check_alpha(alpha: Any) -> float:
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real):
        raise ValueError("alpha must be a real number strictly between 0 and 1")
    alpha = float(alpha)
    if not (math.isfinite(alpha) and 0 < alpha < 1):
        raise ValueError("alpha must be a real number strictly between 0 and 1")
    return alpha


def _finite(name: str, value: Any) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} is not finite; the data exceed finite precision")
    return value


def _result(test: str, statistic: float | None, pvalue: float | None,
            df: int | None, null: str, alpha: float, reference: str,
            **extra: Any) -> dict[str, Any]:
    return {"test": test, "statistic": statistic, "pvalue": pvalue, "df": df,
            "null_hypothesis": null,
            "reject": None if pvalue is None else bool(pvalue < alpha),
            "reference": reference, **extra}


def _anderson_darling_pvalue(a_star: float) -> tuple[float, str | None]:
    """D'Agostino & Stephens (1986, Table 4.9) p-value, case 3 (mean, var fitted).

    For A* >= 10 (outside the tabulated range) returns the upper bound 3.7e-24
    with a note, as nortest::ad.test does.
    """
    if a_star >= _AD_TABLE_MAX:
        return _AD_PVALUE_BOUND, ("A* >= 10 is outside the tabulated range of the "
                                  "D'Agostino & Stephens formula; the true p-value "
                                  "is <= 3.7e-24 and that bound is reported")
    if a_star >= 0.6:
        p = math.exp(1.2937 - 5.709 * a_star + 0.0186 * a_star ** 2)
    elif a_star >= 0.34:
        p = math.exp(0.9177 - 4.279 * a_star - 1.38 * a_star ** 2)
    elif a_star >= 0.2:
        p = 1 - math.exp(-8.318 + 42.796 * a_star - 59.938 * a_star ** 2)
    else:
        p = 1 - math.exp(-13.436 + 101.14 * a_star - 223.73 * a_star ** 2)
    return min(1.0, max(0.0, p)), None


def _anderson_darling(x: np.ndarray, alpha: float) -> dict[str, Any]:
    if _ANDERSON_ACCEPTS_METHOD:
        # Only the statistic is used; method= merely avoids SciPy's FutureWarning.
        a2 = stats.anderson(x, dist="norm", method="interpolate").statistic
    else:  # pragma: no cover - older SciPy
        a2 = stats.anderson(x, dist="norm").statistic
    a2 = _finite("Anderson-Darling statistic", a2)
    n = x.size
    a_star = a2 * (1 + 0.75 / n + 2.25 / n ** 2)
    pvalue, note = _anderson_darling_pvalue(a_star)
    extra: dict[str, Any] = {
        "modified_statistic": a_star,
        "pvalue_method": "D'Agostino & Stephens (1986) Table 4.9 closed form, "
                         "case 3 (mean and variance estimated), "
                         "A* = A^2*(1 + 0.75/n + 2.25/n^2), clipped to [0, 1]",
    }
    if note is not None:
        extra["pvalue_bound"] = "upper"
        extra["note"] = note
    return _result("anderson_darling", a2, pvalue, None,
                   "the returns are an i.i.d. sample from a normal law with "
                   "unknown mean and variance", alpha, _REF_AD, **extra)


def _autocorrelations(y: np.ndarray, max_lag: int) -> np.ndarray:
    d = y - y.mean()
    denom = float(np.dot(d, d))
    return np.array([np.dot(d[k:], d[:-k]) / denom for k in range(1, max_lag + 1)])


def _ljung_box(y: np.ndarray, lags: Sequence[int], alpha: float, test: str,
               null: str, reference: str, undefined_note: str | None) -> list[dict[str, Any]]:
    n = y.size
    if undefined_note is not None:
        return [_result(test, None, None, h, null, alpha, reference, lag=h,
                        note=undefined_note) for h in lags]
    rho = _autocorrelations(y, max(lags))
    weights = rho ** 2 / (n - np.arange(1, rho.size + 1))
    out = []
    for h in lags:
        q = _finite(f"{test} statistic", n * (n + 2) * weights[:h].sum())
        out.append(_result(test, q, float(stats.chi2.sf(q, h)), h, null, alpha,
                           reference, lag=h))
    return out


def _arch_lm(eps2: np.ndarray, q: int, alpha: float) -> dict[str, Any]:
    null = (f"no ARCH effects: the coefficients of eps^2_(t-1..t-{q}) in the "
            "auxiliary regression of eps^2_t are all zero")
    n = eps2.size
    y = eps2[q:]
    note = ("squared demeaned returns are constant (up to rounding) over the "
            "regression sample; R^2 and the ARCH-LM statistic are undefined and "
            "excluded from the multiple-testing count")
    if _squares_constant(y):
        return _result("arch_lm", None, None, q, null, alpha, _REF_ARCH, lags=q,
                       note=note)
    design = np.column_stack([np.ones(n - q)] + [eps2[q - j:n - j] for j in range(1, q + 1)])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    centred = y - y.mean()
    r2 = 1.0 - float(np.dot(resid, resid)) / float(np.dot(centred, centred))
    if not math.isfinite(r2):
        return _result("arch_lm", None, None, q, null, alpha, _REF_ARCH, lags=q,
                       note="the auxiliary R^2 is not finite; ARCH-LM is undefined "
                            "and excluded from the multiple-testing count")
    r2 = min(1.0, max(0.0, r2))
    lm = (n - q) * r2
    return _result("arch_lm", lm, float(stats.chi2.sf(lm, q)), q, null, alpha,
                   _REF_ARCH, lags=q, r_squared=r2, n_regression=n - q)


def _moments(x: np.ndarray, alpha: float) -> dict[str, dict[str, Any]]:
    n = x.size
    g1 = _finite("skewness", stats.skew(x, bias=True))
    g2 = _finite("excess kurtosis", stats.kurtosis(x, fisher=True, bias=True))
    se1 = math.sqrt(6 * (n - 2) / ((n + 1) * (n + 3)))
    se2 = math.sqrt(24 * n * (n - 2) * (n - 3) / ((n + 1) ** 2 * (n + 3) * (n + 5)))
    e2 = -6 / (n + 1)
    z1 = g1 / se1
    z2 = (g2 - e2) / se2
    return {
        "skewness": _result(
            "skewness_z", g1, float(2 * stats.norm.sf(abs(z1))), None,
            "population skewness is zero (as under normality)", alpha, _REF_MOM,
            estimator="g1 = m3/m2^1.5 (bias=True)", se=se1,
            se_asymptotic=math.sqrt(6 / n), expected_under_null=0.0, z=z1,
            pvalue_method="two-sided normal approximation of z = g1/SE"),
        "excess_kurtosis": _result(
            "excess_kurtosis_z", g2, float(2 * stats.norm.sf(abs(z2))), None,
            "population excess kurtosis is zero (as under normality)", alpha,
            _REF_MOM, estimator="g2 = m4/m2^2 - 3 (bias=True)", se=se2,
            se_asymptotic=math.sqrt(24 / n), expected_under_null=e2, z=z2,
            pvalue_method="two-sided normal approximation of z = (g2 + 6/(n+1))/SE"),
    }


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm (1979) step-down adjusted p-values, returned in the input order.

    With sorted p_(1) <= ... <= p_(m), the adjusted values are
    p~_(i) = max_{j<=i} min(1, (m - j + 1) * p_(j)). Rejecting every hypothesis
    with p~ < alpha controls the family-wise error rate at alpha under arbitrary
    dependence. Inputs must be finite reals in [0, 1] (bool rejected); an empty
    list raises ValueError. Reference: Holm (1979), Scandinavian Journal of
    Statistics 6(2):65-70, doi:10.2307/4615733. Validated with NumPy 2.5.3.
    """
    values = list(pvalues)
    if not values:
        raise ValueError("holm_adjust requires at least one p-value")
    clean: list[float] = []
    for p in values:
        if isinstance(p, (bool, np.bool_)) or not isinstance(p, Real):
            raise ValueError(f"p-values must be real numbers, got {p!r}")
        p = float(p)
        if not (math.isfinite(p) and 0 <= p <= 1):
            raise ValueError(f"p-values must be finite and in [0, 1], got {p!r}")
        clean.append(p)
    m = len(clean)
    order = sorted(range(m), key=lambda i: clean[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * clean[index]))
        adjusted[index] = running
    return adjusted


def gbm_diagnostics(returns: Any, *, lags: Iterable[int] = (5, 10, 20),
                    arch_lags: int = 5, alpha: float = 0.05,
                    holm: bool = False) -> dict[str, Any]:
    """Test whether daily log returns are consistent with i.i.d. normal GBM.

    ``returns`` is a 1D array or ``pd.Series`` of daily log returns (real,
    finite, n >= 8, not constant; bool and complex rejected; not modified).
    The result is JSON-compatible (``json.dumps(..., allow_nan=False)``).
    Every test entry has ``test``, ``statistic``, ``pvalue``, ``df`` (None when
    not chi-square), ``null_hypothesis``, ``reject`` (pvalue < alpha, or None
    when undefined) and ``reference``. Tests (validated with SciPy 1.18.1):

    * Jarque-Bera (1980/1987): JB = n/6*(g1^2 + g2^2/4) ~ chi2(2) under H0 of
      normality; ``scipy.stats.jarque_bera``. Asymptotic chi-square(2);
      conservative in small n (under H0 it rejects less often than alpha:
      Monte Carlo size checks gave 0.031-0.035 at alpha = 0.05, n = 30).
    * Anderson-Darling (1952) with mean and variance estimated (Stephens 1974):
      A^2 from ``scipy.stats.anderson`` (z = (x - mean)/s, ddof=1),
      A* = A^2*(1 + 0.75/n + 2.25/n^2), p-value from the closed form of
      D'Agostino & Stephens (1986, Table 4.9), clipped to [0, 1]. For
      A* >= 10 (outside the tabulated range) ``pvalue`` is the upper bound
      3.7e-24 (nortest::ad.test convention) with ``pvalue_bound = "upper"``
      and a ``note``: the true p-value is <= 3.7e-24. For A* < 10 there is no
      ``pvalue_bound`` field.
    * Ljung-Box (1978) on r for each h in ``lags``:
      rho_k = sum (x_t - xbar)(x_{t-k} - xbar) / sum (x_t - xbar)^2,
      Q = n(n+2) sum_{k=1..h} rho_k^2/(n-k) ~ chi2(h); H0: rho_1..rho_h = 0.
    * McLeod-Li (1983): the same Q on squared residuals eps^2 with
      eps = r - mean(r) (constant-mean model; the same eps^2 as ARCH-LM),
      df = h; H0: no autocorrelation of squared returns (no volatility
      clustering). Memory O(n + h): autocorrelations are dot products of
      views, O(n*h) time, no lag matrix.
    * ARCH-LM (Engle 1982): eps = r - mean(r); OLS of eps^2_t on
      [1, eps^2_{t-1}, ..., eps^2_{t-q}] for t = q+1..n (``numpy.linalg.lstsq``),
      LM = (n - q)*R^2 ~ chi2(q) with q = ``arch_lags``; H0: no ARCH effects.
      The estimated working memory 2*8*(n - q)*(q + 1) bytes (design matrix
      and the least-squares copy) must not exceed ``MAX_WORKING_BYTES``
      (256 MiB, shared with ``simulation.base``); otherwise ValueError.
    * Skewness g1 = m3/m2^1.5 and excess kurtosis g2 = m4/m2^2 - 3 (bias=True,
      as in JB) with exact SE under normality (Joanes & Gill 1998):
      Var g1 = 6(n-2)/((n+1)(n+3)), Var g2 = 24n(n-2)(n-3)/((n+1)^2(n+3)(n+5)),
      E g2 = -6/(n+1); also ``se_asymptotic`` sqrt(6/n), sqrt(24/n) and the
      two-sided normal p-value of z = g1/SE, z = (g2 - E g2)/SE.

    ``lags`` is any non-string iterable of integers, including a 1D integer
    ndarray (bool and float entries rejected).

    Degenerate cases raise ValueError: constant returns, n < 8, a lag that is
    <= 0, >= n, duplicated, non-integer or bool, empty ``lags``, ``arch_lags``
    with n - q <= q + 1 or above the memory budget, or alpha outside (0, 1).
    "Constant" means a spread ptp <= 64 ulps of max|y| after scaling (rounding
    noise only). eps^2 (overall, or over the ARCH regression sample) is also
    treated as constant when ptp(|eps|) <= 64 ulps of max|r| (absolute
    tolerance: centring is ill-conditioned when |mean| >> |eps|). If eps^2 is
    constant while r is not, e.g. alternating m + c, m - c (any m/c), the
    Ljung-Box on eps^2 (or ARCH-LM) is undefined: statistic, pvalue and reject
    are None with a ``note``, and it is excluded from ``m`` and from Holm. A
    non-finite auxiliary R^2 is handled the same way.

    ``multiple_testing`` warns that the m p-values are uncorrected; with
    ``holm=True`` it adds Holm (1979) adjusted p-values and rejections.
    These are diagnostics of model error (adequacy of the i.i.d. normal GBM
    law), not Monte Carlo error nor calibration uncertainty of mu and sigma.
    """
    alpha = _check_alpha(alpha)
    if not isinstance(holm, (bool, np.bool_)):
        raise ValueError("holm must be a bool")
    x = _as_returns(returns)
    n = x.size
    lags_error = "lags must be a non-empty iterable of positive integers"
    if isinstance(lags, (str, bytes)):
        raise ValueError(lags_error)
    if isinstance(lags, np.ndarray):
        if lags.ndim != 1:
            raise ValueError(f"{lags_error}; got an array of shape {lags.shape}")
        items = lags.tolist()  # NumPy scalars -> int, float or bool
    else:
        try:
            items = list(lags)
        except TypeError as exc:
            raise ValueError(lags_error) from exc
    lag_list = [_positive_int("lag", h) for h in items]
    if not lag_list:
        raise ValueError(lags_error)
    if len(set(lag_list)) != len(lag_list):
        raise ValueError(f"lags must not contain duplicates, got {lag_list}")
    if max(lag_list) >= n:
        raise ValueError(f"every lag must be smaller than n = {n}, got {lag_list}")
    q = _positive_int("arch_lags", arch_lags)
    if n - q <= q + 1:
        raise ValueError(f"arch_lags = {q} needs n - q > q + 1 regression "
                         f"observations; n = {n}")
    arch_bytes = 2 * 8 * (n - q) * (q + 1)
    if arch_bytes > MAX_WORKING_BYTES:
        raise ValueError(f"arch_lags = {q} with n = {n} needs about {arch_bytes} "
                         f"bytes for the ARCH-LM regression (memory limit "
                         f"MAX_WORKING_BYTES = {MAX_WORKING_BYTES}); use fewer lags")
    # x is already divided by max|r| (see _as_returns).

    # SciPy's moment helpers divide max|x - mean| by |mean| only to decide
    # whether to warn about cancellation; with a subnormal mean (e.g. +-1 plus
    # tiny values after scaling) that ratio overflows to inf, which means "no
    # precision loss". Silencing the overflow flag there does not change any
    # returned value; nothing else in these calls can overflow since |x| <= 1.
    with np.errstate(over="ignore"):
        jb = stats.jarque_bera(x)
        moments = _moments(x, alpha)
    jb_result = _result("jarque_bera", _finite("Jarque-Bera statistic", jb.statistic),
                        float(jb.pvalue), 2,
                        "the returns are normal (skewness 0 and excess kurtosis 0)",
                        alpha, _REF_JB,
                        pvalue_method="asymptotic chi-square(2)")

    lb_r = _ljung_box(x, lag_list, alpha, "ljung_box_returns",
                      "no autocorrelation of returns up to the lag", _REF_LB, None)
    eps = x - x.mean()
    eps2 = eps * eps
    sq_note = None
    if _squares_constant(eps2):
        sq_note = ("squared demeaned returns are constant up to rounding (e.g. "
                   "alternating +-c); the Ljung-Box statistic on eps^2 is "
                   "undefined and excluded from the multiple-testing count")
    lb_r2 = _ljung_box(eps2, lag_list, alpha, "ljung_box_squared",
                       "no autocorrelation of squared returns up to the lag "
                       "(no volatility clustering)", _REF_ML, sq_note)
    arch = _arch_lm(eps2, q, alpha)

    flat: list[tuple[str, dict[str, Any]]] = [
        ("jarque_bera", jb_result),
        ("anderson_darling", _anderson_darling(x, alpha)),
        *((f"ljung_box_returns_lag{row['lag']}", row) for row in lb_r),
        *((f"ljung_box_squared_lag{row['lag']}", row) for row in lb_r2),
        ("arch_lm", arch),
        ("skewness_z", moments["skewness"]),
        ("excess_kurtosis_z", moments["excess_kurtosis"]),
    ]
    defined = [(name, row["pvalue"]) for name, row in flat if row["pvalue"] is not None]
    m = len(defined)
    multiple: dict[str, Any] = {
        "corrected": False,
        "warning": (f"{m} p-values are reported without multiple-testing "
                    "correction; even if the null holds for every test, the "
                    "probability of at least one false positive can exceed alpha "
                    f"= {alpha}."),
        "m": m,
    }
    if holm:
        adjusted = holm_adjust([p for _, p in defined])
        multiple["holm"] = {name: p for (name, _), p in zip(defined, adjusted)}
        multiple["holm_reject"] = {name: bool(p < alpha)
                                   for (name, _), p in zip(defined, adjusted)}
        multiple["holm_reference"] = _REF_HOLM

    return {
        "method": "gbm_iid_normal_log_return_diagnostics",
        "n": int(n),
        "alpha": alpha,
        "units": "daily log return",
        "assumptions": [
            "Under constant-parameter GBM, daily log returns are i.i.d. normal; these tests assess that law (model error).",
            "They do not measure Monte Carlo error or calibration uncertainty of mu and sigma.",
            "Chi-square and normal p-values are asymptotic; Anderson-Darling uses the D'Agostino & Stephens (1986) closed-form approximation.",
            "Ljung-Box on squares and ARCH-LM both use eps^2 = (r - mean r)^2.",
            "Ljung-Box on eps^2 and ARCH-LM use df = h and df = q (no fitted ARMA parameters are subtracted).",
            "Statistics are invariant to rescaling; data are divided by max|r| internally.",
            "Non-rejection does not prove GBM adequacy; p-values are uncorrected unless Holm is requested.",
        ],
        "configuration": {"lags": lag_list, "arch_lags": q, "holm": bool(holm)},
        "normality": {"jarque_bera": jb_result, "anderson_darling": flat[1][1]},
        "autocorrelation": {"ljung_box_returns": lb_r, "ljung_box_squared": lb_r2},
        "heteroskedasticity": {"arch_lm": arch},
        "moments": moments,
        "tests": [{"name": name, "pvalue": row["pvalue"]} for name, row in flat],
        "multiple_testing": multiple,
    }
