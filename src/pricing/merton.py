"""European options under the Merton (1976) jump-diffusion: Poisson series of BSM prices.

Model under the pricing measure Q (constant parameters, continuous dividend
yield ``q``)::

    dS/S_- = (r - q - lambda*k) dt + sigma dW^Q + (J - 1) dN,
    ln J ~ N(m_J, delta^2),  N ~ Poisson(lambda),  k = E[J - 1] = exp(m_J + delta^2/2) - 1

Conditional on ``N_T = n`` the log-price is normal, which gives the series::

    V = sum_n w_n * BSM(S, K, T, r_n, q, sigma_n, kind)
    w_n      = exp(-lambda' T) (lambda' T)^n / n!,   lambda' = lambda (1 + k)
    sigma_n^2 = sigma^2 + n delta^2 / T
    r_n      = r - lambda k + n ln(1 + k) / T,       ln(1 + k) = m_J + delta^2/2

Evaluation. The terms are not computed as ``w_n * bs_price(r_n, ...)``: when
``|lambda k T|`` is large, ``w_n`` underflows exactly where ``BSM(r_n)`` is
huge (or overflows), which made the put silently wrong. Since
``w_n e^{-r_n T} = e^{-rT} p_n`` with ``p_n = Pois(n; lambda T)`` and
``w_n = p'_n = Pois(n; lambda' T)``, each term is the BSM formula written with
both Poisson weights and no ``e^{-r_n T}`` factor::

    call_n = S e^{-qT} p'_n N(d1_n) - K e^{-rT} p_n N(d2_n)
    put_n  = K e^{-rT} p_n N(-d2_n) - S e^{-qT} p'_n N(-d1_n)
    d1_n = [ln(S/K) + (r - q) T - lambda k T + n ln(1+k)] / v_n + v_n / 2
    d2_n = d1_n - v_n,     v_n = sqrt(sigma^2 T + n delta^2)

``v_n = 0`` uses the discounted payoff on the deterministic forward (as
``bs_price`` does). ``ln p_n`` and ``ln p'_n`` are computed with Loader's
saddle-point form (``stirlerr`` and ``bd0``; Loader, C. "Fast and accurate
computation of binomial probabilities", 2000), whose error in log does not
grow with the mean (``stirlerr`` adds an absolute ~1e-16 for ``n > 15`` and
up to ~7e-15 for ``n <= 15``), even when ``lambda' T ~ 1e6`` (the naive
``-m + n ln m - ln n!`` loses ``~eps*m``); the drift uses ``lambda k T`` directly, so an underflowing
``lambda' T`` does not drop the compensation ``-lambda k``. Algebraically ``call_n`` lies in
``[0, p'_n S e^{-qT}]`` and ``put_n`` in ``[0, p_n K e^{-rT}]``; each computed
term is clipped to its interval (rounding only). The put is NOT obtained by
parity from the call: that would bound its truncation error by
``tol * S e^{-qT}`` instead of ``tol * K e^{-rT}``.

Measure (read before use). Merton's hypothesis is used: jump risk is
diversifiable (zero beta) and therefore NOT priced, so ``lambda``, ``m_J`` and
``delta`` are the same under P and Q and only the diffusion drift is changed
to ``r - q - lambda*k``. The market with jumps is incomplete: the result is
not a replication price but the expectation under this particular Q. It
equals the Monte Carlo price obtained by simulating the jump-diffusion with
PRICE drift ``mu = r - q`` (keeping ``lambda, m_J, delta``) and discounting at
``r``. Pricing with the historical drift ``mu`` is forbidden (plan §2.1).
``sigma`` is the DIFFUSIVE volatility only, not the total volatility: jumps
add ``lambda (m_J^2 + delta^2)`` per year to the log-return variance, so a
GBM (total) volatility used as ``sigma`` double-counts the jump variance.
Label the origin of every input with :func:`merton_pricing_metadata`:
``sigma_source`` for ``sigma`` and ``jump_params_source``
(``"user_supplied_Q"`` or ``"historical_P_proxy"``, e.g. a
``calibration.jumps`` fit) for ``lambda, m_J, delta``.

Units: ``S``, ``K`` and prices in the asset's currency; ``T`` in years;
``r``, ``q`` and ``lambda`` in year^-1; ``sigma`` in year^-1/2; ``m_J`` and
``delta`` in log-price units per jump.

Truncation and bounds. Terms are summed for ``n`` in the union of the ranges
leaving Poisson mass below ``tol/2`` on each side for ``Pois(lambda' T)`` and
for ``Pois(lambda T)``. Because of the term intervals above, the truncation
error is at most ``tol * S e^{-qT}`` (call) or ``tol * K e^{-rT}`` (put),
plus floating-point rounding of order ``1e-15 (S e^{-qT} + K e^{-rT})``. The
sum is then checked against the no-arbitrage bounds
``max(S e^{-qT} - K e^{-rT}, 0) <= C <= S e^{-qT}`` and
``max(K e^{-rT} - S e^{-qT}, 0) <= P <= K e^{-rT}``: an excursion larger than
``tol + 1e-12`` times ``S e^{-qT} + K e^{-rT}`` raises ``ValueError`` (the
result could not be guaranteed); smaller excursions are rounding and are
clipped onto the bounds, so the returned price satisfies them exactly.

Sources: Merton, R. C. "Option pricing when underlying stock returns are
discontinuous". *Journal of Financial Economics* 3:125–144, 1976; Hull, J.
*Options, Futures, and Other Derivatives* (chapter on jump-diffusion models).
The formula was derived here and verified numerically (limits and parity in
the tests); equation and page numbers were not checked in the originals.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from scipy.special import gammaln, ndtr
from scipy.stats import poisson

from pricing.black_scholes import (
    FloatArray,
    OptionKind,
    SigmaSource,
    _kind,
    _real,
    _strike,
    bs_price,
    pricing_metadata,
)

MAX_SERIES_TERMS = 200_000
#: Elements per (terms x strikes) block evaluated at once.
_BLOCK_ELEMENTS = 1 << 18

JumpParamsSource = Literal["user_supplied_Q", "historical_P_proxy"]
_JUMP_PARAMS_SOURCES = ("user_supplied_Q", "historical_P_proxy")


_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _stirlerr(n: FloatArray) -> FloatArray:
    """``ln(n!) - [(n + 1/2) ln n - n + ln(2 pi)/2]`` for ``n >= 1``."""
    out = np.empty_like(n)
    small = n <= 15.0
    ns = n[small]
    out[small] = gammaln(ns + 1.0) - (ns + 0.5) * np.log(ns) + ns - _HALF_LOG_2PI
    nl = n[~small]
    inv2 = 1.0 / (nl * nl)
    # Asymptotic series truncated after the n^-9 term; the first omitted
    # term is 691/(360360 n^11): ~1.1e-16 at n = 16, < 1e-17 for n >= 20.
    # For n <= 15 the difference of O(10)-sized terms above is not O(eps):
    # its absolute error, measured against 50-digit Decimal arithmetic, is
    # up to ~7.4e-15 (n = 14).
    out[~small] = (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 * (
        1.0 / 1260.0 - inv2 * (1.0 / 1680.0 - inv2 / 1188.0)))) / nl
    return out


def _bd0(x: FloatArray, m: float) -> FloatArray:
    """Deviance term ``x ln(x/m) + m - x`` without cancellation (Loader 2000)."""
    d = x - m
    total = x + m
    small = np.abs(d) < 0.1 * total
    with np.errstate(divide="ignore", invalid="ignore"):
        direct = x * np.log(x / m) + m - x
    v = np.where(small, d / np.where(total > 0.0, total, 1.0), 0.0)
    series = d * v
    ej = 2.0 * x * v
    v2 = v * v
    for j in range(1, 16):     # |v| < 0.1: terms shrink by >= 100 per step
        ej = ej * v2
        series = series + ej / (2 * j + 1)
    return np.where(small, series, direct)


def _log_poisson_pmf(n: FloatArray, mean: float) -> FloatArray:
    """``ln Pois(n; mean)`` for integer-valued ``n >= 0`` (see ``_stirlerr`` for its error).

    The naive ``-mean + n ln(mean) - ln n!`` loses ``~eps*mean`` to
    cancellation (1e-11 relative at mean ~ 1e5); this uses the saddle-point
    form of Loader (2000), ``-stirlerr(n) - bd0(n, mean) - ln(2 pi n)/2``.
    ``mean == 0`` gives ``0`` at ``n = 0`` and ``-inf`` elsewhere.
    """
    out = np.empty_like(n)
    zero = n == 0.0
    out[zero] = -mean
    pos = n[~zero]
    if pos.size:
        if mean == 0.0:
            out[~zero] = -np.inf
        else:
            out[~zero] = -_stirlerr(pos) - _bd0(pos, mean) - _HALF_LOG_2PI - 0.5 * np.log(pos)
    return out


def _mean_range(mean: float, tol: float) -> tuple[int, int]:
    """``[lo, hi]`` with ``P(N < lo) < tol/2`` and ``P(N > hi) < tol/2``, N ~ Pois(mean)."""
    if mean == 0.0:
        return 0, 0
    half = 0.5 * tol
    lo_q = float(poisson.ppf(half, mean))
    hi_q = float(poisson.isf(half, mean))
    if not (math.isfinite(lo_q) and math.isfinite(hi_q)):
        # SciPy returns nan for very large means (~1e10..1e12, depending on
        # the quantile). At the default tol = 1e-14 the series would exceed
        # MAX_SERIES_TERMS long before (width ~ 2*7.8*sqrt(mean) ~ 1.5e6
        # terms at mean = 1e10), so this is reported as the same limit.
        raise ValueError(
            f"Poisson quantiles of mean {mean:.6g} are not computable "
            f"(lambda*T or lambda*(1 + k)*T too large); the Merton series "
            f"cannot be truncated within MAX_SERIES_TERMS = {MAX_SERIES_TERMS}")
    lo = max(int(lo_q), 0)
    while lo > 0 and poisson.cdf(lo - 1, mean) >= half:
        lo -= 1
    hi = int(hi_q)
    while poisson.sf(hi, mean) >= half:
        hi += 1
    return lo, hi


def _series_ranges(lam_prime_t: float, lam_t: float, tol: float) -> list[tuple[int, int]]:
    """Union (merged when they touch) of the two Poisson ranges of :func:`_mean_range`."""
    a, b = sorted((_mean_range(lam_prime_t, tol), _mean_range(lam_t, tol)))
    if b[0] <= a[1] + 1:
        return [(a[0], max(a[1], b[1]))]
    return [a, b]


def merton_price(S: float, K: Any, T: float, r: float, q: float, sigma: float,
                 jump_intensity: float, jump_mean: float, jump_std: float,
                 kind: OptionKind, *, tol: float = 1e-14) -> float | FloatArray:
    """Merton (1976) European call/put price (see the module docstring).

    Parameters
    ----------
    S : spot (> 0). K : strike (> 0); a scalar returns ``float``, an array
        (``ndim >= 1``) returns an ndarray of the same shape.
    T : years (>= 0). r, q : continuous rates, year^-1 (may be negative).
    sigma : DIFFUSIVE volatility, year^-1/2 (>= 0); not the total volatility.
    jump_intensity : lambda, jumps per year (>= 0).
    jump_mean, jump_std : mean (real) and std (>= 0) of the log jump size.
    kind : ``"call"`` or ``"put"``.
    tol : Poisson mass neglected (0 < tol < 1); the truncation error is at
        most ``tol*S*e^{-qT}`` (call) or ``tol*K*e^{-rT}`` (put).

    Special cases: ``T == 0`` returns the payoff; ``lambda == 0`` returns
    ``bs_price`` exactly; zero total variance ``v_n = 0`` uses the
    discounted payoff on the deterministic forward; ``delta == 0`` gives
    deterministic jump sizes. The result always satisfies the no-arbitrage
    bounds of the module docstring. Invalid inputs, more than
    ``MAX_SERIES_TERMS`` terms, non-finite intermediate values, or a sum
    outside the bounds by more than truncation plus rounding raise
    ``ValueError``; ``nan``/``inf`` are never returned.
    """
    s = _real("S", S, positive=True)
    k_arr, scalar = _strike(K)
    t = _real("T", T, nonnegative=True)
    rr = _real("r", r)
    qq = _real("q", q)
    sig = _real("sigma", sigma, nonnegative=True)
    lam = _real("jump_intensity", jump_intensity, nonnegative=True)
    m_j = _real("jump_mean", jump_mean)
    delta = _real("jump_std", jump_std, nonnegative=True)
    kd = _kind(kind)
    eps = _real("tol", tol, positive=True)
    if not eps < 1.0:
        raise ValueError("tol must satisfy 0 < tol < 1")
    k_scalar_or_array: Any = float(k_arr) if scalar else k_arr

    lam_t = lam * t
    if t == 0.0 or lam_t == 0.0:
        # No jump can occur (or no time for one): plain BSM / payoff.
        return bs_price(s, k_scalar_or_array, t, rr, qq, sig, kd)

    log1pk = m_j + 0.5 * delta * delta              # ln(1 + k), exact
    if log1pk > 700.0:
        raise ValueError("jump_mean + jump_std^2/2 is too large: 1 + k overflows")
    k = math.expm1(log1pk)
    lam_prime_t = lam_t * math.exp(log1pk)          # may underflow to 0: handled
    comp_t = lam_t * k                              # lambda k T
    if not (math.isfinite(lam_t) and math.isfinite(lam_prime_t)
            and math.isfinite(comp_t)):
        raise ValueError("lambda*T*(1 + k) is not finite")
    ranges = _series_ranges(lam_prime_t, lam_t, eps)
    n_terms = sum(hi - lo + 1 for lo, hi in ranges)
    if n_terms > MAX_SERIES_TERMS:
        raise ValueError(
            f"Merton series needs {n_terms} terms (lambda*T too large); "
            f"limit is MAX_SERIES_TERMS = {MAX_SERIES_TERMS}")

    with np.errstate(over="ignore", under="ignore"):
        disc_s = s * math.exp(-qq * t) if -qq * t < 709.0 else math.inf
        disc_k = (k_arr * np.exp(-rr * t)).reshape(-1)
    if not (math.isfinite(disc_s) and np.all(np.isfinite(disc_k))):
        raise ValueError("S*exp(-q*T) or K*exp(-r*T) is not finite for these inputs")
    log_fk0 = (math.log(s) + (rr - qq) * t - comp_t) - np.log(k_arr.reshape(-1))
    if not np.all(np.isfinite(log_fk0)):
        raise ValueError("log forward is not finite for these inputs")
    var_diff = (sig * math.sqrt(t)) ** 2
    delta2 = delta * delta
    is_call = kd == "call"

    n_k = disc_k.size
    total = np.zeros(n_k, dtype=np.float64)
    block = max(1, _BLOCK_ELEMENTS // n_k)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        for lo, hi in ranges:
            for start in range(lo, hi + 1, block):
                n = np.arange(start, min(start + block, hi + 1), dtype=np.float64)
                p = np.exp(_log_poisson_pmf(n, lam_t))[:, None]
                p_prime = np.exp(_log_poisson_pmf(n, lam_prime_t))[:, None]
                v = np.sqrt(var_diff + n * delta2)[:, None]
                log_fk = log_fk0[None, :] + (n * log1pk)[:, None]
                a = disc_s * p_prime                # (B, 1): S e^{-qT} p'_n
                b = disc_k[None, :] * p             # (B, m): K e^{-rT} p_n
                safe_v = np.where(v > 0.0, v, 1.0)
                d1 = log_fk / safe_v + 0.5 * safe_v
                d2 = d1 - safe_v
                if is_call:
                    term = np.where(v > 0.0, a * ndtr(d1) - b * ndtr(d2),
                                    np.where(log_fk > 0.0, a - b, 0.0))
                    term = np.clip(term, 0.0, a)
                else:
                    term = np.where(v > 0.0, b * ndtr(-d2) - a * ndtr(-d1),
                                    np.where(log_fk < 0.0, b - a, 0.0))
                    term = np.clip(term, 0.0, b)
                total += term.sum(axis=0)
    if not np.all(np.isfinite(total)):
        raise ValueError("Merton price is not finite for these inputs")

    # No-arbitrage bounds; violations beyond truncation + rounding are errors.
    if is_call:
        lower, upper = np.maximum(disc_s - disc_k, 0.0), np.full(n_k, disc_s)
    else:
        lower, upper = np.maximum(disc_k - disc_s, 0.0), disc_k
    slack = (eps + 1e-12) * (disc_s + disc_k)
    if np.any(total < lower - slack) or np.any(total > upper + slack):
        raise ValueError(
            "Merton series violates the no-arbitrage bounds beyond truncation and "
            "rounding; the price cannot be guaranteed for these inputs")
    out = np.minimum(np.maximum(total, lower), upper) + 0.0
    if scalar:
        return float(out[0])
    return out.reshape(k_arr.shape)


def merton_pricing_metadata(r: float, q: float, sigma: float,
                            sigma_source: SigmaSource, jump_intensity: float,
                            jump_mean: float, jump_std: float, *,
                            jump_params_source: JumpParamsSource = "historical_P_proxy",
                            ) -> dict[str, Any]:
    """:func:`pricing_metadata` extended for :func:`merton_price`.

    Records ``model = "merton_jump_diffusion"``, ``measure = "risk_neutral"``,
    the jump parameters and ``jump_risk = "unpriced"`` (Merton's hypothesis:
    jump parameters identical under P and Q; incomplete market, not a
    replication price). Also records:

    * ``sigma_role = "diffusive"``: ``sigma`` is the diffusion volatility
      only, not the total volatility (a GBM volatility double-counts jumps);
      ``sigma_source`` still says where it came from.
    * ``jump_params_source``: ``"user_supplied_Q"`` (jump parameters given
      under the pricing measure) or ``"historical_P_proxy"`` (estimated under
      P, e.g. by ``calibration.jumps``, and used as a proxy). The default is
      ``"historical_P_proxy"``, the conservative label (it never claims Q
      parameters); pass ``"user_supplied_Q"`` explicitly otherwise. Existing
      calls without the argument keep working.
    """
    if (not isinstance(jump_params_source, str)
            or jump_params_source not in _JUMP_PARAMS_SOURCES):
        raise ValueError(
            "jump_params_source must be 'user_supplied_Q' or 'historical_P_proxy'")
    meta = pricing_metadata(r, q, sigma, sigma_source)
    meta.update({
        "model": "merton_jump_diffusion",
        "measure": "risk_neutral",
        "sigma_role": "diffusive",
        "jump_intensity": _real("jump_intensity", jump_intensity, nonnegative=True),
        "jump_mean": _real("jump_mean", jump_mean),
        "jump_std": _real("jump_std", jump_std, nonnegative=True),
        "jump_params_source": jump_params_source,
        "jump_risk": "unpriced",
    })
    return meta
