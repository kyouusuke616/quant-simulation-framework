"""Report figures built from already computed simulation outputs (E9.3).

Every function here is presentation only: it validates and draws outputs of
the simulation (price matrix), of ``risk.intervals`` (Monte Carlo intervals
of the VaR/CVaR estimators), of ``validation.statistics.
convergence_with_estimator`` (variance-reduction checkpoints) and of
``calibration.multi_asset.estimate_multi_asset_gbm`` (return correlation).
No estimator is recomputed; the only computation is the per-date
percentiles of the fan chart, a descriptive summary of the simulated
distribution.

Figures use ``Figure`` + ``FigureCanvasAgg`` (no desktop backend, no
pyplot state) and the local dark palette of ``simulation.plotting``;
global ``rcParams`` are never modified. Each function returns the open
figure and, when ``save_path`` is given, writes a PNG creating parent
directories.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from simulation.plotting import (
    _AMBER,
    _BLUE,
    _MUTED,
    _PANEL,
    _PURPLE,
    _RED,
    _TEAL,
    _TEXT,
    _save_figure,
    _style_axes,
    _style_legend,
    _validate_paths,
)


VARIANCE_REDUCTION_METHODS = ("none", "antithetic", "control", "qmc")

# Colour, marker and line style differ per method, so series stay
# distinguishable without relying on colour alone.
_METHOD_STYLE = {
    "none": {"label": "Plain Monte Carlo", "color": _TEAL, "marker": "o",
             "linestyle": "-"},
    "antithetic": {"label": "Antithetic variates", "color": _AMBER,
                   "marker": "s", "linestyle": "--"},
    "control": {"label": "Control variate", "color": _BLUE, "marker": "^",
                "linestyle": "-."},
    "qmc": {"label": "Randomized QMC", "color": _PURPLE, "marker": "D",
            "linestyle": ":"},
}

_DARK_TEXT = "#101820"


def _new_figure(figsize: tuple[float, float]) -> Figure:
    figure = Figure(figsize=figsize, layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def _finite_real(value: Any, name: str) -> float:
    """Return ``value`` as a finite float, rejecting bool and non-reals."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number.")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _percent(level: float) -> str:
    return f"{100 * level:g}%"


# ---------------------------------------------------------------- fan chart

def _validate_percentiles(percentiles: Any) -> tuple[float, ...]:
    try:
        values = tuple(_finite_real(p, "percentiles") for p in percentiles)
    except TypeError as exc:
        raise ValueError("percentiles must be a sequence of numbers.") from exc
    if len(values) < 3 or len(values) % 2 == 0:
        raise ValueError("percentiles must have an odd count of at least 3.")
    if any(p < 0 or p > 100 for p in values):
        raise ValueError("percentiles must lie in [0, 100].")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError("percentiles must be strictly increasing.")
    return values


def plot_fan_chart(
    paths: np.ndarray,
    horizon: float,
    *,
    percentiles: Sequence[float] = (5, 25, 50, 75, 95),
    save_path: str | Path | None = None,
) -> Figure:
    """Fan chart of per-date percentiles of the simulated price distribution.

    Bands are cross-sectional percentiles of the simulated prices at each
    date (``np.percentile(..., method="linear")``), i.e. a description of
    the simulated distribution; they are not confidence intervals of any
    estimator.

    Args:
        paths: Finite prices shaped ``(steps + 1, n_sims)``; row 0 is the
            common initial price.
        horizon: Positive horizon in years; dates are
            ``np.linspace(0, horizon, steps + 1)``.
        percentiles: Odd count (>= 3) of strictly increasing values in
            [0, 100]. Outer and inner values are paired into shaded bands;
            the middle one is drawn as a line (default 5/25/50/75/95).
        save_path: Optional PNG destination; parent directories are created.

    Returns:
        The open figure.

    Raises:
        ValueError: Invalid paths, horizon or percentiles.
    """
    paths = _validate_paths(paths)
    horizon = _finite_real(horizon, "horizon")
    if horizon <= 0:
        raise ValueError("horizon must be positive (years).")
    levels = _validate_percentiles(percentiles)

    times = np.linspace(0.0, horizon, paths.shape[0])
    bands = np.percentile(paths, levels, axis=1, method="linear")

    figure = _new_figure((12, 6.5))
    ax = figure.subplots()
    _style_axes(figure, ax)
    n_pairs = len(levels) // 2
    band_colors = (_TEAL, _BLUE, _PURPLE, _AMBER)
    for index in range(n_pairs):
        lower, upper = levels[index], levels[-1 - index]
        # Inner bands are drawn more opaque on top of the outer ones.
        alpha = 0.22 + 0.36 * index / max(n_pairs - 1, 1)
        ax.fill_between(times, bands[index], bands[-1 - index],
                        color=band_colors[index % len(band_colors)],
                        alpha=alpha, linewidth=0, zorder=2 + index,
                        label=f"Simulated price percentiles p{lower:g}-p{upper:g}")
    center = levels[n_pairs]
    center_label = ("Median of simulated prices (p50)" if center == 50
                    else f"Simulated price percentile p{center:g}")
    ax.plot(times, bands[n_pairs], color=_TEXT, linewidth=2.0,
            zorder=2 + n_pairs, label=center_label)
    ax.axhline(paths[0, 0], color=_AMBER, linestyle="--", linewidth=1.1,
               alpha=0.85, zorder=1,
               label=f"Initial price: {paths[0, 0]:.2f}")
    ax.set_title("GBM fan chart: percentiles of the simulated price "
                 f"distribution ({paths.shape[1]} paths)")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Price (asset currency)")
    ax.set_xlim(0.0, horizon)
    _style_legend(ax)
    _save_figure(figure, save_path)
    return figure


# ----------------------------------------------------------- loss histogram

def _interval_entry(block: Any, name: str) -> tuple[float, float | None, float | None]:
    if not isinstance(block, Mapping):
        raise ValueError(f"risk_intervals[{name!r}] must be a mapping.")
    try:
        estimate = _finite_real(block["estimate"], f"{name} estimate")
        raw_lower, raw_upper = block["lower"], block["upper"]
    except KeyError as exc:
        raise ValueError(
            f"risk_intervals[{name!r}] needs 'estimate', 'lower' and 'upper'."
        ) from exc
    if (raw_lower is None) != (raw_upper is None):
        raise ValueError(f"{name} lower and upper must both be None or numbers.")
    if raw_lower is None:
        return estimate, None, None
    lower = _finite_real(raw_lower, f"{name} lower")
    upper = _finite_real(raw_upper, f"{name} upper")
    if lower > upper:
        raise ValueError(f"{name} lower must not exceed upper.")
    return estimate, lower, upper


def plot_loss_histogram(
    terminal: np.ndarray,
    s0: float,
    risk_intervals: Mapping[str, Any],
    *,
    save_path: str | Path | None = None,
) -> Figure:
    """Histogram of terminal losses with VaR/CVaR and their estimator CIs.

    Losses are ``s0 - terminal`` in asset currency (negative values are
    gains). Vertical lines mark the VaR and CVaR point estimates; shaded
    spans are the Monte Carlo confidence intervals of those estimators
    (Monte Carlo error only), not percentiles of the loss distribution.

    Args:
        terminal: Finite, non-empty 1-D terminal prices.
        s0: Finite initial price.
        risk_intervals: The report block: a mapping with ``level`` (CI
            level in (0, 1)) and ``var``/``cvar`` mappings holding
            ``estimate``, ``lower`` and ``upper``. ``lower``/``upper`` may
            both be None (no span is drawn; the estimate line remains).
            Extra keys (``prob_loss``, ``interval_kind``, ``unit``...) are
            ignored. ``var["confidence"]``, if present, labels the VaR level.
        save_path: Optional PNG destination; parent directories are created.

    Returns:
        The open figure.

    Raises:
        ValueError: Invalid prices, s0 or interval block.
    """
    prices = np.asarray(terminal)
    if prices.dtype.kind not in "iuf" or prices.ndim != 1 or prices.size == 0:
        raise ValueError("terminal must be a non-empty 1-D array of real prices.")
    prices = prices.astype(float)
    if not np.isfinite(prices).all():
        raise ValueError("terminal must contain only finite prices.")
    initial = _finite_real(s0, "s0")
    if not isinstance(risk_intervals, Mapping):
        raise ValueError("risk_intervals must be a mapping.")
    if "var" not in risk_intervals or "cvar" not in risk_intervals:
        raise ValueError("risk_intervals must contain 'var' and 'cvar'.")
    var_est, var_lo, var_hi = _interval_entry(risk_intervals["var"], "var")
    cvar_est, cvar_lo, cvar_hi = _interval_entry(risk_intervals["cvar"], "cvar")
    raw_level = risk_intervals.get("level", risk_intervals["var"].get("level"))
    if raw_level is None:
        raise ValueError("risk_intervals must provide the CI 'level'.")
    level = _finite_real(raw_level, "level")
    if not 0 < level < 1:
        raise ValueError("level must be strictly between 0 and 1.")
    raw_confidence = risk_intervals["var"].get("confidence")
    confidence = (None if raw_confidence is None
                  else _finite_real(raw_confidence, "var confidence"))

    with np.errstate(over="ignore", invalid="ignore"):
        losses = initial - prices
    if not np.isfinite(losses).all():
        raise ValueError("Terminal losses exceed finite precision.")

    figure = _new_figure((11, 6))
    ax = figure.subplots()
    _style_axes(figure, ax)
    ax.hist(losses, bins=50, color=_TEAL, alpha=0.8, edgecolor=_PANEL,
            linewidth=0.4, label=f"Simulated losses ({losses.size} paths)")
    ax.axvline(0.0, color=_MUTED, linestyle="--", linewidth=1.0, alpha=0.8,
               label="Zero loss (S_T = s0)")
    ci = _percent(level)
    var_name = "VaR" if confidence is None else f"VaR {_percent(confidence)}"
    cvar_name = "CVaR" if confidence is None else f"CVaR {_percent(confidence)}"
    for name, estimate, lower, upper, color, style in (
            (var_name, var_est, var_lo, var_hi, _AMBER, "-"),
            (cvar_name, cvar_est, cvar_lo, cvar_hi, _RED, "-.")):
        if lower is not None and upper is not None:
            ax.axvspan(lower, upper, color=color, alpha=0.4, linewidth=0, zorder=3,
                       label=f"Monte Carlo CI ({ci}) of {name.split()[0]} "
                             f"estimator: [{lower:.2f}, {upper:.2f}]")
        ax.axvline(estimate, color=color, linestyle=style, linewidth=2.0,
                   zorder=4, label=f"{name} estimate: {estimate:.2f}")
    ax.set_title("Terminal loss distribution with VaR/CVaR estimator intervals")
    ax.set_xlabel("Loss s0 - S_T (asset currency)")
    ax.set_ylabel("Number of simulations")
    _style_legend(ax)
    _save_figure(figure, save_path)
    return figure


# ------------------------------------------------- variance-reduction runs

def _checkpoint_arrays(method: str, checkpoints: Any
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return n_evaluations, estimates and SEs (NaN where SE is None)."""
    if isinstance(checkpoints, (str, bytes, Mapping)) or not isinstance(
            checkpoints, Sequence) or len(checkpoints) == 0:
        raise ValueError(f"series[{method!r}] must be a non-empty list of checkpoints.")
    counts, estimates, errors = [], [], []
    for point in checkpoints:
        if not isinstance(point, Mapping):
            raise ValueError(f"series[{method!r}] checkpoints must be mappings.")
        try:
            raw_n, raw_estimate = point["n_evaluations"], point["estimate"]
            raw_se = point["standard_error"]
        except KeyError as exc:
            raise ValueError(
                f"series[{method!r}] checkpoints need 'n_evaluations', "
                "'estimate' and 'standard_error'.") from exc
        if (isinstance(raw_n, (bool, np.bool_))
                or not isinstance(raw_n, (int, np.integer)) or raw_n <= 0):
            raise ValueError("n_evaluations must be a positive integer.")
        counts.append(int(raw_n))
        estimates.append(_finite_real(raw_estimate, "estimate"))
        if raw_se is None:
            errors.append(np.nan)
        else:
            se = _finite_real(raw_se, "standard_error")
            if se < 0:
                raise ValueError("standard_error must be >= 0.")
            errors.append(se)
    if any(b <= a for a, b in zip(counts, counts[1:])):
        raise ValueError(f"series[{method!r}] n_evaluations must be strictly increasing.")
    return np.array(counts, dtype=float), np.array(estimates), np.array(errors)


def plot_variance_reduction_convergence(
    series: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    theoretical: float | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Compare variance-reduction techniques at equal integrand cost.

    Left panel: estimate vs ``n_evaluations`` (log x) with a +/-2 SE band of
    the estimator wherever the standard error is available. Right panel:
    standard error vs ``n_evaluations`` (log-log), skipping None. Checkpoints
    are nested prefixes of one run, hence correlated; a single realization
    need not converge monotonically.

    Args:
        series: Ordered mapping ``method -> checkpoints`` as returned by
            ``convergence_with_estimator``; methods are a non-empty subset
            of ``VARIANCE_REDUCTION_METHODS``. Each checkpoint needs
            ``n_evaluations`` (strictly increasing positive ints),
            ``estimate`` (finite) and ``standard_error`` (finite >= 0 or
            None); other keys are ignored.
        theoretical: Optional finite reference value drawn as a line.
        save_path: Optional PNG destination; parent directories are created.

    Returns:
        The open figure.

    Raises:
        ValueError: Unknown method, empty series or invalid checkpoints.
    """
    if not isinstance(series, Mapping) or len(series) == 0:
        raise ValueError("series must be a non-empty mapping of method -> checkpoints.")
    unknown = [m for m in series if m not in VARIANCE_REDUCTION_METHODS]
    if unknown:
        raise ValueError(
            f"Unknown methods {unknown}; expected a subset of "
            f"{VARIANCE_REDUCTION_METHODS}.")
    data = {method: _checkpoint_arrays(method, checkpoints)
            for method, checkpoints in series.items()}
    reference = None if theoretical is None else _finite_real(theoretical, "theoretical")

    figure = _new_figure((14, 5.4))
    est_ax, se_ax = figure.subplots(1, 2)
    _style_axes(figure, (est_ax, se_ax))
    any_se = False
    for method, (counts, estimates, errors) in data.items():
        style = _METHOD_STYLE[method]
        has_se = np.isfinite(errors)
        if has_se.any():
            any_se = True
            est_ax.fill_between(counts, estimates - 2 * np.where(has_se, errors, 0),
                                estimates + 2 * np.where(has_se, errors, 0),
                                where=has_se, interpolate=False,
                                color=style["color"], alpha=0.16, linewidth=0,
                                label=f"{style['label']}: ±2·SE of estimator")
            se_ax.plot(counts[has_se], errors[has_se], color=style["color"],
                       marker=style["marker"], linestyle=style["linestyle"],
                       markersize=5, linewidth=1.7, label=style["label"])
        est_ax.plot(counts, estimates, color=style["color"],
                    marker=style["marker"], linestyle=style["linestyle"],
                    markersize=5, linewidth=1.8, label=style["label"])
    if reference is not None:
        est_ax.axhline(reference, color=_TEXT, linestyle="--", linewidth=1.3,
                       label=f"Theoretical value: {reference:.4g}")
    est_ax.set_xscale("log")
    est_ax.set_title("Estimate vs cost (nested prefixes of one run)")
    est_ax.set_xlabel("Integrand evaluations (log scale)")
    est_ax.set_ylabel("Estimate (units of the integrand)")
    _style_legend(est_ax)

    se_ax.set_title("Estimator standard error vs cost")
    se_ax.set_xlabel("Integrand evaluations (log scale)")
    se_ax.set_ylabel("Standard error (units of the integrand, log scale)")
    se_ax.set_xscale("log")
    if any_se and np.nanmin(np.concatenate([d[2] for d in data.values()])) > 0:
        se_ax.set_yscale("log")
    if any_se:
        _style_legend(se_ax)
    else:
        se_ax.text(0.5, 0.5, "No standard error available", color=_MUTED,
                   ha="center", va="center", transform=se_ax.transAxes)
    _save_figure(figure, save_path)
    return figure


# ------------------------------------------------------ correlation heatmap

def plot_correlation_heatmap(
    correlation: np.ndarray,
    labels: Sequence[str],
    *,
    save_path: str | Path | None = None,
    title: str = "Sample correlation of daily log returns",
) -> Figure:
    """Annotated heatmap of a correlation matrix of daily log returns.

    Args:
        correlation: Finite, square, symmetric matrix with entries in
            [-1, 1] and unit diagonal (e.g. ``estimate_multi_asset_gbm(...)
            ["correlation"]``).
        labels: One non-empty label per row (e.g. the ``tickers``).
        save_path: Optional PNG destination; parent directories are created.
        title: Axes title; name the estimator when the matrix is not the
            sample correlation (e.g. a Ledoit-Wolf shrinkage estimate).

    Returns:
        The open figure.

    Raises:
        ValueError: Invalid matrix or labels.
    """
    matrix = np.asarray(correlation)
    if matrix.dtype.kind not in "iuf":
        raise ValueError("correlation must contain real numbers.")
    matrix = matrix.astype(float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("correlation must be a non-empty square matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("correlation must be finite.")
    if np.any(np.abs(matrix) > 1.0):
        raise ValueError("correlation entries must lie in [-1, 1].")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12):
        raise ValueError("correlation must be symmetric.")
    if not np.allclose(np.diag(matrix), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("correlation must have a unit diagonal.")
    if isinstance(labels, (str, bytes)):
        raise ValueError("labels must be a sequence of strings.")
    names = list(labels)
    if len(names) != matrix.shape[0] or not all(
            isinstance(name, str) and name for name in names):
        raise ValueError("labels must hold one non-empty string per row.")

    n = matrix.shape[0]
    side = min(max(4.5, 1.1 * n + 2.5), 16)
    figure = _new_figure((side + 1.2, side))
    ax = figure.subplots()
    _style_axes(figure, ax)
    ax.grid(False)
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(n), labels=names, rotation=45, ha="right")
    ax.set_yticks(range(n), labels=names)
    font = 10 if n <= 8 else max(5, 10 - (n - 8) // 2)
    for row in range(n):
        for col in range(n):
            value = matrix[row, col]
            # RdBu is light near 0 and saturated near +/-1.
            color = _TEXT if abs(value) >= 0.55 else _DARK_TEXT
            ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                    color=color, fontsize=font)
    colorbar = figure.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.ax.set_facecolor(_PANEL)
    colorbar.ax.tick_params(colors=_MUTED, labelsize=9, length=0)
    colorbar.outline.set_visible(False)
    colorbar.set_label("Correlation of daily log returns", color=_MUTED)
    ax.set_title(title)
    _save_figure(figure, save_path)
    return figure


__all__ = [
    "VARIANCE_REDUCTION_METHODS",
    "plot_correlation_heatmap",
    "plot_fan_chart",
    "plot_loss_histogram",
    "plot_variance_reduction_convergence",
]
