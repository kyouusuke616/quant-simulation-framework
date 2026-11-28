"""Structural checks for the E9.3 report figures (no pixel comparison)."""

import matplotlib
matplotlib.use("Agg")

from matplotlib.collections import PolyCollection
from matplotlib.colors import to_hex
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import pytest

from simulation import plotting
from simulation.report_plots import (
    plot_correlation_heatmap,
    plot_fan_chart,
    plot_loss_histogram,
    plot_variance_reduction_convergence,
)


def _legend_texts(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


def _assert_dark_style(figure):
    assert to_hex(figure.get_facecolor()) == plotting._BACKGROUND
    assert to_hex(figure.axes[0].get_facecolor()) == plotting._PANEL


def _paths():
    rng = np.random.default_rng(7)
    increments = rng.normal(0.0, 0.02, size=(12, 400))
    log_paths = np.vstack((np.zeros(400), np.cumsum(increments, axis=0)))
    return 100.0 * np.exp(log_paths)


def _risk_block(with_ci=True):
    ci = (5.0, 9.0) if with_ci else (None, None)
    cvar_ci = (8.0, 13.0) if with_ci else (None, None)
    return {
        "interval_kind": "monte_carlo_estimator",
        "level": 0.95,
        "unit": "asset currency",
        "var": {"estimate": 7.0, "lower": ci[0], "upper": ci[1],
                "confidence": 0.95, "level": 0.95},
        "cvar": {"estimate": 10.0, "lower": cvar_ci[0], "upper": cvar_ci[1]},
    }


def _checkpoints(se_first_none=False):
    rows = []
    for n, est, se in ((4, 1.2, 0.3), (16, 1.05, 0.15), (64, 1.01, 0.07)):
        rows.append({"n_units": n, "n_evaluations": 2 * n, "estimate": est,
                     "standard_error": se, "absolute_error": None,
                     "relative_error": None})
    if se_first_none:
        rows[0]["standard_error"] = None
    return rows


def test_fan_chart_structure_and_percentiles(tmp_path):
    original = matplotlib.rcParams["figure.facecolor"]
    paths = _paths()
    figure = plot_fan_chart(paths, 0.5, save_path=tmp_path / "sub" / "fan.png")
    ax = figure.axes[0]
    assert ax.get_xlabel() == "Time (years)"
    assert ax.get_ylabel() == "Price (asset currency)"
    assert "percentiles of the simulated price distribution" in ax.get_title()
    bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(bands) == 2
    assert len(ax.lines) == 2  # median and initial price
    median = ax.lines[0]
    np.testing.assert_allclose(median.get_xdata(), np.linspace(0, 0.5, 13))
    np.testing.assert_allclose(median.get_ydata(), np.median(paths, axis=1))
    texts = _legend_texts(ax)
    assert "Simulated price percentiles p5-p95" in texts
    assert "Simulated price percentiles p25-p75" in texts
    assert "Median of simulated prices (p50)" in texts
    assert not any("CI" in t or "confidence" in t.lower() for t in texts)
    _assert_dark_style(figure)
    assert matplotlib.rcParams["figure.facecolor"] == original
    assert (tmp_path / "sub" / "fan.png").is_file()


@pytest.mark.parametrize("kwargs", [
    {"horizon": 0.0}, {"horizon": float("nan")}, {"horizon": True},
    {"horizon": 1.0, "percentiles": (5, 50)},
    {"horizon": 1.0, "percentiles": (50, 25, 75)},
    {"horizon": 1.0, "percentiles": (-1, 50, 101)},
])
def test_fan_chart_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        plot_fan_chart(_paths(), **kwargs)


def test_fan_chart_rejects_invalid_paths():
    bad = _paths()
    bad[3, 2] = np.inf
    with pytest.raises(ValueError):
        plot_fan_chart(bad, 1.0)
    shifted = _paths()
    shifted[0, 0] = 99.0
    with pytest.raises(ValueError):
        plot_fan_chart(shifted, 1.0)


def test_loss_histogram_with_estimator_intervals(tmp_path):
    terminal = np.array([80.0, 90.0, 95.0, 100.0, 110.0, 120.0])
    figure = plot_loss_histogram(terminal, 100.0, _risk_block(),
                                 save_path=tmp_path / "loss.png")
    ax = figure.axes[0]
    assert ax.get_xlabel() == "Loss s0 - S_T (asset currency)"
    assert ax.get_ylabel() == "Number of simulations"
    heights = sum(p.get_height() for c in ax.containers for p in c.patches)
    assert heights == terminal.size
    spans = [p for p in ax.patches
             if isinstance(p, (Polygon, Rectangle)) and p not in
             [q for c in ax.containers for q in c.patches]]
    assert len(spans) == 2
    texts = _legend_texts(ax)
    assert any(t.startswith("Monte Carlo CI (95%) of VaR estimator") for t in texts)
    assert any(t.startswith("Monte Carlo CI (95%) of CVaR estimator") for t in texts)
    assert "VaR 95% estimate: 7.00" in texts
    assert "CVaR 95% estimate: 10.00" in texts
    xs = {line.get_label(): line.get_xdata()[0] for line in ax.lines}
    assert xs["VaR 95% estimate: 7.00"] == 7.0
    _assert_dark_style(figure)
    assert (tmp_path / "loss.png").is_file()


def test_loss_histogram_without_intervals_keeps_estimate_lines():
    figure = plot_loss_histogram(np.array([90.0, 105.0]), 100.0,
                                 _risk_block(with_ci=False))
    ax = figure.axes[0]
    bars = {q for c in ax.containers for q in c.patches}
    assert [p for p in ax.patches if p not in bars] == []
    labels = [line.get_label() for line in ax.lines]
    assert "VaR 95% estimate: 7.00" in labels
    assert "CVaR 95% estimate: 10.00" in labels
    assert not any("Monte Carlo CI" in t for t in _legend_texts(ax))


@pytest.mark.parametrize("block", [
    {"level": 0.95, "var": {"estimate": 1.0, "lower": None, "upper": None}},
    {"level": 0.95, "var": {"estimate": 1.0, "lower": 0.0, "upper": None},
     "cvar": {"estimate": 1.0, "lower": None, "upper": None}},
    {"level": 0.95, "var": {"estimate": 1.0, "lower": 2.0, "upper": 1.0},
     "cvar": {"estimate": 1.0, "lower": None, "upper": None}},
    {"level": 1.5, "var": {"estimate": 1.0, "lower": None, "upper": None},
     "cvar": {"estimate": 1.0, "lower": None, "upper": None}},
    {"level": 0.95, "var": {"estimate": float("nan"), "lower": None, "upper": None},
     "cvar": {"estimate": 1.0, "lower": None, "upper": None}},
])
def test_loss_histogram_rejects_invalid_blocks(block):
    with pytest.raises(ValueError):
        plot_loss_histogram(np.array([90.0, 110.0]), 100.0, block)


def test_loss_histogram_rejects_invalid_prices():
    with pytest.raises(ValueError):
        plot_loss_histogram(np.array([np.nan, 1.0]), 100.0, _risk_block())
    with pytest.raises(ValueError):
        plot_loss_histogram(np.array([]), 100.0, _risk_block())


def test_variance_reduction_convergence_structure(tmp_path):
    series = {"none": _checkpoints(), "antithetic": _checkpoints(se_first_none=True)}
    figure = plot_variance_reduction_convergence(
        series, theoretical=1.0, save_path=tmp_path / "vr.png")
    est_ax, se_ax = figure.axes[:2]
    assert est_ax.get_xscale() == "log"
    assert se_ax.get_xscale() == "log" and se_ax.get_yscale() == "log"
    assert est_ax.get_xlabel() == "Integrand evaluations (log scale)"
    bands = [c for c in est_ax.collections if isinstance(c, PolyCollection)]
    assert len(bands) == 2
    method_lines = [line for line in est_ax.lines
                    if line.get_label() in ("Plain Monte Carlo", "Antithetic variates")]
    assert len({line.get_marker() for line in method_lines}) == 2
    assert len({line.get_color() for line in method_lines}) == 2
    np.testing.assert_allclose(method_lines[0].get_xdata(), [8, 32, 128])
    texts = _legend_texts(est_ax)
    assert "Plain Monte Carlo: ±2·SE of estimator" in texts
    assert "Theoretical value: 1" in texts
    antithetic_se = next(line for line in se_ax.lines
                         if line.get_label() == "Antithetic variates")
    assert len(antithetic_se.get_xdata()) == 2  # None SE skipped
    _assert_dark_style(figure)
    assert (tmp_path / "vr.png").is_file()


def test_variance_reduction_convergence_handles_all_none_se():
    rows = [dict(row, standard_error=None) for row in _checkpoints()]
    figure = plot_variance_reduction_convergence({"qmc": rows})
    est_ax, se_ax = figure.axes[:2]
    assert not [c for c in est_ax.collections if isinstance(c, PolyCollection)]
    assert len(se_ax.lines) == 0
    assert any("No standard error" in t.get_text() for t in se_ax.texts)


@pytest.mark.parametrize("series", [
    {}, {"bogus": _checkpoints()}, {"none": []},
    {"none": [{"n_evaluations": 0, "estimate": 1.0, "standard_error": None}]},
    {"none": [{"n_evaluations": 4, "estimate": 1.0, "standard_error": -1.0}]},
    {"none": [{"n_evaluations": 4, "estimate": 1.0}]},
    {"none": list(reversed(_checkpoints()))},
])
def test_variance_reduction_convergence_rejects_invalid_series(series):
    with pytest.raises(ValueError):
        plot_variance_reduction_convergence(series)


def test_correlation_heatmap_structure(tmp_path):
    corr = np.array([[1.0, 0.8, -0.3], [0.8, 1.0, 0.1], [-0.3, 0.1, 1.0]])
    figure = plot_correlation_heatmap(corr, ["AAA", "BBB", "CCC"],
                                      save_path=tmp_path / "corr.png")
    ax, colorbar_ax = figure.axes
    image = ax.images[0]
    assert image.get_clim() == (-1.0, 1.0)
    assert len(ax.texts) == 9
    assert {t.get_text() for t in ax.texts} >= {"1.00", "0.80", "-0.30", "0.10"}
    assert colorbar_ax.get_ylabel() == "Correlation of daily log returns"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["AAA", "BBB", "CCC"]
    _assert_dark_style(figure)
    assert (tmp_path / "corr.png").is_file()


@pytest.mark.parametrize("corr, labels", [
    (np.array([[1.0, 0.5], [0.4, 1.0]]), ["A", "B"]),
    (np.array([[1.0, 1.5], [1.5, 1.0]]), ["A", "B"]),
    (np.array([[1.0, np.nan], [np.nan, 1.0]]), ["A", "B"]),
    (np.array([[1.0, 0.5], [0.5, 1.0]]), ["A"]),
    (np.array([[1.0, 0.5, 0.2]]), ["A"]),
    (np.array([[0.9, 0.5], [0.5, 1.0]]), ["A", "B"]),
])
def test_correlation_heatmap_rejects_invalid_inputs(corr, labels):
    with pytest.raises(ValueError):
        plot_correlation_heatmap(corr, labels)
