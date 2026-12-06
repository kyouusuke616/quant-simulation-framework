"""Destinations, atomic publication, figures and terminal text of the CLI.

Presentation only: figures come from ``simulation.plotting`` and
``simulation.report_plots`` (unchanged); the text prints values already in
the reports. Destinations are never overwritten: a bundle is written to a
staging directory next to the destination and renamed only when complete.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np

from simulation.report import write_report

FigureJob = tuple[str, Callable[[Path], Any]]


# ------------------------------------------------------------ destinations

def free_report_path(stem: str = "simulation", clock: Any = datetime) -> Path:
    """Choose a free implicit ``reports/<stem>.json`` without altering any run.

    ``clock`` provides ``now(tz)`` (``datetime`` by default; ``main.py``
    passes its own module-level ``datetime`` so tests can freeze it).
    """
    preferred = Path(f"reports/{stem}.json")
    if not preferred.exists() and not preferred.with_suffix("").exists():
        return preferred
    stamp = clock.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    candidate = preferred.with_name(f"{stem}-{stamp}.json")
    suffix = 1
    while candidate.exists() or candidate.with_suffix("").exists():
        candidate = preferred.with_name(f"{stem}-{stamp}-{suffix}.json")
        suffix += 1
    return candidate


def check_destination(report_path: Path) -> Path:
    """Reject an occupied run name before acquiring data or simulating."""
    destination = report_path.with_suffix("")
    if destination.exists() or report_path.exists():
        raise FileExistsError(
            f"Execution already exists: {destination} or {report_path}. Choose another --report name.")
    return destination


def check_new_directory(directory: Path, option: str) -> Path:
    """Reject an existing directory/file for a figures-only destination."""
    if directory.exists():
        raise FileExistsError(f"{directory} already exists. Choose another {option} directory.")
    return directory


# ------------------------------------------------------------- publication

def publish_bundle(destination: Path, figure_jobs: Sequence[FigureJob], *,
                   report: Mapping[str, Any] | None = None, show: bool = False) -> list[Path]:
    """Write figures (and ``report.json``) to staging, then rename atomically.

    Any failure removes the staging directory and leaves ``destination``
    absent. ``show=True`` displays the pyplot figures after publication;
    otherwise the non-interactive Agg backend is selected first.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    figures: list[Any] = []
    plt: Any = None
    published = False
    written = []
    try:
        if figure_jobs:
            if not show:
                import matplotlib
                matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        for name, build in figure_jobs:
            figures.append(build(staging / name))
            written.append(destination / name)
        if report is not None:
            write_report(report, staging / "report.json")
            written.insert(0, destination / "report.json")
        if destination.exists():
            raise FileExistsError(f"{destination} already exists; nothing was published.")
        staging.rename(destination)
        published = True
    except Exception:
        shutil.rmtree(staging)
        raise
    finally:
        if plt is not None:
            try:
                if published and show and figures:
                    plt.show()
            finally:
                for figure in figures:
                    plt.close(figure)
    return written


def _save(figure: Any, path: Path) -> Any:
    """Save like ``simulation.plotting._save_figure`` (dpi 150, dark face)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor=figure.get_facecolor())
    return figure


def _relabel(figure: Any, *, title: str | None = None, xlabel: str | None = None,
             ylabel: str | None = None, replace: tuple[str, str] | None = None) -> None:
    """Adjust the labels of a one-axes report figure (presentation only)."""
    from simulation.plotting import _style_legend

    ax = figure.axes[0]
    if title is not None:
        ax.set_title(title)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if replace is not None:
        old, new = replace
        for artist in (*ax.lines, *ax.collections, *ax.patches):
            label = artist.get_label()
            if label and not label.startswith("_") and old in label:
                artist.set_label(label.replace(old, new))
        _style_legend(ax)


def _histogram_intervals(report: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """VaR/CVaR block for ``plot_loss_histogram`` and whether CIs are drawn.

    Without ``results.risk_intervals`` (variance reduction: the i.i.d.
    intervals do not hold) the point estimates of ``results.risk`` are drawn
    with no interval; the CI level passed is a placeholder never displayed
    because both bounds are ``None``.
    """
    results = report["results"]
    intervals = results.get("risk_intervals")
    if intervals:
        return dict(intervals), True
    risk = results["risk"]
    confidence = report["simulation"]["confidence"]
    return {"level": 0.95,
            "var": {"estimate": risk["var"], "lower": None, "upper": None,
                    "confidence": confidence},
            "cvar": {"estimate": risk["cvar"], "lower": None, "upper": None}}, False


def single_asset_figure_jobs(report: Mapping[str, Any], paths: np.ndarray,
                             *, include_paths: bool = True,
                             include_convergence: bool = True) -> list[FigureJob]:
    """Figures of a single-asset simulation (v1 or v2) from its paths."""
    from simulation.plotting import plot_convergence, plot_paths
    from simulation.report_plots import (plot_fan_chart, plot_loss_histogram,
                                         plot_variance_reduction_convergence)

    ticker = report["historical_data"]["ticker"]
    horizon = report["simulation"]["horizon"]
    s0 = report["last_price"]
    mode = report.get("sampling", {}).get("variance_reduction", "none")
    blocks, has_ci = _histogram_intervals(report)
    jobs: list[FigureJob] = []
    if include_paths:
        jobs.append(("paths.png", lambda path: plot_paths(
            paths, title=f"GBM price paths: {ticker}", save_path=path)))

    def fan(path: Path) -> Any:
        figure = plot_fan_chart(paths, horizon)
        _relabel(figure, title=f"GBM fan chart: {ticker}, percentiles of simulated prices "
                               f"({paths.shape[1]} paths; not confidence intervals)")
        return _save(figure, path)

    def histogram(path: Path) -> Any:
        figure = plot_loss_histogram(paths[-1], s0, blocks)
        if not has_ci:
            reason = ("not saved in this report" if mode == "none" else
                      f"i.i.d. intervals do not hold for variance_reduction={mode}")
            _relabel(figure, title=f"Terminal loss distribution: {ticker} "
                                   f"(no estimator CI: {reason})")
        else:
            _relabel(figure, title=f"Terminal loss distribution: {ticker}, VaR/CVaR with "
                                   "Monte Carlo estimator intervals")
        return _save(figure, path)

    jobs += [("fan-chart.png", fan), ("loss-histogram.png", histogram)]
    if include_convergence:
        if "convergence" in report:
            jobs.append(("convergence.png",
                         lambda path: plot_convergence(report["convergence"], path)))
        else:
            block = report["convergence_estimator"]
            jobs.append(("convergence.png", lambda path: plot_variance_reduction_convergence(
                {block["variance_reduction"]: block["checkpoints"]},
                theoretical=block["theoretical"], save_path=path)))
    return jobs


def ticker_label(tickers: Sequence[str], shown: int = 3) -> str:
    """Tickers for a figure title: the first ``shown`` and ``+N`` for the rest.

    Long portfolios would otherwise push the title past the figure edge; the
    full list stays in the report and in the correlation heatmap axes.
    """
    names = ", ".join(tickers[:shown])
    hidden = len(tickers) - shown
    return names if hidden <= 0 else f"{names} +{hidden}"


def multi_asset_figure_jobs(report: Mapping[str, Any], values: np.ndarray) -> list[FigureJob]:
    """Portfolio fan chart, portfolio loss histogram and correlation heatmap."""
    from simulation.report_plots import (plot_correlation_heatmap, plot_fan_chart,
                                         plot_loss_histogram)

    parameters = report["model_parameters"]["multi_asset_gbm"]
    tickers = parameters["tickers"]
    horizon = report["simulation"]["horizon"]
    v0 = report["portfolio"]["initial_value"]
    names = ticker_label(tickers)

    def fan(path: Path) -> Any:
        figure = plot_fan_chart(values, horizon)
        _relabel(figure, title=f"Buy-and-hold portfolio ({names}):\npercentiles of simulated "
                               f"values ({values.shape[1]} paths; not confidence intervals)",
                 ylabel="Portfolio value (portfolio currency; V0 = "
                        f"{v0:g})", replace=("price", "portfolio value"))
        return _save(figure, path)

    def histogram(path: Path) -> Any:
        figure = plot_loss_histogram(values[-1], v0, report["results"]["risk_intervals"])
        _relabel(figure, title=f"Portfolio terminal loss ({names}):\nVaR/CVaR with Monte "
                               "Carlo estimator intervals",
                 xlabel="Loss V0 - V_T (portfolio currency)",
                 replace=("S_T = s0", "V_T = V0"))
        return _save(figure, path)

    def heatmap(path: Path) -> Any:
        return plot_correlation_heatmap(
            np.asarray(parameters["correlation"]), tickers, save_path=path,
            title="Sample correlation of daily log returns (historical, no shrinkage)")

    return [("fan-chart.png", fan), ("loss-histogram.png", histogram),
            ("correlation-heatmap.png", heatmap)]


# -------------------------------------------------------------------- text

UNDEFINED = "indefinido"


def _number(value: Any, spec: str) -> str:
    """Format a report number; ``None`` (an undefined estimate) as "indefinido"."""
    return UNDEFINED if value is None else format(value, spec)


def interval_lines(intervals: Mapping[str, Any] | None, *, scope: str,
                   unit_note: str) -> list[str]:
    """Monte Carlo estimator intervals of P(loss), VaR and CVaR."""
    if not intervals:
        return []
    level = intervals["level"]
    lines = [f"IC {level:.0%} do estimador Monte Carlo (erro de amostragem, {scope}; "
             f"{unit_note}):"]
    for key, label in (("prob_loss", "P(perda)"), ("var", "VaR"), ("cvar", "CVaR")):
        item = intervals[key]
        if item["lower"] is None or item["upper"] is None:
            bounds = ("indefinido (poucas perdas na cauda)" if item.get("note")
                      else "indefinido")
        else:
            bounds = f"[{item['lower']:.6g}, {item['upper']:.6g}]"
        if item.get("saturated") and item.get("coverage") is not None:
            bounds += f" (saturado; cobertura real {item['coverage']:.1%})"
        lines.append(f"  {label}: {_number(item.get('estimate'), '.6g')} {bounds}")
    return lines


def _risk_line(risk: Mapping[str, Any], currency: str) -> str:
    return (f"Preço/valor esperado: {risk['expected_price']:.6g} {currency} | "
            f"P(perda): {risk['prob_loss']:.2%} | VaR: {risk['var']:.6g} {currency} | "
            f"CVaR: {risk['cvar']:.6g} {currency}")


def simulation_summary(report: Mapping[str, Any]) -> str:
    """Risk, intervals and contributions of a v1/v2 simulation report."""
    simulation = report["simulation"]
    if report.get("model") == "multi_asset_gbm":
        parameters = report["model_parameters"]["multi_asset_gbm"]
        portfolio = report["portfolio"]
        results = report["results"]
        lines = [f"\nCarteira GBM multiativo (medida física P): {', '.join(parameters['tickers'])}",
                 f"Horizonte {simulation['horizon']:g} ano(s), {simulation['steps']} passos, "
                 f"{simulation['n_sims']} trajetórias, semente {simulation['seed']}, "
                 f"confiança do VaR {simulation['confidence']:.1%}",
                 f"Pesos iniciais ({portfolio['weights_source']}): "
                 + ", ".join(f"{t} {w:.4g}" for t, w in zip(parameters["tickers"],
                                                           portfolio["weights"]))
                 + f"; V0 = {portfolio['initial_value']:g}; buy-and-hold",
                 "Correlação: amostral histórica dos log-retornos diários (sem shrinkage).",
                 _risk_line(results["risk"], "(moeda da carteira)"),
                 *interval_lines(results["risk_intervals"],
                                 scope="parâmetros calibrados fixos",
                                 unit_note="não é percentil de valor"),
                 "Contribuições ao CVaR, C_i = E[L_i | L >= VaR] (empates incluídos):"]
        contributions = results["cvar_contributions"]
        for ticker, value in zip(contributions["tickers"], contributions["contributions"]):
            lines.append(f"  {ticker}: {value:.6g}")
        lines.append(f"  Soma: {contributions['sum_of_contributions']:.6g} "
                     f"(CVaR {contributions['cvar']:.6g})")
        lines.append("Média terminal por ativo (estimativa vs s0*exp(mu*T)):")
        for row in results["terminal_mean_by_asset"]:
            lines.append(f"  {row['ticker']}: {row['estimate']:.6g} vs {row['theoretical']:.6g} "
                         f"(EP {_number(row.get('standard_error'), '.3g')})")
        return "\n".join(lines)
    parameters = report["parameters"]
    results = report["results"]
    lines = [f"\nSimulação GBM (medida física P): {report['historical_data']['ticker']}",
             f"Último preço: {report['last_price']:.6g} | mu = {parameters['mu']:.2%} ano^-1 | "
             f"sigma = {parameters['sigma']:.2%} ano^-1/2",
             f"Horizonte {simulation['horizon']:g} ano(s), {simulation['steps']} passos, "
             f"{simulation['n_sims']} trajetórias, semente {simulation['seed']}, "
             f"confiança do VaR {simulation['confidence']:.1%}"]
    sampling = report.get("sampling")
    if sampling is not None:
        lines.append(f"Amostragem: {sampling['variance_reduction']} ({sampling['rng']})")
    lines.append(_risk_line(results["risk"], "(moeda do ativo)"))
    lines += interval_lines(results.get("risk_intervals"), scope="mu/sigma fixos",
                            unit_note="não é percentil de preço")
    if "risk_intervals_omitted" in results:
        lines.append(f"Intervalos de risco omitidos: {results['risk_intervals_omitted']}")
    estimator = results.get("terminal_mean_estimator")
    if estimator is not None:
        se = estimator.get("standard_error")
        lines.append(f"E[S_T] estimado ({estimator['method']}): {estimator['estimate']:.6g}"
                     + ("" if se is None else f" (EP {se:.3g})")
                     + f"; teórico {results['terminal']['mean']['theoretical']:.6g}")
    else:
        lines.append(f"E[S_T] estimado: {results['terminal']['mean']['estimate']:.6g}; "
                     f"teórico {results['terminal']['mean']['theoretical']:.6g}")
    return "\n".join(lines)


def pricing_summary(report: Mapping[str, Any]) -> str:
    inputs = report["inputs"]
    metadata = report["pricing_metadata"]
    results = report["results"]
    lines = [f"\nBlack-Scholes-Merton analítico: {inputs['option_kind']} europeia",
             f"Medida: {metadata['measure']} (drift r - q; o mu histórico nunca é usado)",
             f"r = {metadata['r']:.6g} ano^-1 | q = {metadata['q']:.6g} ano^-1 (contínuas)",
             f"sigma = {metadata['sigma']:.6g} ano^-1/2 (origem: {metadata['sigma_source']})",
             f"S = {inputs['spot']:.6g} ({inputs['spot_source']}) | K = {inputs['strike']:.6g} | "
             f"T = {inputs['maturity']:g} ano(s)",
             f"Preço: {results['price']:.6g} (moeda do ativo)",
             "Gregas: " + ", ".join(f"{name} {value:.6g}"
                                    for name, value in results["greeks"].items())]
    implied = results.get("implied_volatility")
    if implied is not None:
        lines.append(f"Volatilidade implícita (preço de mercado {implied['market_price']:.6g}): "
                     f"{implied['implied_volatility']:.6g} ano^-1/2 (medida Q)")
    lines += [f"Aviso: {warning}" for warning in report.get("warnings", [])]
    return "\n".join(lines)


def _bounds(interval: Sequence[Any] | None) -> str:
    """``[lower, upper]``, or "indefinido" when the interval is undefined."""
    if interval is None or any(bound is None for bound in interval):
        return UNDEFINED
    return f"[{interval[0]:.6g}, {interval[1]:.6g}]"


def calibration_summary(report: Mapping[str, Any]) -> str:
    parameters = report["parameters"]
    results = report["results"]
    level = report["configuration"]["level"]
    drift = results["drift_standard_error"]
    lines = [f"\nCalibração GBM (medida física P): {report['historical_data']['ticker']} "
             f"({parameters['n_returns']} retornos diários, {parameters['trading_days_per_year']} "
             "pregões/ano)",
             f"mu = {parameters['mu']:.6g} ano^-1 (drift do preço) | "
             f"sigma = {parameters['sigma']:.6g} ano^-1/2",
             f"IC {level:.0%} de mu ({drift['method']}): {_bounds(drift['interval'])} "
             f"(EP {_number(drift.get('se_mu'), '.3g')})"]
    for key in ("sigma_chi2_interval", "sigma_block_bootstrap_interval"):
        item = results[key]
        lines.append(f"IC {level:.0%} de sigma ({item['method']}): {_bounds(item['interval'])}")
    lines.append("Intervalos de incerteza de calibração; não incluem erro Monte Carlo nem "
                 "erro de modelo e não são previsões de preço.")
    lines += [f"Aviso: {warning}" for warning in report.get("warnings", []) if warning]
    return "\n".join(lines)


def diagnostics_summary(report: Mapping[str, Any]) -> str:
    diagnostics = report["results"]["gbm_diagnostics"]
    configuration = report["configuration"]
    holm = diagnostics["multiple_testing"].get("holm") if configuration["holm"] else None
    lines = [f"\nDiagnóstico GBM (erro de modelo): {report['historical_data']['ticker']}, "
             f"{diagnostics['n']} log-retornos diários, alpha = {configuration['alpha']:g}",
             "Teste: p-valor" + (" | p-valor Holm" if holm else "")]
    for test in diagnostics["tests"]:
        line = f"  {test['name']}: {_number(test.get('pvalue'), '.4g')}"
        if holm:
            # Tests with an undefined p-value are left out of the Holm family.
            line += f" | {_number(holm.get(test['name']), '.4g')}"
        lines.append(line)
    lines += [f"Aviso: {warning}" for warning in report.get("warnings", [])]
    return "\n".join(lines)
