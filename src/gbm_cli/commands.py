"""Parsers and handlers of ``main.py simulate|price|risk|calibrate|diagnose|replay``.

Orchestration only: every number comes from the reviewed builders of
``simulation.report`` (schema v2) and every figure from
``simulation.plotting``/``simulation.report_plots``. Options may also come
from ``--config run.toml`` (see ``gbm_cli.config``), with precedence
CLI > file > default recorded in the report's ``run_configuration``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from gbm_cli import SUBCOMMANDS
from gbm_cli import config as run_config
from gbm_cli import output, sources
from calibration.fundamentals import normalize_ticker
from simulation.report import (SamplingConfig, SimulationConfig, read_replay_settings,
                               run_calibration, run_diagnostics, run_multi_asset_simulation,
                               run_pricing, run_simulation)
from simulation.variance_reduction import qmc_points_per_scramble

#: Simulation models with a replayable schema-v2 builder.
SIMULATION_MODELS = ("gbm",)


# ------------------------------------------------------------ value types

def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a nonnegative integer") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def finite_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite number") from exc
    if number != number or number in (float("inf"), float("-inf")):
        raise argparse.ArgumentTypeError("must be a finite number")
    return number


def positive_float(value: str) -> float:
    number = finite_float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def open_unit(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be strictly between 0 and 1") from exc
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError("must be strictly between 0 and 1")
    return number


def ticker_list(value: str) -> list[str]:
    try:
        tickers = [normalize_ticker(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid ticker list: {exc}") from exc
    if len(tickers) < 2:
        raise argparse.ArgumentTypeError("needs at least two tickers (use --ticker for one)")
    if len(set(tickers)) != len(tickers):
        raise argparse.ArgumentTypeError("tickers must be unique")
    return tickers


def float_list(value: str) -> list[float]:
    try:
        return [finite_float(item) for item in value.split(",")]
    except argparse.ArgumentTypeError as exc:
        raise argparse.ArgumentTypeError("must be comma-separated finite numbers") from exc


# ----------------------------------------------------------------- parsers

_DESCRIPTION = """Subcommands of the GBM research simulator (reports in schema v2).

Without a subcommand, main.py keeps its original flat interface
(python main.py --help). Every subcommand accepts --config RUN.TOML."""

def _config_help(name: str) -> str:
    recorded = {"risk": "not recorded (risk writes no JSON)",
                "replay": "not recorded (replay keeps the saved run_configuration)"}
    return (f"TOML file with a [{name}] table; keys are this subcommand's long options with "
            "'_' (--prices-csv -> prices_csv); relative paths resolve against the working directory; "
            "precedence CLI > file > default, "
            + recorded.get(name, "recorded in the report's run_configuration")
            + " (Python 3.11+, tomllib). The command line undoes file values: negated flags "
            "(--no-holm, --plot, ...), --no-weights/--no-spot/--no-market-price; an option "
            "typed on the command line discards the file options it excludes (e.g. --assets "
            "drops a file ticker; --vol drops vol_from_history; --variance-reduction other "
            "than qmc drops qmc_scrambles), recorded as "
            "'overridden_by_cli'")

_DATA_EPILOG = """Price data: yfinance by default (network); --prices-csv PATH reads a local
CSV ('date' ISO YYYY-MM-DD, 'close' adjusted) cached under period 'full_file';
--offline uses the latest verified snapshot in --cache-dir (never the network).
Company fundamentals are not fetched by subcommands."""

_EPILOGS = {
    "simulate": """Models: only 'gbm' has a replayable schema-v2 builder today. The reviewed
merton, kou, heston and garch-t simulators are pending report builders and
are not offered here.
Variance reduction is a sampling mode: none (i.i.d.), antithetic (even
--n-sims) or qmc (--n-sims = --qmc-scrambles * 2^k). The control variate is
an estimator, not a sampling mode, so it is not an option. Monte Carlo risk
intervals (Wilson, order statistics) are reported only for 'none'.
Multi-asset (--assets T1,T2,...): correlated GBM, historical sample
correlation of daily log returns on common dates (inner join, no
shrinkage); --correlation-from-history is required because no correlation
is ever assumed implicitly. Buy-and-hold portfolio, initial value 1,
--weights fractions (default equal); all assets treated as one currency.
Physical measure P with historical drift: scenarios, not forecasts.
Figures: paths, fan chart (percentiles of simulated prices, not confidence
intervals), loss histogram (VaR/CVaR with estimator intervals) and
convergence; multi-asset: portfolio fan chart, loss histogram and
correlation heatmap.

""" + _DATA_EPILOG,
    "price": """European option, analytic Black-Scholes-Merton under the risk-neutral
measure Q: drift r - q (continuous rates, year^-1); the historical drift mu
is never used. sigma (year^-1/2) comes from exactly one of --vol
(user_supplied) or --vol-from-history (historical_proxy: volatility of the
price snapshot under P, NOT an implied volatility). --market-price adds the
implied volatility. --vol requires --spot; with --vol-from-history the spot
defaults to the snapshot's last close.

""" + _DATA_EPILOG,
    "risk": """Reads and replay-validates (offline) a v1 or v2 simulation report, single-
or multi-asset, and prints risk, Monte Carlo estimator intervals and CVaR
contributions. No JSON is written. --plots DIR (new) re-runs the saved
paths and saves the loss histogram and the fan chart (and the correlation
heatmap for multi-asset reports).""",
    "calibrate": """GBM calibration with parameter uncertainty (schema v2, report_kind
'calibration'): mu (price drift, year^-1) and sigma (year^-1/2) from 252
trading days per year; drift standard error, chi-square and moving-block
bootstrap intervals of sigma (calibration uncertainty only).

""" + _DATA_EPILOG,
    "diagnose": """GBM adequacy diagnostics on daily log returns (schema v2, report_kind
'diagnostics'): normality, autocorrelation and ARCH tests (model error).
p-values are uncorrected unless --holm.

""" + _DATA_EPILOG,
    "replay": """Replays offline any supported v1/v2 report (simulation, pricing,
calibration, diagnostics) and republishes it with the same kind and
settings (read_replay_settings); run_configuration is preserved.""",
}

_HELP = {"simulate": "simulate GBM paths (single asset or correlated portfolio)",
         "price": "price a European option with Black-Scholes-Merton (measure Q)",
         "risk": "print the risk of a saved simulation report (offline)",
         "calibrate": "calibrate GBM parameters with their uncertainty",
         "diagnose": "test the GBM i.i.d. normal law on daily log returns",
         "replay": "replay and republish any supported report offline"}


def _add_data(parser: argparse.ArgumentParser, *, ticker_help: str) -> None:
    group = parser.add_argument_group("price data")
    group.add_argument("--ticker", type=normalize_ticker, help=ticker_help)
    group.add_argument("--period", default="3y", help="price history period (default: 3y)")
    group.add_argument("--offline", action=argparse.BooleanOptionalAction, default=False,
                       help="latest cached snapshot from --cache-dir; never uses the network")
    group.add_argument("--prices-csv", dest="prices_csv", type=Path, metavar="PATH",
                       help="local CSV of adjusted daily closes ('date', 'close')")
    group.add_argument("--cache-dir", dest="cache_dir", type=Path, metavar="DIR",
                       help="snapshot cache (never overwritten); required by --offline")


def _add_report(parser: argparse.ArgumentParser, stem: str, *, plot: bool) -> None:
    parser.add_argument("--report", type=Path,
                        help=f"new output run name (default: a free reports/{stem}.json); the "
                             "bundle is written to the directory without '.json'")
    if plot:
        parser.add_argument("--no-plot", "--plot", dest="no_plot", action=run_config.PlotAction,
                            help="do not open the interactive chart (PNG files are still "
                                 "saved); --plot opens it (default)")


def _simulate(parser: argparse.ArgumentParser) -> None:
    _add_data(parser, ticker_help="single-asset ticker (e.g. PETR4.SA, AAPL; label for --prices-csv)")
    multi = parser.add_argument_group("multi-asset")
    multi.add_argument("--assets", type=ticker_list, metavar="T1,T2,...",
                       help="correlated multi-asset portfolio (requires --correlation-from-history)")
    multi.add_argument("--correlation-from-history", dest="correlation_from_history",
                       action=argparse.BooleanOptionalAction, default=False,
                       help="use the historical sample correlation of daily log returns")
    weights = multi.add_mutually_exclusive_group()
    weights.add_argument("--weights", type=float_list, metavar="W1,W2,...",
                         help="initial weights, fractions of the portfolio value (default: equal)")
    weights.add_argument("--no-weights", dest="weights", action=run_config.UnsetAction,
                         help="equal weights even if --config sets weights")
    model = parser.add_argument_group("model and sampling")
    model.add_argument("--model", choices=SIMULATION_MODELS, default="gbm",
                       help="simulation model (default: gbm; others pending report builders)")
    model.add_argument("--horizon", type=positive_float, default=1.0,
                       help="horizon in years (default: 1)")
    model.add_argument("--steps", type=positive_int, default=252,
                       help="time steps (default: 252)")
    model.add_argument("--n-sims", dest="n_sims", type=positive_int, default=1000,
                       help="number of paths (default: 1000)")
    model.add_argument("--seed", type=nonnegative_int, default=42, help="random seed (default: 42)")
    model.add_argument("--confidence", type=open_unit, default=0.95,
                       help="VaR confidence level (default: 0.95)")
    model.add_argument("--variance-reduction", dest="variance_reduction",
                       choices=("none", "antithetic", "qmc"), default="none",
                       help="sampling mode (default: none); control variate is not a sampling mode")
    model.add_argument("--qmc-scrambles", dest="qmc_scrambles", type=positive_int, default=16,
                       help="randomized QMC scrambles, only with qmc (default: 16)")
    _add_report(parser, "simulate", plot=True)


def _price(parser: argparse.ArgumentParser) -> None:
    option = parser.add_argument_group("option (required: --kind, --strike, --maturity, --rate)")
    option.add_argument("--kind", choices=("call", "put"), help="European call or put")
    option.add_argument("--strike", type=positive_float, help="strike (asset currency)")
    option.add_argument("--maturity", type=positive_float, help="time to maturity in years")
    option.add_argument("--rate", type=finite_float,
                        help="risk-free rate r, continuous, year^-1")
    option.add_argument("--dividend-yield", dest="dividend_yield", type=finite_float,
                        default=0.0, help="dividend yield q, continuous, year^-1 (default: 0)")
    spot = option.add_mutually_exclusive_group()
    spot.add_argument("--spot", type=positive_float,
                      help="spot price (default with --vol-from-history: last close)")
    spot.add_argument("--no-spot", dest="spot", action=run_config.UnsetAction,
                      help="clear a spot set by --config")
    market = option.add_mutually_exclusive_group()
    market.add_argument("--market-price", dest="market_price", type=positive_float,
                        help="quoted option price; adds the implied volatility")
    market.add_argument("--no-market-price", dest="market_price",
                        action=run_config.UnsetAction,
                        help="clear a market price set by --config")
    vol = parser.add_argument_group("volatility (exactly one)")
    vol.add_argument("--vol", type=positive_float, help="user-supplied sigma, year^-1/2")
    vol.add_argument("--vol-from-history", dest="vol_from_history",
                     action=argparse.BooleanOptionalAction, default=False,
                     help="historical volatility as a proxy (P, not implied Q); needs price data")
    _add_data(parser, ticker_help="ticker of the price history (only with --vol-from-history)")
    _add_report(parser, "price", plot=False)


def _risk(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", type=Path, metavar="REPORT",
                        help="saved simulation report (v1 or v2)")
    parser.add_argument("--plots", type=Path, metavar="DIR",
                        help="new directory for the loss histogram and fan chart")


def _calibrate(parser: argparse.ArgumentParser) -> None:
    _add_data(parser, ticker_help="ticker (e.g. PETR4.SA, AAPL; label for --prices-csv)")
    parser.add_argument("--level", type=open_unit, default=0.95,
                        help="interval level (default: 0.95)")
    parser.add_argument("--seed", type=nonnegative_int, default=42,
                        help="bootstrap seed (default: 42)")
    _add_report(parser, "calibrate", plot=False)


def _diagnose(parser: argparse.ArgumentParser) -> None:
    _add_data(parser, ticker_help="ticker (e.g. PETR4.SA, AAPL; label for --prices-csv)")
    parser.add_argument("--alpha", type=open_unit, default=0.05,
                        help="test level (default: 0.05)")
    parser.add_argument("--holm", action=argparse.BooleanOptionalAction, default=False,
                        help="add Holm-adjusted p-values (multiple testing)")
    _add_report(parser, "diagnose", plot=False)


def _replay(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", type=Path, metavar="REPORT",
                        help="saved v1/v2 report to replay offline")
    _add_report(parser, "replay", plot=True)


_BUILDERS = {"simulate": _simulate, "price": _price, "risk": _risk,
             "calibrate": _calibrate, "diagnose": _diagnose, "replay": _replay}


_DATA_PAIR = (("offline",), ("prices_csv",))

#: Options that exclude each other, per subcommand (CLI wins over the file;
#: see ``gbm_cli.config.resolve``).
EXCLUSIVE: dict[str, tuple[run_config.Exclusive, ...]] = {
    "simulate": ((("assets", "correlation_from_history", "weights"),
                  ("ticker", "prices_csv", "variance_reduction", "qmc_scrambles")),
                 _DATA_PAIR),
    "price": ((("vol",),
               ("vol_from_history", "ticker", "period", "offline", "prices_csv", "cache_dir")),
              _DATA_PAIR),
    "calibrate": (_DATA_PAIR,),
    "diagnose": (_DATA_PAIR,),
}

#: Values that do not activate an option for ``EXCLUSIVE``.
INACTIVE = {"variance_reduction": "none"}

#: Options that apply only to one value of another option (see ``resolve``).
REQUIRES = {"qmc_scrambles": ("variance_reduction", "qmc")}


def build_parser() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    """Return the subcommand parser and each subparser by name."""
    parser = argparse.ArgumentParser(
        prog="main.py", description=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", metavar="SUBCOMMAND", required=True)
    subparsers = {}
    for name in SUBCOMMANDS:
        sub = commands.add_parser(
            name, help=_HELP[name], description=_HELP[name][0].upper() + _HELP[name][1:] + ".",
            epilog=_EPILOGS[name], formatter_class=argparse.RawDescriptionHelpFormatter)
        _BUILDERS[name](sub)
        sub.add_argument("--config", type=Path, metavar="RUN.TOML", help=_config_help(name))
        subparsers[name] = sub
    return parser, subparsers


def parse(tokens: list[str]) -> tuple[argparse.Namespace, argparse.ArgumentParser, dict[str, Any]]:
    """Parse ``tokens`` and apply ``--config``; return args, subparser, run_configuration."""
    parser, subparsers = build_parser()
    args = parser.parse_args(tokens)
    probe, probe_subparsers = build_parser()
    for sub in probe_subparsers.values():
        run_config.suppress_defaults(sub)
    given = probe.parse_args(tokens)
    del given.command
    sub = subparsers[args.command]
    try:
        provenance = run_config.resolve(args, given, sub, args.command, SUBCOMMANDS,
                                        EXCLUSIVE.get(args.command, ()), INACTIVE,
                                        REQUIRES)
    except ValueError as exc:  # unreadable files (OSError) propagate to cli()
        sub.error(str(exc))
    return args, sub, provenance


# ----------------------------------------------------------------- helpers

def _destination(args: argparse.Namespace, stem: str) -> Path:
    if args.report is None:
        args.report = output.free_report_path(stem)
    return output.check_destination(args.report)


def _check_data(args: argparse.Namespace, sub: argparse.ArgumentParser) -> None:
    if args.offline and args.prices_csv is not None:
        sub.error("--offline and --prices-csv are mutually exclusive")
    if args.offline and args.cache_dir is None:
        sub.error("--offline requires --cache-dir")


def _snapshot(args: argparse.Namespace) -> dict[str, Any]:
    return sources.single_snapshot(args.ticker, args.period, offline=args.offline,
                                   prices_csv=args.prices_csv, cache_dir=args.cache_dir)


def _print_bundle(written: list[Path]) -> None:
    for path in written:
        label = "Relatório" if path.name == "report.json" else "Figura"
        print(f"{label}: {path}")


def _raw_report(path: Path) -> dict[str, Any]:
    """The saved JSON object (read after ``read_replay_settings`` validated it)."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(report, dict):  # pragma: no cover - rejected by read_report
        raise ValueError(f"{path} is not a report object.")
    return report


def _typed(provenance: dict[str, Any], name: str) -> bool:
    """Whether ``name`` was set on the command line or kept from the file."""
    return provenance["sources"][name] in ("cli", "file")


def _require(args: argparse.Namespace, sub: argparse.ArgumentParser, names: tuple[str, ...]) -> None:
    missing = [f"--{name.replace('_', '-')}" for name in names if getattr(args, name) is None]
    if missing:
        sub.error(f"missing required options (command line or --config): {', '.join(missing)}")


# ---------------------------------------------------------------- commands

def cmd_simulate(args: argparse.Namespace, sub: argparse.ArgumentParser,
                 provenance: dict[str, Any]) -> None:
    _check_data(args, sub)
    multi = args.assets is not None
    if multi:
        if args.ticker is not None:
            sub.error("--ticker and --assets are mutually exclusive")
        if not args.correlation_from_history:
            sub.error("--assets requires --correlation-from-history: the historical sample "
                      "correlation must be chosen explicitly (no correlation is assumed)")
        if args.prices_csv is not None:
            sub.error("--prices-csv holds one asset; use the network or --offline with --assets")
        if args.variance_reduction != "none" or _typed(provenance, "qmc_scrambles"):
            sub.error("variance reduction is available only for single-asset runs")
        if args.weights is not None and len(args.weights) != len(args.assets):
            sub.error(f"--weights has {len(args.weights)} values for {len(args.assets)} assets")
    else:
        if args.ticker is None:
            sub.error("one of --ticker or --assets is required")
        if args.correlation_from_history or args.weights is not None:
            sub.error("--correlation-from-history and --weights require --assets")
        if args.variance_reduction != "qmc" and _typed(provenance, "qmc_scrambles"):
            sub.error("--qmc-scrambles applies only to --variance-reduction qmc")
        if args.variance_reduction == "antithetic" and args.n_sims % 2:
            sub.error("antithetic sampling requires an even --n-sims")
        if args.variance_reduction == "qmc":
            try:
                qmc_points_per_scramble(args.n_sims, args.qmc_scrambles)
            except ValueError as exc:
                sub.error(str(exc))
    config = SimulationConfig(args.horizon, args.steps, args.n_sims, args.seed, args.confidence)
    destination = _destination(args, "simulate")
    if multi:
        snapshot = sources.multi_snapshot(args.assets, args.period, offline=args.offline,
                                          cache_dir=args.cache_dir)
        report, _, values = run_multi_asset_simulation(snapshot, config, weights=args.weights,
                                                       run_configuration=provenance)
        jobs = output.multi_asset_figure_jobs(report, values)
    else:
        snapshot = _snapshot(args)
        sampling = SamplingConfig(args.variance_reduction, args.qmc_scrambles)
        report, paths = run_simulation(snapshot, config, None, None, schema_version=2,
                                       sampling=sampling, run_configuration=provenance)
        jobs = output.single_asset_figure_jobs(report, paths)
    print(output.simulation_summary(report))
    _print_bundle(output.publish_bundle(destination, jobs, report=report,
                                        show=not args.no_plot))


_HISTORY_WARNING = ("Aviso: --vol-from-history usa a volatilidade histórica do snapshot (medida "
                    "física P) como proxy de sigma; volatilidade histórica não é volatilidade "
                    "implícita (medida risco-neutra Q), então o preço não é consistente com o "
                    "mercado.")


def cmd_price(args: argparse.Namespace, sub: argparse.ArgumentParser,
              provenance: dict[str, Any]) -> None:
    _require(args, sub, ("kind", "strike", "maturity", "rate"))
    if (args.vol is None) == (not args.vol_from_history):
        sub.error("give exactly one of --vol or --vol-from-history")
    data_given = (args.ticker is not None or args.offline or args.prices_csv is not None
                  or args.cache_dir is not None or _typed(provenance, "period"))
    if args.vol is not None:
        if data_given:
            sub.error("price data options apply only to --vol-from-history")
        if args.spot is None:
            sub.error("--vol requires --spot (no price history is read)")
    else:
        _check_data(args, sub)
        if args.ticker is None:
            sub.error("--vol-from-history requires --ticker and a data source "
                      "(network, --offline or --prices-csv)")
    destination = _destination(args, "price")
    snapshot = None
    if args.vol_from_history:
        print(_HISTORY_WARNING)
        snapshot = _snapshot(args)
    report = run_pricing(kind=args.kind, strike=args.strike, maturity=args.maturity,
                         rate=args.rate, dividend_yield=args.dividend_yield, spot=args.spot,
                         sigma=args.vol, snapshot=snapshot, market_price=args.market_price,
                         run_configuration=provenance)
    print(output.pricing_summary(report))
    _print_bundle(output.publish_bundle(destination, [], report=report))


def _rebuild_simulation(settings: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    """Re-run the saved simulation; return the report and its plotted paths."""
    if settings["model"] == "multi_asset_gbm":
        report, _, values = run_multi_asset_simulation(settings["snapshot"], settings["config"],
                                                       weights=settings["weights"])
        return report, values
    kwargs: dict[str, Any] = {}
    if settings["schema_version"] == 2:
        kwargs = {"schema_version": 2, "sampling": settings["sampling"]}
    # Diagnostics (out-of-sample, sensitivity) do not change the paths.
    return run_simulation(settings["snapshot"], settings["config"], None, None, **kwargs)


def cmd_risk(args: argparse.Namespace, sub: argparse.ArgumentParser,
             provenance: dict[str, Any]) -> None:
    if args.plots is not None:
        output.check_new_directory(args.plots, "--plots")
    settings = read_replay_settings(args.source)
    if settings["report_kind"] != "simulation":
        raise ValueError(f"{args.source} is a {settings['report_kind']!r} report; risk reads "
                         "only simulation reports.")
    saved = _raw_report(args.source)
    print(f"Relatório validado por replay offline: {args.source} "
          f"(schema v{settings['schema_version']}, {settings['model']}).")
    print(output.simulation_summary(saved))
    if args.plots is None:
        return
    rebuilt, values = _rebuild_simulation(settings)
    if rebuilt["results"]["risk"] != saved["results"]["risk"]:
        raise ValueError("Re-run paths do not reproduce the saved risk; figures not written.")
    if settings["model"] == "multi_asset_gbm":
        jobs = output.multi_asset_figure_jobs(saved, values)
    else:
        jobs = output.single_asset_figure_jobs(saved, values, include_paths=False,
                                               include_convergence=False)
    _print_bundle(output.publish_bundle(args.plots, jobs))


def cmd_calibrate(args: argparse.Namespace, sub: argparse.ArgumentParser,
                  provenance: dict[str, Any]) -> None:
    _check_data(args, sub)
    _require(args, sub, ("ticker",))
    destination = _destination(args, "calibrate")
    report = run_calibration(_snapshot(args), level=args.level, seed=args.seed,
                             run_configuration=provenance)
    print(output.calibration_summary(report))
    _print_bundle(output.publish_bundle(destination, [], report=report))


def cmd_diagnose(args: argparse.Namespace, sub: argparse.ArgumentParser,
                 provenance: dict[str, Any]) -> None:
    _check_data(args, sub)
    _require(args, sub, ("ticker",))
    destination = _destination(args, "diagnose")
    report = run_diagnostics(_snapshot(args), alpha=args.alpha, holm=args.holm,
                             run_configuration=provenance)
    print(output.diagnostics_summary(report))
    _print_bundle(output.publish_bundle(destination, [], report=report))


def cmd_replay(args: argparse.Namespace, sub: argparse.ArgumentParser,
               provenance: dict[str, Any]) -> None:
    destination = _destination(args, "replay")
    settings = read_replay_settings(args.source)
    saved = _raw_report(args.source)
    pair = (settings["report_kind"], settings["model"])
    saved_configuration = settings["run_configuration"]
    jobs: list[output.FigureJob] = []
    if pair == ("simulation", "single_asset_gbm"):
        arguments = (settings["snapshot"], settings["config"], settings["out_of_sample_config"],
                     settings["sensitivity_config"])
        if settings["schema_version"] == 1:
            report, paths = run_simulation(*arguments)
        else:
            report, paths = run_simulation(*arguments, schema_version=2,
                                           sampling=settings["sampling"],
                                           run_configuration=saved_configuration)
        if "company_analysis" in saved:
            report["company_analysis"] = saved["company_analysis"]
        jobs = output.single_asset_figure_jobs(report, paths)
        summary = output.simulation_summary(report)
    elif pair == ("simulation", "multi_asset_gbm"):
        report, _, values = run_multi_asset_simulation(
            settings["snapshot"], settings["config"], weights=settings["weights"],
            run_configuration=saved_configuration)
        jobs = output.multi_asset_figure_jobs(report, values)
        summary = output.simulation_summary(report)
    elif pair[0] == "pricing":
        report = run_pricing(snapshot=settings["snapshot"], **settings["pricing"],
                             run_configuration=saved_configuration)
        summary = output.pricing_summary(report)
    elif pair[0] == "calibration":
        report = run_calibration(settings["snapshot"], level=settings["level"],
                                 seed=settings["seed"], run_configuration=saved_configuration)
        summary = output.calibration_summary(report)
    elif pair[0] == "diagnostics":
        report = run_diagnostics(settings["snapshot"], alpha=settings["alpha"],
                                 holm=settings["holm"], run_configuration=saved_configuration)
        summary = output.diagnostics_summary(report)
    else:  # pragma: no cover - read_replay_settings rejects other pairs
        raise ValueError(f"Unsupported report {pair}.")
    print(f"Replay offline de {args.source} (schema v{settings['schema_version']}, "
          f"{pair[0]}/{pair[1]}).")
    print(summary)
    _print_bundle(output.publish_bundle(destination, jobs, report=report,
                                        show=bool(jobs) and not args.no_plot))


_COMMANDS = {"simulate": cmd_simulate, "price": cmd_price, "risk": cmd_risk,
             "calibrate": cmd_calibrate, "diagnose": cmd_diagnose, "replay": cmd_replay}


def run(tokens: list[str]) -> None:
    """Entry point of ``main.py <subcommand> ...``."""
    args, sub, provenance = parse(tokens)
    _COMMANDS[args.command](args, sub, provenance)
