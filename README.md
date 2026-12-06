# Monte Carlo Price Simulator

A Python implementation of a Monte Carlo simulator for asset prices, based on **Geometric Brownian Motion (GBM)**. The project estimates model parameters from real historical market data, simulates thousands of possible future price paths, and derives risk metrics such as **Value at Risk (VaR)** and **Conditional Value at Risk (CVaR)** from the simulated outcomes.

This repository is part of my self-directed study path in **quantitative finance**. The goal is to build every component from first principles, understanding the mathematics behind each step instead of relying on black-box libraries.

> **Status:** Under active development. See the [Roadmap](#roadmap) for what is implemented and what is planned.

---

## Table of Contents

- [Motivation](#motivation)
- [Features](#features)
- [Mathematical Background](#mathematical-background)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Pricing](#pricing)
- [Methodology](#methodology)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)
- [Disclaimer](#disclaimer)
- [License](#license)

---

## Motivation

Monte Carlo methods are a cornerstone of quantitative finance. They are used for derivatives pricing, portfolio risk management, scenario analysis, and stress testing. When closed-form solutions do not exist, simulation provides a flexible and general way to approximate the distribution of future outcomes.

This project aims to:

1. Implement a GBM-based price simulator that is correct, vectorized, and reproducible.
2. Calibrate the model with real market data (expected return and volatility).
3. Quantify uncertainty using statistical tools: confidence intervals, percentiles, and tail-risk measures.
4. Serve as a solid foundation for more advanced work: option pricing, correlated multi-asset simulation, and variance reduction techniques.

---

## Features

**Implemented (single asset GBM)**

- Simulation of asset price paths under Geometric Brownian Motion
- Vectorized implementation with NumPy for performance
- Reproducible results through seeded random number generation
- Parameter estimation (annualized drift and volatility) from historical prices
- Historical data download via `yfinance`
- Saved path fan charts and terminal-price histograms, with optional display
- Analytical validation of terminal mean, sample variance and 5%/50%/95% quantiles
- Nested-sample convergence analysis and saved error charts
- Optional chronological historical forecasts with fixed, rolling or expanding calibration and observed VaR coverage
- Analytical sensitivity of expected terminal price, terminal quantiles and VaR to explicit drift and volatility perturbations (10,000 parameter scenarios by default in new CLI runs; 9, 25, 49 or 81 selectable)
- JSON reports containing historical snapshots and offline replay
- Risk metrics: Value at Risk (VaR) and Conditional Value at Risk (CVaR / Expected Shortfall)
- Approximate 95% confidence interval for the simulated terminal-price mean under normal GBM
- An abstract simulator interface and an optional Student t shock scenario through the Python API
- 95% Wilson score intervals for observed VaR violation rates in historical validation
- Experimental one-session volatility forecasting (`python -m forecasting`) comparing historical, EWMA and nonnegative least-squares second moments, separate from the GBM workflow

**Planned**

- European option pricing via Monte Carlo, validated against the Black-Scholes closed-form solution
- Multi-asset simulation with correlated returns (Cholesky decomposition)
- Configuration files

---

## Mathematical Background

### Geometric Brownian Motion

Under GBM, the asset price $S_t$ follows the stochastic differential equation:

$$
dS_t = \mu S_t \, dt + \sigma S_t \, dW_t
$$

where:

| Symbol | Meaning |
|--------|---------|
| $S_t$ | Asset price at time $t$ |
| $\mu$ | Expected annualized return (drift) |
| $\sigma$ | Annualized volatility |
| $W_t$ | Standard Wiener process (Brownian motion) |

Applying Itô's lemma yields the exact solution:

$$
S_t = S_0 \exp\left( \left(\mu - \frac{\sigma^2}{2}\right) t + \sigma W_t \right)
$$

### Discretization

For a time step $\Delta t$, prices are simulated recursively with the exact discretization:

$$
S_{t+\Delta t} = S_t \exp\left( \left(\mu - \frac{\sigma^2}{2}\right) \Delta t + \sigma \sqrt{\Delta t} \, Z \right), \qquad Z \sim \mathcal{N}(0, 1)
$$

Because this is the exact solution of the SDE, it introduces no discretization error, unlike the Euler-Maruyama scheme.

`GbmSimulator` also offers `generate_paths("t_student")` after calibration.
It fits Student t degrees of freedom to daily log returns and standardizes
the sampled shocks to unit variance, requiring `df > 2`. This is a discrete
heavy-tailed log-return scenario: it is not exact continuous-time GBM, and its
distribution depends on the chosen number of steps. The existing CLI and
analytic validation continue to use normal GBM. In the t scenario,
exponentiating t shocks does not yield finite theoretical price moments, so
the normal GBM analytical benchmarks do not apply. A larger simulated VaR is
not guaranteed, nor does this model establish better predictive accuracy.

The Python API uses `np.random.default_rng(seed)` (NumPy's default bit
generator); calls advance the generator state. Identical seeds reproduce a
run within the same NumPy version and sampling shape, but cross-version
identity is not guaranteed. Calibration uses 252 trading days per year,
sample standard deviation (`ddof=1`), and a SciPy t fit of standardized daily
log returns. A constant log-return series has `sigma=0` and no identifiable
t degrees of freedom: normal paths remain deterministic and t paths are
rejected. A fit with `df <= 2` is retained for inspection but rejected for
t generation because unit-variance scaling is undefined. The t fit estimates
location and scale only as nuisance parameters; simulated shocks are centered
at zero and use sample-moment `mu` and `sigma`.

The full `float64` output occupies `8 × (steps + 1) × n_sims` bytes.
`GbmSimulator` rejects requests above a 256 MiB estimated array budget before
allocation. Normal generation writes shocks into the output; t generation
temporarily needs another `8 × steps × n_sims` bytes for NumPy's t sample.
This estimate excludes small library overhead and caller-held arrays.

### Parameter Estimation

Given a series of historical prices, daily log returns are computed as:

$$
r_t = \ln\left(\frac{S_t}{S_{t-1}}\right)
$$

With 252 trading days per year, the annualized parameters are estimated as:

$$
\hat{\sigma} = \sqrt{252} \cdot \text{std}(r_t), \qquad \hat{\mu} = 252 \cdot \text{mean}(r_t) + \frac{\hat{\sigma}^2}{2}
$$

### Monte Carlo Estimation and Error

For $N$ independent simulations of a quantity $X$ with finite variance,
its expected value is estimated by the sample mean $\bar{X}$. The standard
error shrinks at a rate of $1/\sqrt{N}$:

$$
\text{SE} = \frac{s}{\sqrt{N}}
$$

where $s$ is the sample standard deviation. This applies to terminal prices
under normal GBM. Terminal prices in the Student t shock scenario do not have
finite theoretical variance, so this standard error and the normal GBM
convergence reference do not apply there.

### Risk Metrics

- **Value at Risk (VaR)** at confidence level $\alpha$: the loss threshold that is not exceeded with probability $\alpha$ over the chosen horizon, estimated as the corresponding percentile of the simulated loss distribution.
- **Conditional Value at Risk (CVaR)**: the mean simulated loss greater than or equal to the VaR threshold, including all ties at VaR.

---

## Project Structure

```
monte-carlo-gbm/
├── README.md
├── pyproject.toml
├── main.py                  # CLI: flat flags (v1) and subcommands (v2)
├── src/
│   ├── simulation/          # GBM paths, plots and JSON reports
│   ├── calibration/         # Historical prices, estimates, parameter uncertainty, providers, snapshot cache
│   ├── risk/                # Terminal loss statistics
│   ├── validation/          # Analytical benchmarks, convergence, backtests, sensitivity, GBM diagnostics
│   ├── pricing/             # Black-Scholes-Merton prices, Greeks and implied volatility (risk-neutral)
│   ├── gbm_cli/             # Subcommands, --config, data sources and report publishing
│   └── forecasting/         # Experimental volatility forecasting (python -m forecasting)
├── tests/                   # Offline tests, including test_gbm.py and test_statistics.py
├── notebooks/research.ipynb # Empty research workspace
├── research/report.md       # Research questions; no experimental results
├── research/notes/          # Dated execution and design notes
└── figures/                 # Existing synthetic example charts and future figures
```

A run named by `--report reports/simulation.json` writes four files under
`reports/simulation/`: `report.json`, `convergence.png`, `paths.png`, and
`final-distribution.png`. The `reports/` directory is ignored by Git.

---

## Getting Started

### Prerequisites

- Python 3.10 or newer
- `pip` and `venv`

### Installation

```bash
# Clone the repository
git clone https://github.com/s2ddv/monte-carlo-gbm.git
cd monte-carlo-gbm

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -e .
```

---

## Usage

Run the application and enter the stock you want to analyze when prompted:

```bash
python main.py
```

For example, enter `AAPL`, `MSFT`, `PETR4.SA` or `VALE3.SA`. Input is trimmed
and uppercased; Brazilian shorthand such as `PETR4` becomes `PETR4.SA`.
For other exchanges, supply the Yahoo Finance suffix explicitly (e.g. `SAP.DE`).
Blank input or multiple symbols prompt again. There is no default stock.

To run without opening a chart, or to choose simulation parameters:

```bash
python main.py --ticker PETR4.SA --period 3y --horizon 1 --steps 252 --n-sims 1000 --confidence 0.95 --no-plot
```

Use `python main.py --help` for all options. A new simulation downloads historical
prices and company fundamentals and requires network access. `--ticker` skips
the prompt, including for scripts and CI. If stdin ends before a ticker is
provided, the CLI explains how to use `--ticker` and exits. `--no-plot` suppresses
interactive windows; it still saves the JSON report and all three PNG figures.
Without `--report`, the first run uses `reports/simulation/`; if that name is
occupied, a new name such as `reports/simulation-20261117T120000000000Z/` is
chosen automatically. Running `main.py` repeatedly in PyCharm is supported.
The report name selects a sibling run directory (the `.json` suffix is removed).
An explicitly supplied `--report` still fails if its JSON path or run directory
already exists and asks for another name. It never replaces an existing run. Files are
prepared in a temporary sibling directory; a figure or JSON write failure
removes that directory and leaves no apparently complete report.

New runs calculate and save **10,000 parameter scenarios**: 100 annual drift
levels crossed with 100 volatility levels. The console summarizes the first,
baseline and last rows; all rows are in the JSON report. Select a smaller grid
or disable it:

```bash
python main.py --ticker PETR4.SA --scenario-levels 5 --no-plot  # 25 scenarios
python main.py --ticker PETR4.SA --no-calibration-sensitivity --no-plot
```

These are analytic sensitivity scenarios, separate from `--n-sims` (the number
of Monte Carlo paths, still 1,000 by default). They increase JSON size and
calculation time without multiplying path memory. If a perturbation is zero or
fitted volatility is zero, some parameter pairs coincide despite 10,000 rows.

### Price charts

The three saved figures use a dark financial-terminal-inspired palette with
distinct colors for price paths, distribution references and convergence
metrics. The color choices change only the presentation, not the simulation,
reported numbers or risk definitions.

`plot_paths` displays up to 300 evenly spaced simulated paths by default,
including the initial row. Thin lines are colored by terminal price, and the
white line is the pointwise median of the displayed paths, not a historical
price series. Its horizontal axis is the simulation step, since the path
matrix does not contain the horizon. `plot_final_distribution` uses every
terminal price and marks the initial price, mean and optional price at VaR
(`s0 - var`).
Both functions return a Matplotlib figure, accept an optional title and save
path, and leave display and closing to the caller.

These examples use synthetic parameters, not downloaded market data:
`s0=100`, `mu=0.08`, `sigma=0.20`, one year, 252 steps, 10,000 simulations,
seed 42 and 95% VaR confidence. Reproduce them offline from the repository root:

```bash
PYTHONPATH=src MPLBACKEND=Agg python - <<'PY'
import matplotlib.pyplot as plt
from simulation.gbm import simulate_gbm
from simulation.plotting import plot_final_distribution, plot_paths
from risk.statistics import risk_summary

paths = simulate_gbm(100, 0.08, 0.20, 1, 252, 10_000, seed=42)
risk = risk_summary(paths, confidence=0.95)
fan = plot_paths(paths, title="Synthetic GBM: 300 of 10,000 paths",
                 save_path="figures/example-paths.png")
histogram = plot_final_distribution(
    paths, var=risk["var"], title="Synthetic GBM: final prices (95% VaR)",
    save_path="figures/example-final-distribution.png",
)
plt.close(fan)
plt.close(histogram)
PY
```

![Synthetic GBM path fan chart](figures/example-paths.png)

![Synthetic GBM final price distribution](figures/example-final-distribution.png)

### Company analysis

Before the GBM simulation, a Portuguese terminal summary displays 30 indicators:

| Area | Indicators |
| --- | --- |
| Market and valuation | Quote, market capitalization, enterprise value (EV), trailing and forward P/E (P/L), P/B (P/VP), P/S, EV/revenue, EV/EBITDA |
| Results and growth | Revenue, net income attributable to common shareholders, EBITDA, quarterly year-over-year revenue and earnings growth |
| Profitability | Gross, operating and net margins; ROE and ROA |
| Cash and financial position | Operating and free cash flow, total cash and debt, current and quick ratios |
| Dividends and market risk | Trailing annual dividend yield, payout ratio, beta, 52-week low and high |

The source is [Yahoo Finance through `yfinance.Ticker.get_info`](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_info.html).
The summary includes the company name, sector, industry, retrieval time in UTC,
quote time and most recent quarter end when supplied. Trading and financial
statement currencies are shown separately; amounts are unabridged, with comma
thousands separators and decimal points. Missing currencies are explicitly
unknown. TTM means trailing twelve months; forward P/E is a provider estimate,
and growth compares a quarter with the same quarter of the previous year.
The provider may use different reference dates across fields; a retrieval
timestamp does not imply that every metric was updated at that time.

These are common equity-analysis categories, including the price and enterprise
multiples discussed by [CFA Institute](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/market-based-valuation-price-enterprise-value-multiples).
Compare companies within their sector and inspect their financial statements;
there is no universal “Wall Street” threshold that makes a stock cheap or good.
Market cap and EV are market valuations, not a calculated intrinsic fair value.
This feature does not perform DCF, comparable-company selection or issue a
buy/sell recommendation. The existing GBM output remains a separate price-risk
simulation and does not use these fundamentals to estimate fair value.

Missing, nonfinite or inapplicable data appears as `N/D` (`null` in JSON), never
as a fabricated zero. Actual zero and negative cash flow/margins are preserved.
P/E, P/B and EV/EBITDA are suppressed when the provider reports a nonpositive
denominator or multiple. Percent fields use the provider's fractional units;
dividend yield specifically uses `trailingAnnualDividendYield`. Ratios are
provider-reported, with no local FX conversion or recomputation from potentially
incompatible currencies. Non-equity instruments receive a warning because
company metrics may not apply. A fundamentals-provider failure is shown explicitly
and the price simulation can still run; missing price history stops it with an
actionable error.

### Historical validation and calibration sensitivity

The optional historical diagnostic scores complete, disjoint horizons of
`--evaluation-horizon-days` observed trading intervals. The first forecast
starts at the last of `--calibration-observations` initial closes. The default
`fixed` mode fits those initial closes once, preserving earlier reports.
`rolling` fits the most recent N closes available at each recalibration origin;
`expanding` fits every close from the start through that origin. Recalibration
occurs every `--recalibration-frequency` forecast origins; between fits, the
latest parameters are reused. No fit can see a close after its origin. The
final incomplete horizon is excluded. Each moving or expanding forecast records
origin and target dates, fitted parameters and calibration dates; fixed-mode
parameters and dates remain in the top-level calibration record for legacy
report compatibility. Reported bias, MAE, RMSE and
strict VaR violation rate describe the scored historical sample. The nominal
violation rate is `1 - alpha`; a small number of forecasts gives a noisy
comparison. Disjoint targets do not guarantee independent market outcomes or
prove GBM is calibrated.

```bash
python main.py --ticker AAPL --period 5y --out-of-sample \
  --calibration-observations 252 --calibration-mode rolling \
  --recalibration-frequency 2 --evaluation-horizon-days 5 \
  --calibration-sensitivity --mu-delta 0.02 \
  --sigma-relative-delta 0.2 --no-plot --report reports/aapl-research.json
```

Sensitivity evaluates the exact GBM terminal formulas on a parameter grid.
The CLI defaults to 100 levels (10,000 pairs); 100 levels retain the exact
baseline and both endpoints with slightly different spacing on each side.
With five levels, annual drift shifts are
`-delta, -delta/2, 0, +delta/2, +delta` crossed with volatility multipliers
`1-relative_delta, 1-relative_delta/2, 1, 1+relative_delta/2, 1+relative_delta`.
`--scenario-levels 3|5|7|9|100` selects 9, 25, 49, 81 or 10,000 combinations.
Odd grids are uniformly spaced over the same endpoints and include the
calibrated baseline.
The Python API keeps its legacy default of three levels; use
`calibration_sensitivity(..., scenario_levels=5)` to expand it.
The defaults are 0.02 annual drift
(two percentage points) and 0.2 relative volatility (20%). For horizon T in
years, expected price is `S0 exp(mu T)`, price quantile p is
`S0 exp((mu - sigma²/2)T + sigma sqrt(T) Phi^-1(p))`, and loss VaR at
confidence alpha is `S0 - price_quantile(1-alpha)`. Output ranges are the
minimum and maximum over these *chosen scenarios*, conditional on the GBM
model. They are not estimated confidence intervals or guaranteed prediction
bounds. They do not include historical parameter sampling uncertainty,
Monte Carlo error, model error or future regime changes. Terminal price
percentiles describe outcomes under one parameter pair; the separate
confidence interval of the simulated mean describes sampling error of a
Monte Carlo estimator with fixed parameters. The analytic sensitivity uses
no random draws. Denser grids can retain the same extrema; more rows do not
establish better predictions. Zero spreads or zero calibrated volatility can
produce duplicate rows. The console table includes mean, P5/P50/P95 prices and
loss VaR, in the asset's currency, with the baseline marked by `*`.
Replay preserves the saved settings and prices offline, including legacy grids
and reports without sensitivity. To add/recompute scenarios during replay, use
`--calibration-sensitivity --scenario-levels 5`; to omit them from the new
output, use `--no-calibration-sensitivity`. Input report integrity is checked
before any requested diagnostic changes.

### GBM diagnostics (model error)

`validation.diagnostics.gbm_diagnostics(returns, lags=(5, 10, 20), arch_lags=5,
alpha=0.05, holm=False)` tests whether daily log returns are consistent with
the i.i.d. normal GBM. It reports the statistic, p-value, degrees of freedom
and null hypothesis for each test:

- Jarque-Bera and Anderson-Darling normality (D'Agostino-Stephens p-value;
  `pvalue_bound: "upper"` beyond the tabulated range);
- Ljung-Box on `r` and on `eps^2 = (r - mean r)^2` at lags 5/10/20;
- Engle's ARCH-LM;
- skewness and excess kurtosis with exact standard errors under normality.

```python
from calibration.estimation import log_returns
from validation.diagnostics import gbm_diagnostics

report = gbm_diagnostics(log_returns(prices), holm=True)
report["heteroskedasticity"]["arch_lm"]["pvalue"]
report["multiple_testing"]["warning"]   # p-values are not corrected by default
```

These diagnostics measure **model error**. They are not Monte Carlo error and
not calibration uncertainty, and failing to reject does not validate the
model, because short samples have low power. Degenerate inputs raise
`ValueError`: constant returns, `n < 8`, lags `>= n`, or memory above the
budget. Undefined squared-return tests return `null` with a note.

### Calibration uncertainty of `mu` and `sigma`

`calibration.uncertainty` quantifies the sampling error of the historical
estimates:

- `drift_standard_error`: `SE(mu)`. The annual drift has a standard error
  of about `sigma/sqrt(years)`, so three years of data at 30% volatility
  give about ±17 percentage points.
- `sigma_chi2_interval`: exact chi-square interval for `sigma`, valid only
  for i.i.d. normal returns.
- `sigma_block_bootstrap_interval`: moving-block bootstrap, which reuses
  `forecasting.uncertainty.block_indices`.
- `propagate_parameter_uncertainty`: draws `(mu, sigma)` from the sampling
  distribution, parametric or by block bootstrap, and maps each draw to the
  analytic GBM mean, quantiles and VaR (`interval_kind:
  "calibration_uncertainty"`).
- `uncertainty_decomposition`: keeps three labeled sections separate:
  - `monte_carlo_error`: the E1 `risk_intervals`
    (`interval_kind: "monte_carlo_estimator"`);
  - `calibration_uncertainty`;
  - `model_error`: the diagnostics above.

```python
from calibration.uncertainty import returns_from_prices, uncertainty_decomposition

decomposition = uncertainty_decomposition(returns_from_prices(prices), s0=100.0,
                                          horizon=1.0, alpha=0.95, seed=42)
```

The bands are frequentist sampling distributions of the estimators under the
model. They are not predictive intervals or guaranteed price ranges, and they
exclude model and Monte Carlo error.

Measured 95% coverage of the `sigma` intervals (fixed seeds, `n = 750`):

| Data | Chi-square | Block bootstrap |
| --- | --- | --- |
| i.i.d. normal | ≈ 0.96 | ≈ 0.95 |
| GARCH(1,1), α = 0.10, β = 0.85 | 0.40–0.49 | 0.59–0.79, depending on block length |

Under volatility clustering the block bootstrap remains well below nominal,
but it is far better than the chi-square interval. These functions are
library only; they are not yet in the CLI or JSON report (planned for E9).

### Offline data, local CSV and snapshot cache

New runs can store and reuse their price snapshots, keyed by
`(ticker, period, retrieved_at)` and verified by SHA-256, in the same format
as `historical_data`:

```bash
# Online run that also stores its snapshot (entries are never overwritten)
python main.py --ticker AAPL --period 3y --cache-dir data-cache --no-plot
# Later, without network: latest cached snapshot for AAPL/3y
python main.py --ticker AAPL --period 3y --offline --cache-dir data-cache --no-plot
# Local CSV with ISO dates and adjusted daily closes (columns: date, close)
python main.py --ticker MYASSET --prices-csv prices.csv --cache-dir data-cache --no-plot
python main.py --ticker MYASSET --period full_file --offline --cache-dir data-cache --no-plot
```

- `--offline` requires `--cache-dir`. It fails with a clear error when no
  matching entry exists and never falls back to the network; the error lists
  other cached periods for the ticker.
- `--offline` and `--prices-csv` skip company fundamentals, which need the
  network.
- CSV data ignores `--period` and is recorded as `requested_period:
  "full_file"`. Dates must be ISO, daily and timezone-naive.
- `--offline` and `--prices-csv` are mutually exclusive, and `--replay`
  rejects all three flags.
- In Python, use `calibration.providers.PriceProvider` (`YFinanceProvider`,
  `CsvPriceProvider`) and `calibration.cache.SnapshotCache`.

The cache is **not point-in-time**. `retrieved_at` is the download time, and
adjusted closes may later be revised for dividends and splits. The SHA-256
covers the observations: it detects accidental corruption, not deliberate
tampering. `yfinance` must still be installed to import the CLI.

### Reproducible reports

```bash
python main.py --ticker PETR4.SA --period 3y --horizon 1 --steps 252 --n-sims 10000 --seed 42 --no-plot --report reports/petr4.json
python main.py --replay reports/petr4/report.json --no-plot --report reports/petr4-replay.json
```

The first command writes `reports/petr4/report.json` and three PNG files in
`reports/petr4/`. The second uses the saved historical observations
and simulation configuration, without downloading data. In replay mode, ticker,
period, horizon, steps, simulations, confidence and seed come from the report;
any corresponding CLI flags are ignored. Use a different output path to retain
the original report.

Price history comes from `yfinance.download` with `auto_adjust=True` and the
single ticker's daily `Close` series. The provider response must have unique,
ordered dates and at least three positive finite prices. Missing or ambiguous
columns, invalid dates and invalid prices stop the run with a descriptive error.
The snapshot records `source: yfinance`, `price_field: adjusted_close`, daily
interval and the exact observations; replay uses these saved prices offline.

The JSON records:

- Ticker, requested historical period, source, daily adjusted-close convention,
  retrieval timestamp (with timezone), first/last observation dates and count.
- Every historical close and its date, plus a SHA-256 checksum of that snapshot.
- Last observed price, estimated annual drift and volatility, 252 trading days
  per year and the standard-deviation convention used in calibration.
- Horizon in years, steps, simulation count, seed and risk confidence level.
- Simulated and theoretical mean, variance and quantiles, with absolute and
  relative errors, risk metrics and every convergence checkpoint.
- An approximate 95% confidence interval for the Monte Carlo mean of terminal
  prices, in the asset's price currency.
- Python and relevant package versions, RNG and numerical conventions.
- `company_analysis`: company identity, source URL, retrieval/reference dates,
  currencies, each metric's provider field, value, period and availability reason.

Replay restores the saved company analysis without prompting or accessing the
provider. Its original retrieval time remains visible; these are historical
snapshots, not refreshed quotes. Older reports without `company_analysis`
continue to replay and explicitly state that no fundamentals were saved.

Replay checks the historical snapshot, then recalibrates and reruns the saved
GBM configuration and seed. Every saved calculated value (parameters, risk,
terminal comparison, convergence and any historical diagnostic) must agree
with that run; otherwise replay raises a descriptive error before writing a
new report. Company metadata and recorded package versions remain historical
metadata. Older reports without newer diagnostic fields remain readable. This
consistency check does not authenticate the provider or report author.

The snapshot preserves the inputs even when the provider revises adjusted
prices. Replay recalibrates parameters and recomputes results from those inputs.
Identical numerical results require the same code and numerical environment;
a seed alone does not guarantee equality across NumPy versions. The report
records versions but does not install or pin them. The checksum detects changes
to the stored observations; it does not authenticate the provider.

### CLI subcommands

Without a subcommand, `main.py` behaves exactly as before. That covers the
flat flags, `--replay`, `--next-session` and `--offline`/`--prices-csv`/`--cache-dir`,
and the flat mode keeps writing schema v1. If the first argument is a
subcommand, the run writes a schema v2 report:

```bash
python main.py simulate --ticker PETR4.SA --variance-reduction antithetic --n-sims 10000 --report reports/petr4-anti.json
python main.py simulate --assets PETR4.SA,VALE3.SA --correlation-from-history --weights 0.6,0.4 --report reports/pair.json
python main.py price --kind call --strike 40 --maturity 0.5 --rate 0.10 --vol 0.35 --spot 38 --report reports/call.json
python main.py price --kind put --strike 40 --maturity 0.5 --rate 0.10 --vol-from-history --ticker PETR4.SA --report reports/put.json
python main.py calibrate --ticker PETR4.SA --report reports/calib.json
python main.py diagnose --ticker PETR4.SA --holm --report reports/diag.json
python main.py risk reports/petr4-anti/report.json --plots reports/petr4-anti-plots
python main.py replay reports/pair/report.json --report reports/pair-replay.json --no-plot
```

- `simulate`
  - `--model gbm` is the only model with a replayable v2 builder. Merton,
    Kou, Heston and GARCH-t have reviewed simulators but no report builder yet.
  - `--variance-reduction none|antithetic|qmc`. The control variate is an
    estimator, not a sampling mode.
  - `--assets` requires `--correlation-from-history`; no correlation is
    assumed implicitly. Weights are initial portfolio weights (equal by
    default), the portfolio is buy-and-hold with initial value 1.0, and all
    assets are treated as being in the same currency.
- `price`
  - Black-Scholes analytic price, Greeks and, with `--market-price`, the
    implied volatility. This is the risk-neutral measure: drift `r - q`.
  - Give exactly one of `--vol` or `--vol-from-history`. The second prints a
    warning: historical volatility is a proxy, not implied volatility.
  - The historical `mu` is never used. The report records `measure`, `r`,
    `q` and `sigma_source`.
- `risk REPORT`: replays a saved simulation report offline and prints risk,
  estimator CIs and CVaR contributions. `--plots DIR` (a new directory) saves
  the loss histogram, the fan chart and, for portfolios, the correlation
  heatmap.
- `calibrate` and `diagnose`: GBM parameter uncertainty (E7.2) and adequacy
  tests (E7.1) as replayable reports.
- `replay REPORT`: reruns any supported v1/v2 report offline with its saved
  settings and publishes it to a new destination.

Every subcommand accepts `--config run.toml`, with one table per subcommand
and keys named after the options (`n_sims`, `variance_reduction`, …). The
file needs `tomllib` (Python 3.11+); on Python 3.10 it is rejected with a
clear error.

Precedence is CLI > file > default:

- Flags can be turned off from the CLI (`--no-holm`, `--plot`, …).
- File values can be removed (`--no-weights`, `--no-spot`, …).
- A CLI choice on one side of an exclusive group discards the file's other
  side, recorded as `overridden_by_cli`.

The report's `run_configuration` records the config file, its SHA-256 and the
source of every option.

A flat `--replay` of a v2 single-asset simulation reruns it with the same
sampling and writes v2. Other v2 report kinds must use `main.py replay`.

### Report schema v2

Subcommands write schema v2 reports. The flat mode writes v1, unchanged byte
for byte. v2 is described by [`docs/report-schema-v2.json`](docs/report-schema-v2.json),
with one schema branch per `(report_kind, model)` pair:

- simulation, single-asset GBM;
- simulation, multi-asset GBM;
- pricing, Black-Scholes analytic;
- calibration;
- diagnostics.

From Python:

```python
from simulation.report import (SamplingConfig, SimulationConfig, run_simulation,
                               write_report, read_report, read_replay_settings)

report, paths = run_simulation(snapshot, SimulationConfig(n_sims=4096),
                               schema_version=2,
                               sampling=SamplingConfig("antithetic"))
write_report(report, "reports/v2-antithetic/report.json")
read_report("reports/v2-antithetic/report.json")   # offline replay check
```

v2 adds:

- `measure: "physical"`: historical drift, not risk-neutral.
- `model_parameters` per model, with units: `mu` in year^-1, `sigma` in year^-1/2.
- `sampling`: `variance_reduction` (`none`, `antithetic` or `qmc`), RNG
  convention, `qmc_scrambles`, `discretization`, `exact_on_grid` and `iid`.
- `results.terminal_mean_estimator`: estimate and standard error for the
  sampling actually used.
- `convergence_estimator`: nested prefixes compared at equal cost (`n_evaluations`).

JSON nulls follow fixed rules:

- An infinite diagnostic ratio, such as the antithetic VRF at
  `sigma*sqrt(T) = 0`, is stored as `null` with a note.
- `results.risk_intervals` (with `units` and `parameter_scope`) and the v1
  `convergence` block appear only for i.i.d. sampling (`none`). For other
  sampling modes the report says why they are omitted.

Reading and replay:

- `read_report` reads and replays both v1 and v2, and rejects unknown
  top-level keys or a non-integer `schema_version`.
- `read_replay` refuses v2 reports that use variance reduction; use
  `read_replay_settings` instead.

Limitations:

- Simulation builders exist only for single-asset and multi-asset GBM. Other
  model names in the schema are reserved for later integration.

### Report plots (library)

`src/simulation/report_plots.py` adds four dark-style Matplotlib figures, which
`simulate`, `replay` and `risk --plots` save:

- `plot_fan_chart`: simulated price percentiles 5/25/50/75/95 over time. These
  are distribution percentiles, not confidence intervals.
- `plot_loss_histogram`: losses `s0 - S_T`, with the VaR and CVaR estimates
  and their Monte Carlo estimator CIs shaded.
- `plot_variance_reduction_convergence`: `none`/`antithetic`/`control`/`qmc`
  estimates versus `n_evaluations`, with ±2·SE bands.
- `plot_correlation_heatmap`: a correlation matrix with fixed scale [-1, 1].

### Terminal-only Python API

`simulation.gbm.simulate_terminal_batched(s0, mu, sigma, horizon, n_sims,
seed=42, batch_size=10_000, max_working_bytes=268_435_456)` returns a
one-dimensional float64 array of normal-GBM final prices using exact terminal
sampling and batches. Its explicit memory cap covers the returned array and
working samples, excluding Python and library overhead. The existing full-path
matrix `(steps + 1, n_sims)` remains unchanged. The terminal API has a
different random draw shape, so equal seeds do not imply element-wise equality
with full paths. Cross-version equality is not guaranteed.

### Variance reduction (opt-in)

All techniques are opt-in; the default `variance_reduction="none"` is
bit-identical to the previous sampler, and the path contract
`(steps + 1, n_sims)` with row 0 equal to `s0` is unchanged.

- **Antithetic variates:** `GbmSimulator(...).generate_paths(variance_reduction="antithetic")`
  (or `generate_terminal`) uses `[Z, -Z]`; `n_sims` must be even and columns are
  ordered `[originals..., mirrors...]`. Use `antithetic_mean` (the pair is the
  statistical unit). Theoretical VRF of the terminal mean: `1/(1 - exp(-sigma² T))`.
- **Control variate:** `control_variate_mean(values, control, control_mean)` with
  `X = S_T` and `E[X] = S0 exp(mu T)` (`gbm_terminal_control_mean`); beta from the
  same sample (O(1/N) bias), an independent pilot prefix or a fixed value. Reports
  `beta`, `rho2` and the achieved VRF.
- **Randomized QMC:** `variance_reduction="qmc"` with `qmc_scrambles=R` (default 16)
  uses scrambled Sobol points (`scipy.stats.qmc`), a Brownian-bridge construction for
  paths, and `n_sims = R·N` with `N` a power of two. Use `qmc_mean`: the standard
  error comes from the `R` independent scrambles.
- `validation.statistics.convergence_with_estimator` compares estimators at equal
  cost (`n_evaluations`), with pair prefixes for antithetic samples and
  power-of-two prefixes for QMC.

The i.i.d. risk intervals (Wilson, order-statistic VaR, CVaR bootstrap) are not
valid for antithetic or QMC samples; reports keep using plain Monte Carlo. See the
module docstring for when each technique does not help (even payoffs for
antithetics, low correlation with `S_T` for controls, discontinuous or
high-effective-dimension integrands for QMC) and the research note
`research/notes/2026-11-23-e2-reducao-variancia.md` for measured gains.

### Analytical validation and convergence

For fixed calibrated parameters, the terminal law is
`log(S_T) ~ Normal(log(S_0) + (mu - sigma²/2) T, sigma² T)`. Thus:

- Mean: `S_0 exp(mu T)`.
- Variance: `S_0² exp(2 mu T) expm1(sigma² T)`.
- Quantile at probability `p`: `S_0 exp((mu - sigma²/2) T + sigma sqrt(T) Phi⁻¹(p))`.

These are the [lognormal formulas documented by NIST](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3669.htm),
parameterized for GBM. `mu` is the price drift, not the mean log return.
`expm1` improves precision for small volatility. The zero-volatility case is a
point mass and is handled directly. Empirical variance uses `ddof=1` (unbiased);
quantiles use NumPy's linear interpolation at 5%, 50% and 95%. Quantiles describe
the terminal distribution, not confidence intervals for an estimator.

The report's `terminal_mean_confidence_interval` estimates Monte Carlo sampling
uncertainty for the mean price under **normal GBM with fixed calibrated
parameters**. It uses `sample mean ± z(0.975) × sample standard deviation / √N`,
the normal approximation justified by the central limit theorem for independent
terminal prices with finite GBM variance. The level is 95%, and both bounds
have the asset's price-currency unit. At `N=1`, both bounds are JSON `null`
because the sample standard deviation cannot be estimated. This interval is
for the **mean estimator**; the reported 5%/50%/95% price quantiles describe
individual simulated prices. Neither includes historical calibration
uncertainty or model error. For small samples or strongly skewed terminal
prices, the normal approximation may have poor coverage.

Absolute error is `abs(estimate - theory)`; relative error divides that by
`abs(theory)`. Undefined values are JSON `null`: sample variance at `N=1`, and
relative error when the theoretical reference is zero. A single simulation is
supported but cannot demonstrate convergence.

Up to 12 geometrically spaced checkpoints reuse increasing prefixes of the
**same terminal sample**, always including the full sample. The three-panel PNG
shows absolute errors for mean, variance and quantiles. Its mean panel also
shows `sqrt(Var(S_T)/N)`, the exact standard error (and RMSE) of the sample mean
under fixed GBM parameters. This reference decays as `N^(-1/2)`; one observed
error curve need not decrease monotonically. Checkpoints are correlated because
the samples are nested; they are not independent replications or an empirical
RMSE study. The plot uses a logarithmic N axis and linear error axes so zero
errors remain visible. Variance errors have squared-price units.

The simulator uses exact GBM increments, so this measures Monte Carlo sampling
error, not time-discretization error. Calibration uncertainty and model mismatch
are not included. Holding the seed fixed while changing the array shape
(`steps` or `n_sims`) changes which random draws belong to each path; separate
runs should not be interpreted as nested samples.

### Chronological historical validation

Enable this separate diagnostic explicitly:

```bash
python main.py --ticker PETR4.SA --period 3y --out-of-sample --calibration-observations 504 --evaluation-horizon-days 21 --evaluation-confidence 0.95 --no-plot --report reports/petr4-oos.json
python main.py --replay reports/petr4-oos/report.json --no-plot --report reports/petr4-oos-replay.json
```

The first `n` adjusted closes calibrate `mu` and `sigma` **once** using 252 trading
observations per year and the sample standard deviation of daily log returns
(`ddof=1`). At least three calibration closes and one complete evaluation horizon
are required. The first forecast begins at close `n-1`; later origins are
`n-1+k*h`, each targeting a close `h` observations later. Thus scored intervals
do not overlap. Remaining observations shorter than `h` are counted but not
scored. An origin may use its own known price; no later price enters calibration.

For each origin price `S`, horizon `T=h/252` years, and confidence `alpha`, the
GBM predicts mean `S exp(mu*T)`, median `S exp((mu-sigma²/2)*T)`, and lower
quantile `Q = S exp((mu-sigma²/2)*T + sigma*sqrt(T)*Phi⁻¹(1-alpha))`.
Predicted `VaR_alpha = S-Q`; realized loss is `S-S_realized`. A violation occurs
only when realized loss is **strictly greater** than VaR, equivalently
`S_realized < Q`. The observed violation count and rate are shown beside the
nominal reference `1-alpha`; these describe historical observed coverage, not
future predictive validity or proof of risk calibration. The number of complete
forecasts and a 95% Wilson score interval quantify uncertainty in the observed
violation rate. This binomial interval assumes comparable, approximately
independent violations; small samples can give wide, unstable bounds. Its level
is separate from the VaR confidence `alpha` and nominal rate `1-alpha`. It
excludes GBM parameter uncertainty, regime changes and model error.

The point forecast is the predicted mean. Each error is `S_realized-S_predicted`.
Mean bias is the average signed error, MAE averages absolute errors, and RMSE is
the square root of the average squared error. `mae_percent` averages
`100*abs(error)/S_origin`. Prices, errors and VaR use the asset's price currency;
`mae_percent` is a percentage. `mu` has units year⁻¹ and `sigma` year⁻¹ᐟ².

The report saves each forecast, metrics, warnings for fewer than 30 complete
windows, the calibration dates and daily-return statistics, and source, dates
and SHA-256 of the historical snapshot. Replay recalculates the diagnostic
offline from that snapshot; its checksum detects saved-data changes but cannot
authenticate the provider. With zero volatility the predicted law is a point
mass: strict model violation probability is zero, although `1-alpha` remains
the displayed nominal reference. Historical drift and volatility are estimated
with uncertainty; regimes can change. This diagnostic uses analytical forecasts,
so it does not mix forecast error with Monte Carlo sampling error. It does not
estimate parameter uncertainty or model error.

### Experimental volatility forecasting (separate from GBM)

`src/forecasting/` compares trailing historical second moments, causal EWMA,
and SciPy nonnegative least squares with a nonnegative intercept and slopes.
The features are trailing means of squared daily log returns over 1, 5 and
22 sessions; the target is the next session's squared log return. This
experiment assumes zero conditional daily log-return mean: its second moment
approximates variance. It differs from GBM calibration's centered sample
standard deviation (`ddof=1`); GBM calibration and default CLI are unchanged.

Run from the repository root using a saved GBM report or a standalone snapshot:

```powershell
$env:PYTHONPATH = 'src'
$env:MPLBACKEND = 'Agg'
.venv\Scripts\python.exe -m forecasting --snapshot reports/petr4/report.json --report reports/volatility.json
.venv\Scripts\python.exe -m forecasting --replay reports/volatility/report.json --report reports/volatility-replay.json
```

On POSIX use `PYTHONPATH=src MPLBACKEND=Agg .venv/bin/python -m forecasting ...`.
Both commands are offline. `--ticker AAPL --period 5y` instead of `--snapshot`
explicitly downloads adjusted daily closes. No company data or GBM paths are
needed. Output is a new bundle containing `report.json` and `volatility.png`;
publication is staged and refuses existing destinations. The graph shows final
test annualized forecasts and `sqrt(252)*abs(realized log return)`, a noisy
realized proxy, not an observed latent volatility.

Optional `--config config.json` accepts, for example:

```json
{"train_size":126,"validation_size":63,"refit_frequency":22,
 "historical_windows":[5,22,63],"ewma_factors":[0.90,0.94,0.97],"alpha":0.95}
```

These are also the defaults. Sizes count supervised examples after the common
lookback (the largest feature/historical window). At least
`lookback + train_size + validation_size + 2` closes are required, leaving at
least one final test forecast. Periods are chronological; every model uses the
same origins and next-session targets. Select each baseline's parameter by
minimum validation MSE, breaking ties by grid order; final test data never
select configurations. Selected validation scores are retrospective and must
not be interpreted as untouched test performance. EWMA starts at the first
squared return and updates through each origin close. ML uses an expanding
sample and refits at each period's first origin and every configured number
of origins thereafter, admitting only already observed targets. Final test
evaluation is sequential: realized test observations may enter later fits,
while all configurations remain frozen. No claim of ML superiority is made.

Reports separate validation and final test, recording individual predictions,
candidate scores, periods, fit coefficients, last known training target dates,
snapshot checksum, configuration, numerical versions and units. Results use
local session dates without timezone; the original snapshot retains its ISO
timestamps and offsets, including daylight-saving transitions. Replay checks
the snapshot and recomputed results; numerical identity requires compatible
code and libraries. It does not authenticate the data provider.

MSE and MAE score the daily squared-return target, with units log-return^4 and
log-return^2. Risk diagnostics assume `r_next | information = Normal(0,v)`:
`q_price = S_origin * exp(sqrt(v)*Phi^-1(1-alpha))`,
`VaR = S_origin-q_price`. Annual volatility is `sqrt(252*v)`; the equivalent
GBM price drift is `mu=sigma²/2`, not historical drift. Price quantile pinball
loss uses probability `1-alpha` and price-currency units. Violations are strict
`target_price < q_price`. Zero variance gives a point mass and zero model
violation probability, while the displayed nominal reference stays `1-alpha`.
Counts, rates and 95% Wilson intervals accompany the nominal reference; Wilson
assumes approximately independent comparable violations, which market data
may violate. Samples below 30 receive warnings. Proxy noise, calibration
uncertainty, changing regimes and distribution misspecification limit inference.
No price-mean RMSE, trading strategy or guaranteed forecast is implied.

### Tests

### Experimental next-session simulation (offline)

Choose the model explicitly; the final test never chooses a production winner.
The default GBM flow remains unchanged. From the repository root:

```powershell
.venv\Scripts\python.exe main.py --next-session --snapshot research/experiments/frozen-network-v1/AAPL.json --model ewma --factor 0.97 --n-sims 100000 --seed 42 --no-plot --report reports/aapl-daily.json
.venv\Scripts\python.exe main.py --next-session --replay reports/aapl-daily/report.json --no-plot --report reports/aapl-daily-replay.json
```

Use `--model historical --window 63` for a trailing second moment, or `--model ml`
for expanding NNLS with 1/5/22-session features. Fixed defaults are 22 and .94;
the example EWMA factor .97 was selected on AAPL validation in the frozen study.
ML refits through the latest known close using observed labels only. Refit is
not a new performance evaluation. `--selection selection.json` instead accepts
a verified validation artifact produced by `forecasting.origin.make_selection`;
it freezes the baseline choices and common lookback, records their provenance,
and rejects future validation targets or mismatched history. Explicit window or
factor overrides cannot accompany that artifact.

The conditional law is `r_next ~ Normal(0,v)`, with `sigma=sqrt(252*v)`,
`mu=sigma²/2`, horizon `1/252` year and exactly one step. Incompatible horizons
or steps are rejected. This drift follows zero expected log return; it is not
risk-neutral. Paths have shape `(2,n_sims)` and zero variance is deterministic.
Mean is `S0*exp(v/2)`, variance is `S0²*exp(v)*expm1(v)`, and quantiles are
`S0*exp(sqrt(v)*Phi^-1(p))`. The report compares sampling results to these
references and retains losses `S0-terminal` and CVaR ties. The mean confidence
interval measures Monte Carlo uncertainty conditional on the predicted variance;
it excludes forecast/model uncertainty. Price percentiles describe the price
distribution. Conditional normality and the noisy squared-return proxy remain
model assumptions.

Both commands are offline, publish a new staged JSON/three-PNG bundle, refuse
overwrites, and verify scientific results on replay. The unscored next session
is after the snapshot's last close, not necessarily after today's date. See
`research/daily-integration-validation.md` for historical reproduction and limits.

```bash
pip install -e ".[dev]"
python -m pytest -q
PYTHONPATH=src python -m unittest discover -s tests -p 'test_statistics.py' -v
python -m ruff check
python -m mypy
```

CI runs ruff (`E`, `F`, `B`, `UP`) and non-strict mypy configured in
`pyproject.toml`. Known lint debt: no formatter or import sorting is enforced
(`ruff format`/`I` would rewrite most files), pandas/SciPy are untyped (`Any`).
The exploratory tail-risk scripts in `research/tail-risk/*.py` are exempt from
mypy and from the ruff codes they trigger (see `pyproject.toml`); the library
code they use (`src/backtest`, `src/validation`) is fully linted.

The pytest suite runs offline using dated synthetic historical inputs. It checks
analytical formulas against SciPy's lognormal distribution, explicit sample
statistics, nested convergence, fixed-seed simulation, degenerate cases,
calibration, report fields, JSON round trips, snapshot integrity and offline
CLI replay. Provider availability and interactive desktop windows are separate
integration checks, not proven by these tests.

Company tests additionally cover ticker prompts and normalization, financial
units, missing values, losses, provider failures and offline fundamentals replay.

The snippet below illustrates the core simulation logic: 1,000 one-year paths with 252 daily steps.

```python
import numpy as np
import matplotlib.pyplot as plt

S0, mu, sigma = 100.0, 0.10, 0.20     # initial price, annual drift, annual volatility
T, steps, n_sims = 1.0, 252, 1000
dt = T / steps

rng = np.random.default_rng(seed=42)
z = rng.standard_normal((steps, n_sims))

log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
paths = S0 * np.exp(np.cumsum(log_returns, axis=0))

plt.plot(paths[:, :50], alpha=0.5)
plt.title("Monte Carlo Simulation: 50 GBM Price Paths")
plt.xlabel("Trading Days")
plt.ylabel("Price")
plt.show()
```

Calibrating the model with real market data:

```python
import numpy as np
import yfinance as yf

from calibration.prices import validate_prices

prices = yf.download("PETR4.SA", period="3y", auto_adjust=True)["Close"].squeeze()
prices = validate_prices(prices, min_observations=3, require_dates=True)
log_returns = np.log(prices).diff().iloc[1:]

sigma = log_returns.std() * np.sqrt(252)
mu = log_returns.mean() * 252 + 0.5 * sigma**2
```

---

## Pricing

`src/pricing/black_scholes.py` prices European options under the
**risk-neutral measure Q** (Merton 1973; Hull, *Options, Futures, and Other
Derivatives*, 9th ed., chs. 15, 17 and 19; Haug, *The Complete Guide to Option
Pricing Formulas*, 2nd ed., chs. 1-2):

```text
dS = (r - q)*S*dt + sigma*S*dW^Q
d1 = [ln(S/K) + (r - q + sigma^2/2)*T] / (sigma*sqrt(T)),  d2 = d1 - sigma*sqrt(T)
C  = S*exp(-q*T)*N(d1) - K*exp(-r*T)*N(d2)
P  = K*exp(-r*T)*N(-d2) - S*exp(-q*T)*N(-d1)
```

```python
from pricing import bs_price, bs_greeks, implied_volatility, pricing_metadata

bs_price(42, 40, 0.5, 0.10, 0.0, 0.20, "call")          # 4.7594... (Hull, ch. 15)
bs_greeks(49, 50, 20 / 52, 0.05, 0.0, 0.20, "call")     # delta, gamma, vega, theta, rho, units
implied_volatility(4.7594, 42, 40, 0.5, 0.10, 0.0, "call")
pricing_metadata(r=0.10, q=0.0, sigma=0.20, sigma_source="user_supplied")
```

- **Units:** prices in the asset currency; `T` in years; `r` and `q` continuous
  rates per year (user inputs, never downloaded); `sigma` per sqrt(year).
  Vega and rho are per 1.00 change of `sigma`/`r` (not per 1%); theta is
  `-dV/dT` per year.
- **Measure:** the drift is `r - q`. The historical drift `mu` is never used for
  pricing. Results carry `measure: "risk_neutral"`, `r`, `q` and
  `sigma_source` (`"user_supplied"` or `"historical_proxy"`).
- **Degenerate cases:** `T = 0` or `sigma = 0` return the discounted
  deterministic forward payoff. Greeks are step functions there and raise
  `ValueError` exactly at forward == strike.
- **Implied volatility:** Brent's method on a bracket (default `(1e-6, 5.0)`);
  prices outside the strict no-arbitrage bounds or unreachable in the bracket
  raise `ValueError`. Where vega is tiny the recovered `sigma` reproduces the
  price but can differ from the true `sigma` by more than 1e-8.

**Limitations.** Historical volatility (`sqrt(252)*std(log returns)`) is not
implied volatility: it ignores the volatility risk premium, smile/skew and
term structure, and a `"historical_proxy"` price is a model value, not a fair
or market price. Only continuous dividend yields are supported. Monte Carlo,
path-dependent, barrier and American pricing (plan E3.3-E3.8) are not
implemented yet; see `docs/plano-expansao.md`.

---

## Methodology

1. **Data collection:** download adjusted historical prices for the chosen asset.
2. **Calibration:** compute log returns and estimate annualized drift and volatility.
3. **Simulation:** generate `N` price paths over the chosen horizon using the exact GBM discretization.
4. **Analysis:** compute terminal moments and quantiles, VaR and CVaR; save a reproducible report.
5. **Validation:** compare Monte Carlo estimates against analytical results (for example, the known mean of a log-normal distribution) and check convergence as `N` increases.

---

## Roadmap

- [x] Project setup and repository structure
- [x] GBM path simulator (vectorized)
- [x] Historical data download and parameter estimation
- [x] Visualization of paths
- [x] Terminal distribution histogram with initial, mean and VaR price lines
- [x] Confidence interval for the simulated terminal mean
- [x] Wilson intervals for observed VaR violation rates
- [x] Monte Carlo confidence intervals for simulated VaR, CVaR and probability of loss (`src/risk/intervals.py`; `results.risk_intervals` in reports)
- [x] VaR and CVaR computation
- [x] Unit tests and validation against analytical results
- [x] Command-line arguments for the simulation
- [x] Convergence analysis with saved error charts
- [x] Reproducible JSON reports and offline replay
- [x] Chronological backtests with fixed, rolling and expanding calibration
- [x] Analytical calibration sensitivity grid
- [x] Experimental causal volatility forecasting
- [x] European option pricing: analytical Black-Scholes-Merton prices, Greeks and implied volatility
- [x] Variance reduction: antithetic variates, control variates and randomized QMC (scrambled Sobol + Brownian bridge) with correct standard errors (`src/simulation/variance_reduction.py`)
- [x] Report schema v2 (written by the CLI subcommands; the flat mode keeps v1) and report plots: fan chart, loss histogram with CI bands, variance-reduction convergence, correlation heatmap
- [x] GBM adequacy diagnostics (JB, Anderson-Darling, Ljung-Box, ARCH-LM, moments, optional Holm), calibration uncertainty of `mu`/`sigma` with risk propagation, and offline/CSV data with a hashed snapshot cache (`src/validation/diagnostics.py`, `src/calibration/uncertainty.py`, `src/calibration/{providers,cache}.py`; diagnostics/uncertainty are library only)
- [x] CLI subcommands (`simulate|price|risk|calibrate|diagnose|replay`) and `--config run.toml`, with the flat-flag mode unchanged
- [ ] Monte Carlo European pricing compared with Black-Scholes
- [x] Correlated multi-asset simulation: exact correlated GBM, buy-and-hold portfolio value, multi-asset calibration and CVaR contributions (`src/simulation/multi_asset.py`, `src/calibration/multi_asset.py`, `src/risk/decomposition.py`; library only, not yet in the CLI/report)
- [x] Jump-diffusion models: exact Merton and Kou simulators with analytical moments/mixture law, Merton jump MLE with identifiability warnings, and the Merton (1976) series price under Q (`src/simulation/jump_diffusion.py`, `src/validation/jump_theory.py`, `src/calibration/jumps.py`, `src/pricing/merton.py`; library only, not yet in the CLI/report)

---

## Limitations

GBM is a simple and widely used model, but it relies on assumptions that real markets do not fully satisfy:

- **Constant volatility:** real volatility is stochastic and clusters over time.
- **Normally distributed log returns:** empirical returns exhibit fat tails and skewness.
- **No jumps:** sudden price gaps (earnings, macro events) are not captured.
- **Constant drift:** expected returns are estimated from the past and are inherently noisy.

Extensions such as stochastic volatility models (Heston), jump-diffusion models (Merton), and GARCH-based simulation are natural next steps beyond the scope of this project.

---

## Tech Stack

- [Python](https://www.python.org/)
- [NumPy](https://numpy.org/): vectorized numerical computing
- [pandas](https://pandas.pydata.org/): data handling
- [SciPy](https://scipy.org/): statistics and distributions
- [Matplotlib](https://matplotlib.org/): visualization
- [yfinance](https://github.com/ranaroussi/yfinance): historical market data

---

## Disclaimer

This project is for **educational and research purposes only**. It does not constitute financial advice, and its outputs should not be used to make investment decisions. Simulated results depend on model assumptions and historical data, and do not predict actual future prices.

---

## License

No license file is currently included in this repository.

### Frozen historical volatility study

The predeclared design is in `research/volatility-protocol-v1.md`. This separate
study compares historical, EWMA and NNLS forecasts on identical next-session
origins, with calendar splits and paired moving-block bootstrap uncertainty.
Use the existing environment; no extra dependencies are required:

```powershell
$env:PYTHONPATH = 'src'
$env:MPLBACKEND = 'Agg'
.venv\Scripts\python.exe -m forecasting.study freeze research/experiments/new-study
.venv\Scripts\python.exe -m forecasting.study run research/experiments/new-study
.venv\Scripts\python.exe -m forecasting.study replay research/experiments/new-study
```

Only `freeze` accesses the provider. It requires a new destination and records
failures without inventing data. `run` publishes a new `results/` bundle;
`replay` verifies saved snapshot hashes and recomputes the scientific results
offline. Outputs contain individual predictions, model fits, validation scores,
metrics and intervals for the full test and fixed calendar segments. The figures
show noisy realized volatility proxies, paired MSE intervals and accumulated
loss differences. Block lengths 5/10/20 and 2,000 replicates are predeclared;
intervals are pointwise and conditional, with no model refits inside bootstrap.
These are educational retrospective comparisons, not point-in-time authenticated
data, investment recommendations or evidence of general ML superiority.
