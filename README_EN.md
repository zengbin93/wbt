# wbt

**A position-weighted backtesting engine for quantitative strategies** — a Rust core for speed and determinism, a Python-first API for research.

> **v0.10.0 BREAKING CHANGE** Each `(symbol, dt)` must be unique. The names `date` and `total` are reserved. Recompute segment trade counts, holding days and volatility-adjusted metrics after upgrading. [Migration guide](docs/release_notes/v0.10.0.md)
>
> For microsecond or nanosecond timestamps, change `wbt.backtest(df.assign(dt=df.dt.astype("datetime64[ms]")))` to `wbt.backtest(df)`. To filter complete trades from the first return date, change `wb.segment_stats()` to `wb.segment_stats(sdt=wb.stats["开始日期"])`. The default now includes opening positions.

![wbt backtest report](docs/images/overview.png)

> The figure above is a real report: a 5-symbol, 5-year (2019–2023) mock weight table passed through `WeightBacktest` → `wb.to_result()` → `wbt.plotting`, rendered with zero configuration. The sample is deliberately tuned to a strong profile (Sharpe ≈ 3.4, annualized ≈ 35.7%, max drawdown ≈ 9.0%) so the report is visually readable — the underlying weight signal mixes a lookahead edge with Gaussian noise purely for demo aesthetics, **not** a real strategy.

[中文说明](README.md)

> **v0.5.0 BREAKING (SKZ-195)**: all return / net-value accumulation is unified to **simple interest** (`Σr`). Previously `WeightBacktest.yearly_return()` and the yearly/recent returns and excess drawdown of `is_good_strategy()` used **compound** `∏(1+r)-1` / compound net-value drawdown; they are now simple-interest, consistent with the stats absolute return and the equity curve. This is a numeric-convention change — old compound values are not directly comparable; see the [v0.5.0 release notes](docs/release_notes/v0.5.0.md) for migration.

> **v0.9.0 released package BREAKING (vs v0.8.2)**: ① the `full` parameter of `to_msgpack` / `to_json` / `dump_msgpack` / `dump_json` now defaults to `False` instead of `True` — default exports contain base fields only; pass `full=True` explicitly when you need the review fields `verdict` / `verdict_recent` / `drawdowns` / `key_trades` / `yearly_returns` / `rolling` / `segment_comparison` / `curves_voladj` (see [wire format and export semantics](docs/d04-wire-schema.md)). ② snapshot fields of `BacktestResult` (`stats` / `verdict`, …) are now read-only frozen structures (nested dicts become `MappingProxyType`, lists become tuples), so `json.dumps(result.stats)` raises `TypeError` — use `result.to_dict()` (plain, JSON-safe dict) instead; see the [snapshot boundary migration guide](docs/d03-snapshots.md).

> **Current source correction (SKZ-753)**: JSON/MessagePack exports again default to `full=True`, including all review fields. `to_dict()` retains its `False` default. The wire format remains v2, so readers must still support v2.

## Why This Project Exists

Most strategy teams treat **target position weights** as the canonical interface between signal generation and execution simulation: the signal layer decides "what weight to hold," the backtest layer turns those weights into returns, risk, and trades. Existing tools either simulate at the order/matching-engine level (too detailed, too slow) or are pure-Python loops that don't scale to large multi-symbol weight tables.

wbt is built on one **unified backtesting principle**: given `(dt, symbol, weight, price)`, equity-curve PnL is a deterministic function of weight changes and bar returns. Everything else — daily attribution, long/short decomposition, drawdowns, trade pairs, alpha vs. benchmark, "is this strategy any good" — is derived from that single computation, computed once and reused everywhere.

The goals:

1. **One consistent data contract** for any weight-based strategy (time-series or cross-sectional).
2. **Fast and deterministic** computation — Rust core, parallelized, no Python in the hot path.
3. **Python-first API** that drops into pandas / polars research workflows.
4. **Plotting-ready outputs** — precomputed once, the plotting layer does zero data transformation.

## What Makes wbt Fast

- **Pure Rust core with optional PyO3 bindings.** The entire backtest loop runs in Rust (`rayon` thread pool, configurable `n_jobs`); the default Rust crate has no Python dependency. The Python package enables PyO3 through the `python` feature and carries DataFrames as **Arrow IPC bytes** — no per-row serialization, no GIL contention in the compute path.
- **O(N) counting sort** instead of polars' generic sort when grouping by `symbol` — linear in row count.
- **Struct-of-Arrays + lazy materialization.** Results live in SoA form (`DailysSoA` / `PairsSoA`); a pandas/polars DataFrame is only built on demand and then cached. You don't pay to materialize tables you never read.
- **Pinned, matched toolchain.** The default Rust build stays Rust-only; the Python wheel path pins `pyo3 0.28` + `numpy 0.28` + `polars 0.53`, `abi3-py310` — one wheel covers Python 3.10–3.13.

## What wbt Is Good At

- Time-series **and** cross-sectional weight backtests (`weight_type="ts" | "cs"`).
  `weight_type` defaults to `"ts"` and accepts only exact lowercase `"ts"` (mean of symbol returns) or `"cs"` (sum of symbol returns). Other strings, including uppercase, empty strings and surrounding whitespace, raise `ValueError` across all Python input paths instead of silently falling back. Rust `WeightType` string parsing also rejects invalid values.
- Multi-symbol daily performance attribution.
- Long/short decomposition and segment-level metrics.
- Strategy-vs-benchmark excess (alpha) analysis.
- High-throughput computation from pandas, polars, or file inputs.

### Time, segments and input contracts

- A backtest requires unique `(symbol, dt)` pairs. Timestamps support ms, µs and ns. `Int64` values are Unix seconds. Strings use `YYYY-MM-DD HH:MM:SS` with up to nine fractional digits. Rows are sorted within each symbol. Timezone-aware timestamps use UTC calendar days. Holding days are elapsed whole 24-hour intervals. `date` and `total` are reserved wide-table names. `symbol` is a valid asset name.
- `yearly_days` must be positive; fees, weights and prices must be finite. Zero prices, lot-count overflow and unrepresentable timestamps are rejected. `daily_performance` and `top_drawdowns` reject non-finite returns. Rolling metrics still fill missing returns with zero and require a nonnegative window. Position risk still carries the last non-missing weight forward.
- `segment_stats()` includes initial positions and trades opened on the first bar; labels still describe return dates. Explicit bounds are inclusive and apply to both trade endpoints. `kind` must be `多空`, `多头` or `空头`. Trade count is closed weight at the configured `digits` precision. Annualization uses unrounded volume.
- Adjusted snapshot curves use population volatility (`ddof=0`). The curves, history and recent verdicts, and yearly excess returns all use the `target_vol` passed to `to_result` (default 20%). If either leg has annual volatility below `1e-12`, its excess curve is zero and the strategy cannot pass on that basis. Snapshots with no return days have empty curves and fail the verdict. Raw `alpha` is not volatility adjusted.
- Rust `report()` does not materialize symbol details by default. Use `symbol_rows(symbol, pairs)` for one asset or `report_with_symbols()` to populate `SymbolsReport.daily` and `.pair`. `Report.daily_return` contains only `date/total`. `try_period_win_rates` requires valid, nondecreasing `YYYYMMDD` dates (years 1–9999, duplicates allowed), an equal number of finite returns, and positive `yearly_days`. Violations return `InvalidInput`.

## What wbt Is Not Trying To Solve

- Tick-level order book simulation.
- Exchange matching-engine microstructure.
- Broker-specific execution modeling.

If your strategy logic is naturally represented as target weights over time, wbt is a strong fit.

## Repository Layout

- Rust crate: repository root
- Python package: python/

```text
wbt/
|-- Cargo.toml
|-- src/
`-- python/
    |-- pyproject.toml
    |-- README.md
    |-- tests/
    `-- wbt/
```

## Quick Start (Python Users)

The Python package is in python/ and keeps the import path as import wbt.

```bash
cd python
uv sync --extra dev
uv run maturin develop --release
uv run pytest -v
```

Then in Python:

```python
import pandas as pd
from wbt import WeightBacktest

df = pd.DataFrame(
    {
        "dt": ["2024-01-02 09:01:00", "2024-01-02 09:02:00", "2024-01-02 09:03:00"],
        "symbol": ["AAPL", "AAPL", "AAPL"],
        "weight": [0.5, 0.0, -0.3],
        "price": [185.0, 186.0, 184.5],
    }
)

wb = WeightBacktest(df, digits=2, fee_rate=0.0002, n_jobs=4, weight_type="ts")

print(wb.stats)
print(wb.long_stats)
print(wb.short_stats)
```

## Quick Start (Rust Users)

The default Rust crate does not enable Python bindings and does not pull in `pyo3` / `numpy` / `pyo3-log`; the Python extension is built only with the `python` feature.

```toml
[dependencies]
wbt = "0.10"
```

Place a `weights.parquet` file matching the input contract below in the working directory.

```rust
use wbt::core::{WeightBacktest, WeightType};

fn main() -> Result<(), wbt::core::errors::WbtError> {
    let mut wb = WeightBacktest::from_file("weights.parquet", 2, Some(0.0002))?;
    wb.backtest(Some(4), WeightType::TS, 252)?;
    if let Some(report) = wb.report() {
        println!("{}", report.stats.annual_trade_count);
    }
    Ok(())
}
```

For complete Python guide, see python/README.md.

## Example Report

Every figure below is real output from the same tuned mock weight table (Sharpe ≈ 3.4) — one `wb.to_result()` pass, the same code path your strategy data takes. Each plotting function consumes one precomputed `BacktestResult` and performs zero data transformation.

| Cumulative returns | Drawdown |
|---|---|
| ![cumulative returns](docs/images/cumulative_returns.png) | ![drawdown](docs/images/drawdown.png) |

| Monthly heatmap | Yearly returns |
|---|---|
| ![monthly heatmap](docs/images/monthly_heatmap.png) | ![yearly returns](docs/images/yearly_returns.png) |

| Rolling metrics | Daily return distribution |
|---|---|
| ![rolling metrics](docs/images/rolling_metrics.png) | ![daily return dist](docs/images/daily_return_dist.png) |

| Per-symbol returns | Trade-pair PnL distribution |
|---|---|
| ![symbol returns](docs/images/symbol_returns.png) | ![pairs pnl dist](docs/images/pairs_pnl_dist.png) |

| Stats comparison (long / short / long-short) |
|---|
| ![stats comparison](docs/images/stats_comparison.png) |

## Data Contract (Core Idea)

wbt expects four essential columns:

- dt: bar end timestamp
- symbol: instrument identifier
- weight: target position weight at bar end
- price: trade/mark price

Accepted Python inputs:

- pandas.DataFrame
- polars.DataFrame or polars.LazyFrame
- file path (csv, parquet, feather, arrow)

All paths share Rust validation: `dt`, `symbol`, `weight`, and `price` are required and must not contain nulls.
`symbol` must contain non-empty strings; `weight` and `price` accept finite integers or floats and are converted to Float64. NaN and positive/negative infinity are rejected.
Invalid input raises a Python `ValueError` naming the column (including missing pandas columns, previously `KeyError`). Numeric strings and booleans are not accepted as numeric columns.

## Outputs You Can Use Immediately

- wb.stats: full long-short evaluation summary.
- wb.long_stats and wb.short_stats: directional breakdown.
- wb.daily_return and wb.dailys: daily series for analytics.
- wb.alpha and wb.alpha_stats: strategy-vs-benchmark excess analysis.
  `alpha['策略']` uses the same portfolio daily returns as `daily_return.total` (TS: mean of active symbols; CS: sum). The benchmark remains an equal-weight mean in both modes, and excess = strategy − benchmark. Review yearly/recent absolute returns sum this same portfolio series. See the [worked example](docs/portfolio_returns.md) (Chinese).
- wb.pairs: trade-pair table for per-trade evaluation.
- wb.aggregated_pairs / wb.key_trades(top=3): open-close records deduplicated by (symbol, open time, close time, direction), and the top-N best/worst trades per year (computed in Rust).
- wb.to_result(target_vol=0.20) → BacktestResult: the standard input object for plotting and the strategy-review page (see "Plotting" below).
- wb.segment_stats(...): metrics for arbitrary date windows.
- wb.long_alpha_stats: volatility-scaled long-side alpha metrics.
- wb.is_good_strategy(mode="history" | "recent", ...): objective verdict on whether a strategy is worth pursuing. Returns a dict with `is_good` (bool), `reason`, `alpha_degenerate` (bool), per-year breakdown (history mode) or recent-window metrics (recent mode), and condition flags. Adjustable parameters: `target_vol`, `max_dd_threshold`, `max_alpha_dd_threshold`, `min_full_sharpe`, `min_year_days`, `recent_days`, `min_history_days`. In `history` mode, the per-year three-way OR (abs return > 0 / alpha return > 0 / within-year excess drawdown < `max_dd_threshold`) is then gated by **two full-sample hard gates**: full-sample excess drawdown ≤ `max_alpha_dd_threshold` (default 0.30) **and** full-sample Sharpe > `min_full_sharpe` (default 0.5). In `recent` mode, the historical max drawdown is computed on the segment **excluding** the recent window (with a configurable `min_history_days` floor), so the two never overlap by construction. Degenerate alpha (NaN/Inf or zero variance in long/bench) is reported via `alpha_degenerate=True` with all alpha-derived fields set to `None`, and `is_good=False` — no false-positive "zero drawdown" pass-through. Returned dict keys are stable alphabetical order; `history` and `recent` modes return **disjoint** key sets (dispatch on `mode`).

## Standalone Utility Functions

`daily_performance` preserves calculable returns, win rates, volatility and drawdown for cancelling or constant returns. Empty and all-zero inputs retain default metrics. Undefined volatility ratios use 0. Zero-drawdown Calmar uses +10/-10/0 according to annual return. A single sample has no regression slope. The peak includes initial capital, so a loss on the first day counts toward drawdown. See the [full conventions and worked examples](docs/daily_performance_degenerate.md).

Beyond the `WeightBacktest` class, wbt exposes several stand-alone helpers at the top level:

- `daily_performance(daily_returns, yearly_days=None)` takes a contiguous 1D NumPy `float64` array of daily returns. `None` uses 252 trading days per year.
- `top_drawdowns(returns, top=10)`: top-N drawdown windows (Rust core). The drawdown peak baseline includes the initial capital: a first-day loss counts as a drawdown from the initial capital and enters the top-N.
- `calculate_position_risk(frame)`: seven exposure metrics on the sorted union of input timestamps (Rust core): `total_risk` / `long_risk` / `short_risk` / `net_exposure` / `max_single_risk` / `herfindahl` / `long_short_ratio`. Missing weights carry the previous position (initially zero); duplicate (dt, symbol) rows use the last non-missing value in input order; positions persist overnight, an explicit 0 closes a position, leverage is not clipped; the long/short ratio is NaN when short exposure is zero. `herfindahl` is the sum of squared weights, not normalized by total exposure (differs from the conventional HHI when gross leverage ≠ 1). See [position risk](docs/position_risk.md).
- `rolling_daily_performance(df, ret_col, window=252, min_periods=100, yearly_days=None)`: rolling-window daily performance (Rust core).
- `cal_yearly_days(dts)`: infer yearly trading-day count from a date series (Rust core).
- `weights_simple_ensemble(df, weight_cols, method="mean", only_long=False, **kwargs)`: ensemble multiple strategy weights (`mean` / `vote` / `sum_clip`). Returns a new DataFrame (input `df` is not mutated). `sum_clip` mode additionally accepts `clip_min=-1, clip_max=1` via kwargs.
- `cal_trade_price(df, digits=None, **kwargs)`: TWAP / VWAP and next-bar trade-price table grouped by symbol. Accepts `windows=(5, 10, 15, 20, 30, 60)` and `copy=True` via kwargs.
- `log_strategy_info(strategy, df)`: pretty-print per-symbol weight summaries via loguru.
- `mock_symbol_kline(...)` / `mock_weights(...)`: generators for quick experiments.

The Rust-backed helpers emit warnings (e.g. short-span fallback in `cal_yearly_days`) via the `log` crate; `pyo3-log` bridges them into Python's standard `logging` module, so any loguru `InterceptHandler` setup will receive them transparently.

## HTML Report Generation

`wbt.generate_backtest_report(df, output_path=None, title="权重回测报告", **kwargs)` takes a weights table and returns the path to an HTML report with overview, long/short comparison and key-trades tabs. The browser loads Bootstrap, icons and fonts over the network.

When you already hold a `WeightBacktest` instance, skip the raw input: `wb.generate_html_report(output_path=None, title="权重回测报告", target_vol=0.20)` builds the same report from the current instance and returns the output path; with `output_path` omitted it writes `backtest_report.html` into the current working directory.

## Plotting

Every plotting function takes a single **`BacktestResult`** as its standard input — all data is precomputed once, so the plotting layer performs zero data transformation:

```python
result = wb.to_result()            # standard input object
from wbt.plotting import plot_cumulative_returns, plot_key_trades
fig = plot_cumulative_returns(result, keys=["多空", "多头", "空头"])
plot_key_trades(result, to_html=True)
result.to_dict(full=True)          # JSON-safe, for serving the review page over HTTP
```

- `BacktestResult` fields: `dates` / `year_starts` / `curves` (raw curves keyed 多空/多头/空头/基准/超额) / `curves_voladj` (volatility-normalized and lazy, additionally including `多头超额 = norm(多头) - norm(基准)` and `空头超额 = norm(空头) + norm(基准)`) / `return_dist` / `monthly` / `symbol_returns` / `pairs_dist` / `stats` / `stats_by_side`, plus review fields `drawdowns` / `key_trades` / `verdict` (history, yearly) / `verdict_recent` (recent, trailing `recent_days`, default 252 trading days; actual window and metrics are `recent_start_date`, `recent_end_date`, `recent_actual_days`, `recent_abs_return`, `recent_alpha_return`, and `recent_alpha_max_drawdown`; all lazy `cached_property`).
- `wbt.plotting` (all single-purpose figures, no subplots): `plot_cumulative_returns` (`voladj=True` for vol-normalized), `plot_drawdown`, `plot_daily_return_dist`, `plot_monthly_heatmap`, `plot_symbol_returns`, `plot_yearly_returns`, `plot_rolling_metrics`, `plot_pairs_pnl_dist`, `plot_pairs_hold_dist`, `plot_colored_table`, `plot_stats_comparison`, `plot_segment_comparison`, `plot_key_trades`, `plot_drawdowns_table`, `plot_verdict`.
- `wbt.report`: `generate_backtest_report`, `HtmlReportBuilder`, `get_performance_metrics_cards`.

## Result Serialization (JSON / MessagePack)

`to_dict()` returns a JSON-safe structure with `NaN` / `Infinity` converted to `null`. JSON and MessagePack use the same versioned envelope (`format` / `format_version` / `full` / `payload`) and both loaders return the payload dict.

```python
import wbt

wb = wbt.backtest(wbt.mock_weights(freq="日线"))
result = wb.to_result()
result.dump_json("backtest_results.json", full=True)
json_payload = wbt.load_json("backtest_results.json")

result.dump_msgpack("backtest_results.msgpack", full=True)
msgpack_payload = wbt.load_msgpack("backtest_results.msgpack")
wbt.assert_payload_equal(json_payload, msgpack_payload)  # values and types match recursively
```

- Install MessagePack support with `pip install 'wbt[msgpack]'`. JSON uses the Python standard library.
- With `full=True`, payloads include both `verdict` (history, yearly) and `verdict_recent` (recent, trailing `recent_days`, default 252 trading days); its actual window, returns, and drawdown are `recent_start_date`, `recent_end_date`, `recent_actual_days`, `recent_abs_return`, `recent_alpha_return`, and `recent_alpha_max_drawdown`. JSON/MessagePack exports now default to `full=True`, preserving review fields without extra arguments; pass `full=False` for base fields only. `to_dict()` still defaults to `full=False`.
- Non-finite floats are converted to `null` by the shared normalizer; invalid formats, versions, or JSON-value domains are rejected.
- On the Rust side, `wbt::core::backtest_result_wire::decode_wire` reads MessagePack bytes and returns the payload.
- **Scope**: both formats exchange the full nested result object; they do **not** replace Arrow IPC / Parquet for columnar hot tables such as return curves, rolling, drawdowns, or key_trades.

## Development Workflow

- Rust checks run from repository root.
- Python checks run from python/.
- CI validates both layers.

Typical local quality checks:

```bash
# repository root
cargo test

# python subproject
cd python
uv run pytest -v
uv run ruff format --check .
uv run ruff check . --no-fix
uv run basedpyright
```

## Related Docs

- English Python guide: python/README.md
- Chinese Python guide: python/README_CN.md
- Design notes: docs/desgin.md

## Related Open-Source Projects

wbt sits in a small ecosystem of quantitative-research tools. The most closely related projects:

- [**czsc**](https://github.com/waditu/czsc) — A comprehensive Python framework for Chan Theory (缠论) quantitative trading: signals, strategies, traders, EDA, and plotting. Since v1.0.x its core algorithms are implemented in Rust and exposed via PyO3 (`czsc._native`). **Relation to wbt:** wbt migrated 5 evaluation/utility functions from czsc (`cal_yearly_days`, `rolling_daily_performance`, `weights_simple_ensemble`, `cal_trade_price`, `log_strategy_info`) and keeps numerical results aligned with the czsc reference (see `python/tests/test_compare_with_czsc_script.py`). czsc strategies naturally emit the weight tables that wbt consumes.

- [**wmr**](https://github.com/zengbin93/wmr) — A strategy weight management system backed by ClickHouse and DuckDB, focused on persisting, versioning, and querying per-strategy position weights at scale. **Relation to wbt:** wmr is the data layer for weight tables (storage / retrieval); wbt is the compute layer that turns those tables into backtest metrics, daily series, and HTML reports.

- [**talib-rs**](https://github.com/0xcjun/talib-rs) — A pure-Rust technical-analysis library, designed as a drop-in replacement for the classic C TA-Lib (bit-exact results, SIMD-accelerated, no C dependency). **Relation to wbt:** a peer project on the Rust side — wbt focuses on weight-driven backtesting and performance metrics, while talib-rs covers canonical TA indicators. The two compose well when a strategy needs both indicator computation and weight-based backtesting inside the same Rust/Python pipeline.

Together they sketch a typical research-to-evaluation pipeline: **czsc** (signals & strategies) → **wmr** (weight storage) → **wbt** (backtest & metrics), with **talib-rs** providing reusable Rust-native indicator computation along the way.

## License

[MIT](LICENSE)
