# wbt

**面向量化策略的持仓权重回测引擎** —— Rust 提供高性能、可复现的核心计算，Python 提供研究友好的接入接口。

> **v0.10.0 BREAKING CHANGE**　每个 `(symbol, dt)` 必须唯一，`date` 与 `total` 是保留品种名。升级后请重新计算分段交易次数、持仓天数和波动率归一指标。[迁移说明](docs/release_notes/v0.10.0.md)
>
> 如果 `dt` 已经是微秒或纳秒时间戳，将 `wbt.backtest(df.assign(dt=df.dt.astype("datetime64[ms]")))` 改为 `wbt.backtest(df)`。如果需要按首个收益日筛选完整交易，将 `wb.segment_stats()` 改为 `wb.segment_stats(sdt=wb.stats["开始日期"])`。默认统计包含初始持仓。

![wbt 回测报告](docs/images/overview.png)

> 上图是一份真实报告：5 品种、5 年（2019–2023）模拟权重表，经 `WeightBacktest` → `wb.to_result()` → `wbt.plotting` 零配置直接产出。样本刻意调成强表现（夏普 ≈ 3.4、年化 ≈ 35.7%、最大回撤 ≈ 9.0%）以便报告图清晰可读——其权重信号是把前瞻 edge 与高斯噪声混合，**仅用于演示美观，并非真实策略**。

[English](README_EN.md)

> **v0.5.0 BREAKING（SKZ-195）**：框架内所有收益/净值累积统一为**单利** `Σr`。此前 `WeightBacktest.yearly_return()` 与 `is_good_strategy()` 的年度/近期收益及超额回撤为**复利** `∏(1+r)-1` / 复利净值回撤，现改为单利，与 stats 的绝对收益、净值曲线口径一致。数值口径变更，旧版复利结果不可直接沿用；迁移说明见 [release notes v0.5.0](docs/release_notes/v0.5.0.md)。

> **v0.9.0 发布版 BREAKING（相对 v0.8.2）**：① `to_msgpack` / `to_json` / `dump_msgpack` / `dump_json` 的 `full` 参数默认值从 `True` 改为 `False`——默认落盘仅基础字段，需要 `verdict` / `verdict_recent` / `drawdowns` / `key_trades` / `yearly_returns` / `rolling` / `segment_comparison` / `curves_voladj` 审核字段时须显式传 `full=True`（语义详见 [交换格式与导出语义](docs/d04-wire-schema.md)）。② `BacktestResult` 的快照字段（`stats` / `verdict` 等）改为只读冻结结构（嵌套 dict 为 `MappingProxyType`、list 为 tuple），`json.dumps(result.stats)` 会抛 `TypeError`——请改用 `result.to_dict()`（返回普通 dict 且 JSON 安全）；迁移指引见 [只读配置与结果快照边界](docs/d03-snapshots.md)。

> **当前源码修正（SKZ-753）**：JSON/MessagePack 导出的 `full` 默认值已恢复为 `True`，默认包含全部审核字段；`to_dict()` 保持默认 `False`。wire v2 保持不变，读取端仍需支持 v2。

## 项目目标

多数策略团队都把**目标持仓权重**作为信号生成与执行模拟之间的标准接口：信号层决定"持有多大权重"，回测层把这些权重转成收益、风险与交易记录。现有工具要么在订单/撮合级别仿真（太细、太慢），要么是纯 Python 循环，撑不住大规模多品种权重表。

wbt 建立在一条**统一回测原理**上：给定 `(dt, symbol, weight, price)`，资金曲线盈亏是权重变化与 bar 收益的确定性函数。其它一切——日度归因、多空拆分、回撤、交易对、相对基准的超额、以及"这策略能不能搞"——都从这一次计算派生，**算一次、处处复用**。

开发目标：

1. **统一数据契约**承接任意权重策略（时序或截面）。
2. **高性能且可复现**——Rust 核心，并行计算，热路径里没有 Python。
3. **Python 友好接口**，无缝接入 pandas / polars 研究流。
4. **绘图即用输出**——一次性算好，绘图层零数据转换。

## 为什么快

- **纯 Rust 核心，可选 PyO3 绑定。** 整个回测循环在 Rust 里跑（`rayon` 线程池，可配 `n_jobs`），Rust crate 默认不依赖 Python；Python 包通过 `python` feature 启用 PyO3，并用 **Arrow IPC 字节**传 DataFrame——没有逐行序列化，计算路径里不抢 GIL。
- **O(N) 计数排序**替代 polars 通用排序做 `symbol` 分组——与行数线性。
- **SoA + 按需物化。** 结果以 Struct-of-Arrays 存放（`DailysSoA` / `PairsSoA`），pandas/polars DataFrame 只在需要时构建并缓存。你不会为从不读取的表付物化成本。
- **锁定配套工具链。** 纯 Rust 默认构建只依赖 Rust 生态；Python wheel 构建路径锁定 `pyo3 0.28` + `numpy 0.28` + `polars 0.53`，`abi3-py310`——一份 wheel 覆盖 Python 3.10–3.13。

## 适用场景

- 时序**与**截面权重回测（`weight_type="ts" | "cs"`）。
  `weight_type` 默认 `"ts"`，仅接受严格小写的 `"ts"`（品种收益取均值）和 `"cs"`（品种收益求和）。其他字符串（包括大写、空串、前后空白）在所有 Python 数据入口均抛出 `ValueError`，不再静默回退；Rust `WeightType` 字符串解析同样拒绝非法值。
- 多品种日收益拆解与归因分析。
- 多空拆分、分段统计和交易对评估。
- 策略相对基准的超额（alpha）分析。
- pandas、polars、文件输入等多种数据通路。

### 时间、分段与输入约束

- 回测中每个 `(symbol, dt)` 必须唯一，`dt` 支持毫秒、微秒、纳秒时间戳，`Int64` 表示 Unix 秒。字符串使用 `YYYY-MM-DD HH:MM:SS`，可带至多 9 位小数。各品种按时间排序，有时区的时间戳按 UTC 日分桶。`持仓天数` 为实际经过的完整 24 小时数。`date`、`total` 是宽表保留名，`symbol` 可以作为品种名。
- `yearly_days` 必须为正，费率、权重和价格须有限；零价格、量化手数溢出、无法无损表示的时间戳会报错。`daily_performance`、`top_drawdowns` 拒绝非有限收益；滚动指标保留缺失收益填零的约定，`window` 不能为负。持仓风险仍沿用最后一个非缺失权重。
- `segment_stats()` 的默认范围包括初始权重和首日开仓，展示起止日期仍取收益日。显式传入的边界是闭区间，交易的开仓、平仓都须落在区间内。`kind` 只能取 `多空`、`多头`、`空头`。`交易次数` 是按 `digits` 还原的平仓权重，年化前不再预先舍入到两位。
- 快照归一化曲线按总体标准差（`ddof=0`）缩放。曲线、历史与近期审核、年度超额收益均使用 `to_result(target_vol=...)` 指定的目标波动率（默认 20%）。任一腿年化波动率低于 `1e-12` 时，相关超额曲线置零，审核不能据此通过。没有收益日的快照返回空曲线，审核结果为未通过。原始 `alpha` 不做归一化。
- Rust `report()` 默认不构建分品种明细。读取单个品种用 `symbol_rows(symbol, pairs)`；如需填充 `SymbolsReport.daily` 和 `.pair`，显式调用 `report_with_symbols()`。`Report.daily_return` 只有 `date/total`。`try_period_win_rates` 要求日期为有效且非递减的 `YYYYMMDD`（年份 1 至 9999，允许同日多条），收益序列须等长且有限，`yearly_days` 须为正，否则返回 `InvalidInput`。

## 非目标

- 逐笔撮合与盘口微观结构仿真。
- 交易所撮合机制级别的高频细节模拟。
- 券商特定执行细节建模。

如果你的策略天然可表示为"随时间变化的目标权重"，wbt 会更合适。

## 仓库结构

- Rust crate：仓库根目录
- Python 包：python/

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

## Python 快速开始

Python 子项目位于 python/，导入路径保持为 import wbt。

```bash
cd python
uv sync --extra dev
uv run maturin develop --release
uv run pytest -v
```

示例：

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

## Rust 快速开始

默认 Rust crate 不启用 Python 绑定，也不会拉取 `pyo3` / `numpy` / `pyo3-log` 依赖；Python 扩展只在 `python` feature 下构建。

```toml
[dependencies]
wbt = "0.10"
```

在运行目录准备符合下方输入约定的 `weights.parquet`。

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

完整 Python 指南见 python/README_CN.md。

## 示例报告

下面每张图都来自同一份调优过的模拟权重表（夏普 ≈ 3.4），一次 `wb.to_result()` 真实输出——和你真实策略数据走的是同一条代码路径。每个绘图函数只消费一个预先算好的 `BacktestResult`，零数据转换。

| 累计净值 | 回撤 |
|---|---|
| ![累计净值](docs/images/cumulative_returns.png) | ![回撤](docs/images/drawdown.png) |

| 月度热力图 | 年度收益 |
|---|---|
| ![月度热力图](docs/images/monthly_heatmap.png) | ![年度收益](docs/images/yearly_returns.png) |

| 滚动指标 | 日收益分布 |
|---|---|
| ![滚动指标](docs/images/rolling_metrics.png) | ![日收益分布](docs/images/daily_return_dist.png) |

| 分品种收益 | 交易对盈亏分布 |
|---|---|
| ![分品种收益](docs/images/symbol_returns.png) | ![交易对盈亏分布](docs/images/pairs_pnl_dist.png) |

| 指标对比（多头 / 空头 / 多空） |
|---|
| ![指标对比](docs/images/stats_comparison.png) |

## 输入数据契约

wbt 的核心输入字段为：

- dt：K 线结束时间
- symbol：标的代码
- weight：该时点目标持仓权重
- price：成交或估值价格

Python 侧支持输入：

- pandas.DataFrame
- polars.DataFrame / polars.LazyFrame
- 文件路径（csv、parquet、feather、arrow）

各入口在 Rust 中统一校验必需列：`dt`、`symbol`、`weight`、`price` 不得缺失或含 null；
`symbol` 必须为非空字符串；`weight` 和 `price` 接受有限的整数或浮点数，并统一转换为 Float64，拒绝 NaN 和正负 Inf。
非法输入在 Python 中抛出带列名的 `ValueError`（包括 pandas 缺列，原为 `KeyError`）；数值字符串和布尔值不作为数值列接受。

## 关键输出能力

- wb.stats：多空综合绩效指标。
- wb.long_stats / wb.short_stats：多头与空头拆分指标。
- wb.daily_return / wb.dailys：日度收益明细序列。
- wb.alpha / wb.alpha_stats：相对基准超额分析。
  `alpha['策略']` 与 `daily_return.total` 使用同一组合日收益（ts 取当日有效品种均值，cs 求和）；基准在两种模式下均为等权均值，超额=策略−基准。审核年度/近期绝对收益按同一组合序列单利求和，手算示例见 [组合收益口径](docs/portfolio_returns.md)。
- wb.pairs：交易对级别评估数据。
- wb.aggregated_pairs / wb.key_trades(top=3)：按 (品种, 开仓时间, 平仓时间, 方向) 聚合去重的开平记录，以及每年最赚/最亏各 N 笔关键交易（Rust 计算）。
- wb.to_result(target_vol=0.20) → BacktestResult：绘图与审核页面的标准输入数据对象（详见下文「可视化」）。
- wb.segment_stats(...)：任意时间区间统计。
- wb.long_alpha_stats：波动率调整后的多头超额指标。
- wb.is_good_strategy(mode="history" | "recent", ...)：客观判定一个策略能不能搞。返回 dict，含 `is_good`（bool）、`reason`、`alpha_degenerate`（bool）、年度明细（history 模式）或最近窗口指标（recent 模式）以及各条件通过标记。可调参数：`target_vol`、`max_dd_threshold`、`max_alpha_dd_threshold`、`min_full_sharpe`、`min_year_days`、`recent_days`、`min_history_days`。`history` 模式下，逐年三路 OR（绝对收益>0 / α 收益>0 / 当年超额回撤<`max_dd_threshold`）通过后，还要过**两道全样本硬门**：全样本超额回撤 ≤ `max_alpha_dd_threshold`（默认 0.30）**且** 全样本 Sharpe > `min_full_sharpe`（默认 0.5）。`recent` 模式下，历史最大回撤在**剔除 recent 窗口后**的样本上计算（带可配置的 `min_history_days` floor），与 recent 窗口在时间上完全错开。Alpha 退化（NaN/Inf 或 long/bench 零方差）通过 `alpha_degenerate=True` 报告，所有 alpha 派生字段为 `None`，`is_good=False`——不会假阳性"零回撤通过"。返回 dict 的 key 按字母序稳定排列；`history` 与 `recent` 模式返回**互斥**的 key 集合（按 `mode` dispatch）。

## 独立工具函数

`daily_performance` 在盈亏抵消或收益恒定时保留可计算的收益、胜率、波动和回撤；仅对退化比率使用约定值。空输入和全零输入保留默认值。完整口径及手算示例见[日收益指标的退化行为](docs/daily_performance_degenerate.md)。

除了 `WeightBacktest` 类，wbt 顶层还导出一组独立工具：

- `daily_performance(daily_returns, yearly_days=None)` 接收一维连续的 NumPy `float64` 日收益数组。`None` 按每年 252 个交易日计算。
- `top_drawdowns(returns, top=10)`：Top-N 回撤窗口（Rust 核心）。回撤峰值基线含初始本金：首日亏损即视为从初始本金开始的回撤，计入 Top-N。
- `calculate_position_risk(frame)`：基于持仓权重快照在输入时间戳的排序并集上计算 7 个敞口指标（Rust 核心）：`total_risk` / `long_risk` / `short_risk` / `net_exposure` / `max_single_risk` / `herfindahl` / `long_short_ratio`。缺失权重沿用上一期持仓（初始为零）；重复 (dt, symbol) 行按输入顺序取最后一条非缺失值；持仓隔夜持续，显式 0 平仓，杠杆不裁剪；空头敞口为零时多空比为 NaN。`herfindahl` 是权重平方和，未按总敞口归一（总杠杆 ≠ 1 时与惯例 HHI 值不同）。详见 [持仓风险敞口](docs/position_risk.md)。
- `rolling_daily_performance(df, ret_col, window=252, min_periods=100, yearly_days=None)`：滚动窗口日度绩效（Rust 核心）。
- `cal_yearly_days(dts)`：根据日期序列自动推断年度交易日数（Rust 核心）。
- `weights_simple_ensemble(df, weight_cols, method="mean", only_long=False, **kwargs)`：多策略权重集成（`mean` / `vote` / `sum_clip`）。返回新 DataFrame（不修改入参 `df`）。`sum_clip` 模式可通过 kwargs 传 `clip_min=-1, clip_max=1`。
- `cal_trade_price(df, digits=None, **kwargs)`：按品种计算 TWAP / VWAP 与下根 K 线交易价表。kwargs 支持 `windows=(5, 10, 15, 20, 30, 60)` 与 `copy=True`。
- `log_strategy_info(strategy, df)`：用 loguru 打印每个品种的权重摘要。
- `mock_symbol_kline(...)` / `mock_weights(...)`：快速实验的模拟数据生成器。

Rust 端发出的 warning（如 `cal_yearly_days` 跨度不足时回退到 252）通过 `log` crate 触发，再由 `pyo3-log` 桥接到 Python 标准 `logging`，loguru 用户配置一次 `InterceptHandler` 即可接管。

## HTML 报告生成

`wbt.generate_backtest_report(df, output_path=None, title="权重回测报告", **kwargs)` 接收权重表，生成含回测概览、多空对比和关键交易的 HTML 文件，返回文件路径。浏览器通过网络加载 Bootstrap、图标和字体。

已有 `WeightBacktest` 实例时可免传原始数据：`wb.generate_html_report(output_path=None, title="权重回测报告", target_vol=0.20)` 基于当前实例生成同样的报告并返回输出路径；`output_path` 缺省时写入当前目录 `backtest_report.html`。

## 可视化

所有绘图函数以 **`BacktestResult`** 为标准输入——一次性算好绘图所需的全部数据，绘图函数零数据转换：

```python
result = wb.to_result()            # 标准输入数据对象
from wbt.plotting import plot_cumulative_returns, plot_key_trades
fig = plot_cumulative_returns(result, keys=["多空", "多头", "空头"])
plot_key_trades(result, to_html=True)
result.to_dict(full=True)          # JSON 安全，供审核页面走 HTTP
```

- `BacktestResult` 字段：`dates` / `year_starts` / `curves`（原始曲线，键 多空/多头/空头/基准/超额）/ `curves_voladj`（波动率归一，按需；额外包含 `多头超额 = norm(多头) - norm(基准)`、`空头超额 = norm(空头) + norm(基准)`）/ `return_dist` / `monthly` / `symbol_returns` / `pairs_dist` / `stats` / `stats_by_side`，以及审核字段 `drawdowns` / `key_trades` / `verdict`（history，逐年）/ `verdict_recent`（recent，尾部 `recent_days`，默认 252 个交易日；实际窗口与指标见 `recent_start_date`、`recent_end_date`、`recent_actual_days`、`recent_abs_return`、`recent_alpha_return`、`recent_alpha_max_drawdown`，均为按需 `cached_property`）。
- `wbt.plotting`（均为单一职责单图，无组合图）：`plot_cumulative_returns`（`voladj=True` 为波动率归一）/ `plot_drawdown` / `plot_daily_return_dist` / `plot_monthly_heatmap` / `plot_symbol_returns` / `plot_yearly_returns` / `plot_rolling_metrics` / `plot_pairs_pnl_dist` / `plot_pairs_hold_dist` / `plot_colored_table` / `plot_stats_comparison` / `plot_segment_comparison` / `plot_key_trades` / `plot_drawdowns_table` / `plot_verdict`。
- `wbt.report`：`generate_backtest_report` / `HtmlReportBuilder` / `get_performance_metrics_cards`。

## 结果序列化（JSON / MessagePack）

`to_dict()` 返回可直接序列化的结构，`NaN` / `Infinity` 转为 `null`。JSON 与 MessagePack 使用相同的带版本 envelope（`format` / `format_version` / `full` / `payload`），读回后均返回 payload dict。

```python
import wbt

wb = wbt.backtest(wbt.mock_weights(freq="日线"))
result = wb.to_result()
result.dump_json("backtest_results.json", full=True)
json_payload = wbt.load_json("backtest_results.json")

result.dump_msgpack("backtest_results.msgpack", full=True)
msgpack_payload = wbt.load_msgpack("backtest_results.msgpack")
wbt.assert_payload_equal(json_payload, msgpack_payload)  # 值与类型递归一致
```

- 使用 `pip install 'wbt[msgpack]'` 安装 MessagePack 支持。JSON 使用 Python 标准库。
- `full=True` 的 payload 同时含 `verdict`（history，逐年）和 `verdict_recent`（recent，尾部 `recent_days`，默认 252 个交易日）；recent 的实际窗口、收益和回撤字段分别为 `recent_start_date`、`recent_end_date`、`recent_actual_days`、`recent_abs_return`、`recent_alpha_return`、`recent_alpha_max_drawdown`。当前 JSON/MessagePack 导出默认 `full=True`，直接调用即可保留审核字段；显式传 `full=False` 可仅导出基础字段。`to_dict()` 仍默认 `full=False`。
- 非有限浮点会在共享规范化入口转为 `null`；格式、版本或 JSON 值域不符会被拒绝。
- Rust 侧 `wbt::core::backtest_result_wire::decode_wire` 可读取 MessagePack 字节并返回 payload。
- **定位**：两种格式都用于完整嵌套结果对象的交换，**不替代** Arrow IPC / Parquet 处理收益曲线、rolling、drawdowns、key_trades 等列式表格热数据。

## 开发与质量检查

- Rust 相关命令在仓库根目录执行。
- Python 相关命令在 python/ 目录执行。
- CI 会同时校验这两部分。

常用命令：

```bash
# 仓库根目录
cargo test

# python 子项目
cd python
uv run pytest -v
uv run ruff format --check .
uv run ruff check . --no-fix
uv run basedpyright
```

## 相关文档

- Python 英文文档：python/README.md
- Python 中文文档：python/README_CN.md
- 设计记录：docs/desgin.md

## 相关开源项目

wbt 处于一组量化研究工具的生态中，几个最相关的项目如下：

- [**czsc**](https://github.com/waditu/czsc) — 基于缠论的综合性量化交易 Python 框架，覆盖信号、策略、Trader、EDA 与可视化；自 v1.0.x 起将核心算法用 Rust 实现并通过 PyO3 暴露（`czsc._native`）。**与 wbt 的关系：** wbt 从 czsc 迁移了 5 个评估 / 工具函数（`cal_yearly_days`、`rolling_daily_performance`、`weights_simple_ensemble`、`cal_trade_price`、`log_strategy_info`），并保持数值口径与 czsc 对齐（见 `python/tests/test_compare_with_czsc_script.py`）；czsc 端的策略天然产出可被 wbt 消费的权重表。

- [**wmr**](https://github.com/zengbin93/wmr) — 基于 ClickHouse 与 DuckDB 的策略持仓权重管理系统，专注于大规模权重数据的持久化、版本管理与查询。**与 wbt 的关系：** wmr 是权重表的数据层（存储 / 检索），wbt 是把权重表转化为回测指标、日序列与 HTML 报告的计算层。

- [**talib-rs**](https://github.com/0xcjun/talib-rs) — 纯 Rust 实现的技术分析库，定位为经典 C 版 TA-Lib 的 drop-in 替代（结果逐位对齐、SIMD 加速、无 C 依赖）。**与 wbt 的关系：** Rust 侧的同侪项目——wbt 聚焦权重回测与绩效指标，talib-rs 覆盖标准技术指标。当策略需要"指标计算 + 权重回测"同时在 Rust/Python 栈里完成时，两者可组合使用。

整体上，三者勾勒出一条典型的研究到评估管线：**czsc**（信号与策略）→ **wmr**（权重存储）→ **wbt**（回测与指标），**talib-rs** 则在沿线提供可复用的 Rust 原生指标计算能力。

## License

[MIT](LICENSE)
