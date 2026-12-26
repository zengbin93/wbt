# wbt Python 包

wbt Rust 回测引擎的 Python 接口项目。

[English](README.md)

**0.10.0 BREAKING CHANGE**　回测要求 `(symbol, dt)` 唯一，请保留时间戳原始精度。`wb.segment_stats()` 包括初始持仓。如果要从首个收益日起筛选完整交易，请使用 `wb.segment_stats(sdt=wb.stats["开始日期"])`。升级后请重新计算交易次数、持仓天数和波动率归一指标。[迁移说明](https://github.com/zengbin93/wbt/blob/v0.10.0/docs/release_notes/v0.10.0.md)

## 开发目标

独立持仓风险度接口：`from wbt import calculate_position_risk`，输入包含
`dt`、`symbol`、`weight` 的 DataFrame，按时间升序前向填充并输出七项敞口指标。
详见[接口语义、示例与可复现 Rust/Python 性能测试](../docs/position_risk.md)。

这个子项目的定位是：让研究侧可以用熟悉的 Python 数据结构快速接入回测，同时把核心计算留在 Rust 里保证性能。

主要目标：

1. 输入数据结构尽量兼容常见研究栈。
2. 输出结果直接可用于分析和绘图。
3. 所有 stats 类输出保持统一字段体系。
4. 提供开箱即用的可视化函数。

## 目录结构

当前目录是独立 Python 子工程：

```text
python/
|-- pyproject.toml
|-- README.md
|-- scripts/
|-- tests/
`-- wbt/
```

Rust crate 在上一层 ../Cargo.toml，通过 maturin 构建扩展模块。

## 安装与本地环境

要求：

- Rust 工具链
- Python 3.10+
- uv

安装：

```bash
cd python
uv sync --extra dev
uv run maturin develop --release
```

## 快速开始

```python
import pandas as pd
from wbt import WeightBacktest

df = pd.DataFrame(
    {
        "dt": [
            "2024-01-02 09:01:00",
            "2024-01-02 09:02:00",
            "2024-01-02 09:03:00",
            "2024-01-02 09:04:00",
        ],
        "symbol": ["AAPL", "AAPL", "AAPL", "AAPL"],
        "weight": [0.5, 0.2, 0.0, -0.3],
        "price": [185.0, 186.0, 186.5, 184.5],
    }
)

wb = WeightBacktest(
    df,
    digits=2,
    fee_rate=0.0002,
    n_jobs=4,
    weight_type="ts",  # "ts" 时序策略 / "cs" 截面策略
    yearly_days=252,
)

print("综合:", wb.stats)
print("多头:", wb.long_stats)
print("空头:", wb.short_stats)

print(wb.daily_return.head())
print(wb.dailys.head())
print(wb.pairs.head())

print(wb.segment_stats("2024-01-01", "2024-12-31", kind="多空"))
print(wb.long_alpha_stats)
```

## 输入规范

data 参数支持：

- pandas.DataFrame
- polars.DataFrame
- polars.LazyFrame
- str 或 Path 文件路径

路径输入支持格式：

- csv
- parquet
- feather
- arrow

必需字段：

| 字段 | 类型 | 含义 |
|---|---|---|
| dt | 时间戳（ms/µs/ns）、Int64 或字符串 | K 线结束时间，整数表示 Unix 秒，字符串格式为 `YYYY-MM-DD HH:MM:SS`，支持至多 9 位小数 |
| symbol | str | 标的代码 |
| weight | int 或 float | 目标持仓权重 |
| price | int 或 float | 收益计算价格，须非零 |

说明：

- 四列均为必填，品种名须为非空字符串，`date` 和 `total` 是保留名。权重、价格和费率须有限，`yearly_days` 须为正。
- 引擎对每个品种按时间排序，有时区的时间戳按 UTC 日分桶。持仓天数按实际经过的完整 24 小时计算。
- 权重仅由 Rust 引擎按 `digits` 做半远离零四舍五入归一化。每个品种的首根 BAR 不生成收益行也不收费；之后的价格收益和同根仓位变动费用均归属该 BAR 所在日期。

## 核心 API

顶层导入（都可以从 `import wbt` 直接访问）：

```python
from wbt import (
    # 回测引擎
    WeightBacktest,
    backtest,
    # 绩效指标（Rust 实现）
    daily_performance,
    top_drawdowns,
    calculate_position_risk,
    rolling_daily_performance,
    cal_yearly_days,
    # 策略工具（纯 Python）
    weights_simple_ensemble,
    cal_trade_price,
    log_strategy_info,
    # 报告生成
    generate_backtest_report,
    # 测试数据
    mock_symbol_kline,
    mock_weights,
)
```

主要对象与函数：

- `WeightBacktest(...)`: 回测主入口。
- `backtest(...)`: 便捷封装，返回 `WeightBacktest`。
- `daily_performance(daily_returns, yearly_days=None)` 接收一维连续的 NumPy `float64` 日收益数组。`None` 按每年 252 个交易日计算。
- `calculate_position_risk(frame)` 在时间戳并集上计算七个敞口指标。同一品种同一时刻以最后一个非缺失权重为准。
- `top_drawdowns(returns, top=10)`: Top-N 回撤窗口。
- `rolling_daily_performance(df, ret_col, window=252, min_periods=100, yearly_days=None)`: 滚动窗口日度绩效。
- `cal_yearly_days(dts)`: 根据日期序列自动推断年度交易日数。
- `weights_simple_ensemble(df, weight_cols, method="mean", only_long=False, **kwargs)`: 多策略权重集成（`mean` / `vote` / `sum_clip`）。
- `cal_trade_price(df, digits=None, **kwargs)` 按品种生成 TWAP / VWAP 与下根 K 线交易价表。`windows` 默认为 `(5, 10, 15, 20, 30, 60)`。
- `log_strategy_info(strategy, df)`: 用 loguru 打印每个品种的权重摘要。
- `generate_backtest_report(df, output_path=None, title="权重回测报告", **kwargs)` 接收权重表并返回 HTML 文件路径。已有回测实例时可调用 `wb.generate_html_report()`。浏览器通过网络加载 Bootstrap、图标和字体。
- `mock_symbol_kline(...)` / `mock_weights(...)`: 快速实验用的模拟数据生成器。

常用 `WeightBacktest` 属性与方法：

- `stats`, `long_stats`, `short_stats`
- `daily_return`, `long_daily_return`, `short_daily_return`
- `dailys`, `pairs`
- `alpha`, `alpha_stats`, `bench_stats`
- `segment_stats(sdt=None, edt=None, kind="多空")`
- `to_result(target_vol=0.20)` 让归一化曲线、历史与近期判定、年度超额收益共用目标波动率。
- `long_alpha_stats`
- `get_symbol_daily(symbol)`, `get_symbol_pairs(symbol)`

### 日志说明

`cal_yearly_days` 和 `rolling_daily_performance` 在 Rust 端通过 `log` crate 发出 warning（例如跨度不足时的 252 兜底）。包加载时已经初始化 `pyo3-log`，warning 会自动出现在 Python 标准 `logging` 中。如果使用 loguru，配置一次 [`InterceptHandler`](https://loguru.readthedocs.io/en/stable/overview.html#entirely-compatible-with-standard-logging) 即可路由到 loguru sink。

## 可视化函数

所有绘图函数都是**单一职责的单图**，统一以 `BacktestResult`（来自 `wb.to_result()`）
为输入、零数据转换——每个字段直接映射成 plotly trace。不再有组合图（subplot）；
HTML 报告改为把单图组合进 CSS 网格布局。

```python
from wbt.plotting import (
    plot_colored_table,  # stats 彩色表格
    plot_cumulative_returns,  # 累计收益曲线（voladj=True 为波动率归一）
    plot_daily_return_dist,  # 日收益分布直方图
    plot_drawdown,  # 回撤 + 累计收益（双轴单图）
    plot_drawdowns_table,  # top 回撤明细表
    plot_key_trades,  # 每年最赚/最亏关键交易
    plot_monthly_heatmap,  # 月度收益热力图
    plot_pairs_hold_dist,  # 持仓K线数分布（按方向）
    plot_pairs_pnl_dist,  # 盈亏比例分布（按方向）
    plot_rolling_metrics,  # 滚动夏普/年化/波动率（252日窗口）
    plot_segment_comparison,  # 近1年 vs 全样本 指标对比表
    plot_stats_comparison,  # 多空/多头/空头/基准/超额 指标对比表
    plot_symbol_returns,  # 品种累计收益
    plot_verdict,  # history（逐年）+ recent（近期窗口）判定
    plot_yearly_returns,  # 年度绝对/超额收益（分组柱状图）
)
```

示例：

```python
result = wb.to_result()

fig1 = plot_cumulative_returns(result, keys=["多空", "多头", "空头", "基准"])
fig2 = plot_cumulative_returns(result, keys=["多空", "多头", "空头", "基准", "多头超额", "空头超额"], voladj=True)
fig3 = plot_drawdown(result)
fig4 = plot_pairs_pnl_dist(result)

# 可选：导出 html 字符串
html = plot_cumulative_returns(result, to_html=True)

# 完整 HTML 报告文件（把单图组合进分标签的 CSS 网格）
generate_backtest_report(df, "report.html")
```

## 质量检查

在 python/ 目录执行：

```bash
uv run pytest -v
uv run ruff format --check .
uv run ruff check . --no-fix
uv run basedpyright
```

## 架构总览

```text
repo-root/
|-- Cargo.toml
|-- src/
|   |-- lib.rs                       # 纯 Rust crate 入口；默认不编译 Python 绑定
|   |-- python.rs                    # PyO3 绑定（python feature 下启用）
|   `-- core/
|       |-- cal_yearly_days.rs       # cal_yearly_days 的 Rust 核心
|       |-- daily_performance.rs
|       |-- rolling_daily_performance.rs
|       |-- top_drawdowns.rs
|       `-- ...                      # 回测引擎内部模块
`-- python/
    `-- wbt/
        |-- __init__.py              # 顶层导出
        |-- _df_convert.py           # pandas <-> Arrow IPC 工具
        |-- _wbt.pyi                 # Rust 扩展类型 stub
        |-- backtest.py              # WeightBacktest 类
        |-- mock.py                  # mock_symbol_kline / mock_weights
        |-- top_drawdowns.py         # _wbt.top_drawdowns 的适配层
        |-- utils/                   # 适配层 + 纯 Python 工具
        |   |-- __init__.py
        |   |-- cal_yearly_days.py
        |   |-- rolling_daily_performance.py
        |   |-- weights_simple_ensemble.py
        |   |-- cal_trade_price.py
        |   `-- log_strategy_info.py
        |-- plotting/                # 单图（plotly）
        |   |-- __init__.py
        |   |-- _common.py
        |   |-- returns.py
        |   |-- risk.py
        |   |-- trades.py
        |   `-- tables.py
        `-- report/                  # HTML 报告的布局与渲染
            |-- __init__.py
            |-- _generator.py
            |-- _html_tables.py
            |-- _plotly_html.py
            `-- html_builder.py
```

## License

[MIT](../LICENSE)
