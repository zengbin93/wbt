"""Public boundary regressions for the sparse backtest and report paths."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import polars as pl
import pytest
from pandas.testing import assert_frame_equal

import wbt


def _frame(weights=(1.0, 0.0, 0.0), prices=(100.0, 110.0, 110.0), dt=None, symbol="A"):
    if dt is None:
        dt = pd.date_range("2024-01-01", periods=3)
    return pd.DataFrame({"dt": dt, "symbol": symbol, "weight": weights, "price": prices})


@pytest.mark.parametrize("source", ["pandas", "polars", "lazy", "parquet", "arrow", "csv"])
@pytest.mark.parametrize("unit", ["us", "ns"])
def test_submillisecond_reversals_keep_both_directions(source, unit, tmp_path):
    dates = pd.date_range("2024-01-01", periods=3, freq="100us" if unit == "us" else "100ns").as_unit(unit)
    frame = _frame((1.0, -1.0, 0.0), (100.0, 110.0, 121.0), dates).iloc[[2, 0, 1]]
    polars_frame = pl.from_pandas(frame)
    if source == "pandas":
        data = frame
    elif source == "polars":
        data = polars_frame
    elif source == "lazy":
        data = polars_frame.lazy()
    else:
        data = tmp_path / f"weights.{source}"
        if source == "csv":
            frame.to_csv(data, index=False)
        elif source == "parquet":
            polars_frame.write_parquet(data)
        else:
            polars_frame.write_ipc(data)
    wb = wbt.WeightBacktest(data, fee_rate=0)
    rows = wb.aggregated_pairs
    assert rows["交易方向"].tolist() == ["多头", "空头"]
    assert rows["开仓时间"].tolist() == list(dates[:2])
    assert rows["平仓时间"].tolist() == list(dates[1:])
    assert rows["count"].tolist() == [1, 1]
    assert sorted(wb.key_trades()["盈亏比例"]) == [-1000.0, 1000.0]
    assert set(wb.to_result().pairs_dist.holds) == {"多头", "空头"}


@pytest.mark.parametrize("start", ["1969-12-29 12:00:00.500", "1969-12-29 23:59:59.999", "2106-11-22", "1900-01-01"])
def test_daily_buckets_preserve_return_calendar_and_elapsed_days(start):
    dates = pd.date_range(start, periods=3)
    wb = wbt.WeightBacktest(_frame((1.0, 1.0, 0.0), (100.0, 110.0, 121.0), dates), fee_rate=0)
    assert list(wb.alpha.date) == [dates[1].date(), dates[2].date()]
    assert wb.pairs["持仓天数"].tolist() == [2]
    assert wb.stats["绝对收益"] == pytest.approx(0.2)
    np.testing.assert_array_equal(wb.alpha["策略"], wb.daily_return.total)
    np.testing.assert_allclose(wb.dailys["return"], [0.1, 0.1])
    assert wb.yearly_return(1).query("symbol == 'total'")["return"].sum() == pytest.approx(0.2)


@pytest.mark.parametrize("kwargs", [{"fee_rate": np.nan}, {"fee_rate": np.inf}, {"yearly_days": 0}])
def test_config_must_be_valid(kwargs):
    with pytest.raises(ValueError):
        wbt.WeightBacktest(_frame(), **kwargs)


@pytest.mark.parametrize(
    "field,values",
    [
        ("price", [0.0, 1.0, 2.0]),
        ("price", [1e-300, 1e300, 100.0]),
        ("weight", [1e308, 0.0, 0.0]),
        ("weight", [1e9, 0.0, 0.0]),
        ("dt", [2**63 - 3, 2**63 - 2, 2**63 - 1]),
        ("dt", [1, 1, 3]),
        ("symbol", ["date"] * 3),
        ("symbol", ["total"] * 3),
    ],
)
def test_reject_ambiguous_or_unrepresentable_inputs(field, values):
    with pytest.raises(ValueError):
        wbt.WeightBacktest(_frame().assign(**{field: values}), digits=10)


def test_initial_position_explicit_bounds_and_fractional_volume():
    wb = wbt.WeightBacktest(_frame((0.001, 0.0, 0.0)), digits=3, fee_rate=0)
    assert wb.segment_stats() == wb.stats
    assert wb.stats["交易次数"] == 0.001
    assert wb.stats["年化交易次数"] == 0.13
    assert wb.segment_stats(edt="20240102", kind="多头")["年化交易次数"] == 0.25
    assert wb.segment_stats(sdt=20240102)["交易次数"] == 0
    assert wb.to_result().segment_comparison["近1年"] == wb.stats
    for key in [20240230, "20240230"]:
        with pytest.raises(ValueError):
            wb.segment_stats(key)
    with pytest.raises(ValueError):
        wb.segment_stats(kind="多")


@pytest.mark.parametrize("kind", ["ts", "cs"])
def test_sparse_tables_slices_and_projections(kind):
    sparse = _frame((1.0, -1.0, 0.0), symbol="symbol")
    extra = _frame(symbol="C").assign(dt=lambda x: x.dt + pd.Timedelta(days=2))
    rows = pd.concat([extra, sparse, _frame(symbol="single").iloc[:1]], ignore_index=True)
    wb = wbt.WeightBacktest(rows, weight_type=kind, fee_rate=0)
    cold = [(wb.get_symbol_daily(s), wb.get_symbol_pairs(s)) for s in [*wb.symbols, "?"]]
    assert wb.daily_return["symbol"].dtype.kind == "f"
    assert wb.daily_return["single"].isna().all()
    for sym, (daily, pairs) in zip([*wb.symbols, "?"], cold, strict=True):
        for table, subset, fetch in [(wb.pairs, pairs, wb.get_symbol_pairs), (wb.dailys, daily, wb.get_symbol_daily)]:
            expected = table.loc[table.symbol == sym]
            assert_frame_equal(subset, expected)
            del subset["symbol"]
            assert_frame_equal(fetch(sym), expected)
    for side, wide in [("多头", wb.long_daily_return), ("空头", wb.short_daily_return)]:
        np.testing.assert_allclose(wb.to_result().curves[side].daily, wide.total)
    for minimum in (0, 1, 2, 3, 5):
        yearly = wb.yearly_return(minimum)
        for symbol in [*wb.symbols, "total"]:
            daily_values = wb.daily_return[symbol].dropna()
            actual = yearly.loc[yearly.symbol == symbol, "return"].tolist()
            expected = [daily_values.sum()] if len(daily_values) >= max(1, minimum) else []
            assert actual == pytest.approx(expected)


def test_single_bar_snapshot_and_empty_rolling_have_stable_schemas():
    wb = wbt.WeightBacktest(_frame().iloc[:1])
    assert wb.bench_stats["绝对收益"] == wb.alpha_stats["绝对收益"] == 0
    assert json.loads(wb.to_result().to_json())["payload"]["dates"] == []
    empty = _frame().iloc[:0]
    assert_frame_equal(
        wbt.rolling_daily_performance(empty, "weight"), wbt.rolling_daily_performance(empty, "weight", yearly_days=252)
    )
    for window in (-1, -2, 2**63 - 1):
        with pytest.raises(ValueError):
            wbt.rolling_daily_performance(_frame(), "weight", window=window, min_periods=0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_risk_metrics_are_not_silent(bad):
    series = pd.Series([0.1, bad, -0.2, 0.25], index=pd.date_range("2024-01-01", periods=4))
    with pytest.raises(ValueError):
        wbt.top_drawdowns(series)
    with pytest.raises(ValueError):
        wbt.daily_performance(series.to_numpy())


def test_drawdown_ties_and_unrecovered_tail():
    series = pd.Series([-1.0, 1.0, -1.0, 1.0, -2.0], index=pd.date_range("2024-01-01", periods=5))
    result = wbt.top_drawdowns(series, top=10**6)
    assert result["回撤结束"].tolist() == [series.index[i].date() for i in (4, 0, 2)]
    assert pd.isna(result["回撤修复"].iloc[0])
    assert_frame_equal(result.iloc[:2], wbt.top_drawdowns(series, top=2))
    assert wbt.top_drawdowns(series, top=0).empty


@pytest.mark.parametrize("weights", [(0.5, 1.0, 0.0), (0.0, 0.0, 0.0)])
def test_volatility_adjusted_alpha_matches_native_stats(weights):
    wb = wbt.WeightBacktest(_frame(weights, (100.0, 110.0, 100.0)))
    curve = wb.to_result().curves_voladj["多头超额"].daily
    assert curve.sum() == pytest.approx(wb.long_alpha_stats["绝对收益"], abs=0.00005)


@pytest.mark.parametrize("target_vol,passes", [(0.10, True), (0.20, False)])
@pytest.mark.parametrize("prefix", [0, 60])
def test_snapshot_target_vol_matches_verdict_yearly_returns_and_exports(target_vol, passes, prefix):
    import msgpack

    # Optionally prepend the minimum history window, with a deeper dip than
    # the recent window. Both windows use the same full-sample scale.
    i = np.arange(-prefix, 252)
    returns = np.where(i % 2 == 0, 0.01, -0.01)
    long = (i % 2 == 0) ^ ((i < -8) | ((i >= 80) & (i < 124)))
    frame = _frame(
        weights=np.r_[long, False].astype(float),
        prices=100 * np.cumprod(np.r_[1, 1 + returns]),
        dt=pd.date_range("2024-01-01", periods=len(i) + 1),
    )
    wb = wbt.WeightBacktest(frame, fee_rate=0)
    snapshot = wb.to_result() if target_vol == 0.20 else wb.to_result(target_vol=target_vol)
    for leg in ("多头", "基准"):
        annual_vol = np.std(snapshot.curves_voladj[leg].daily) * np.sqrt(snapshot.yearly_days)
        assert annual_vol == pytest.approx(target_vol)
    alpha = snapshot.curves_voladj["多头超额"]
    expected_dd = -alpha.drawdown.min()
    assert snapshot.verdict["is_good"] is passes
    assert snapshot.verdict["history_alpha_max_drawdown"] == pytest.approx(expected_dd)
    recent_cum = np.r_[0, alpha.daily[-252:].cumsum()]
    recent_dd = (np.maximum.accumulate(recent_cum) - recent_cum).max()
    assert snapshot.verdict_recent["recent_alpha_max_drawdown"] == pytest.approx(recent_dd)
    assert snapshot.verdict_recent["recent_alpha_return"] == pytest.approx(recent_cum[-1])
    assert snapshot.verdict_recent["cond_recent_dd_passed"] is bool(prefix)
    if prefix:
        assert snapshot.verdict_recent["history_alpha_max_drawdown_excl_recent"] == pytest.approx(
            -alpha.drawdown[:prefix].min()
        )
    assert snapshot.yearly_returns.alpha_returns.tolist() == pytest.approx([alpha.daily.sum()])

    history = wb.is_good_strategy(mode="history", target_vol=target_vol)
    recent = wb.is_good_strategy(mode="recent", target_vol=target_vol)
    for payload in [
        snapshot.to_dict(full=True),
        json.loads(snapshot.to_json(full=True))["payload"],
        msgpack.unpackb(snapshot.to_msgpack(full=True), raw=False)["payload"],
    ]:
        assert payload["verdict"] == history
        assert payload["verdict_recent"] == recent
        assert payload["yearly_returns"]["alpha_returns"] == pytest.approx([alpha.daily.sum()])


@pytest.mark.parametrize("constant", [True, False])
def test_projected_rolling_retains_full_window_welford_results(constant):
    n = 420
    prices = 100 * np.power(1.01, np.arange(n)) if constant else 100 + np.arange(n) % 7
    wb = wbt.WeightBacktest(_frame(np.ones(n), prices, pd.bdate_range("2020-01-01", periods=n)), fee_rate=0)
    rolling = wb.to_result().rolling
    ref = wbt.rolling_daily_performance(
        wb.daily_return.rename(columns={"date": "dt"}), "total", yearly_days=wb.yearly_days
    )
    np.testing.assert_array_equal(rolling.edt, pd.to_datetime(ref.edt).to_numpy())
    for vals, col in [(rolling.sharpe, "夏普"), (rolling.annual_return, "年化"), (rolling.annual_vol, "年化波动率")]:
        np.testing.assert_array_equal(vals, ref[col])


@pytest.mark.parametrize("n", [1, 2, 3])
def test_tiny_mock_grids_terminate_and_keep_per_symbol_seed(n):
    kwargs = {"freq": "日线", "sdt": "20240101", "edt": f"2024010{n}"}
    panel = wbt.mock_weights(("B", "A"), **kwargs)
    for name in ("B", "A"):
        expected = wbt.mock_symbol_kline(name, **kwargs)
        assert len(expected) == n
        assert_frame_equal(panel.loc[panel.symbol == name, expected.columns].reset_index(drop=True), expected)


def test_intraday_years_handle_unsorted_pre_epoch_dates_and_nat():
    dates = pd.date_range("1968-01-01", periods=5000, freq="6h")[::-1]
    assert wbt.cal_yearly_days(dates) == wbt.cal_yearly_days(list(dates)) == 365
    assert wbt.cal_yearly_days(dates.insert(1, pd.NaT)) == 365


def test_grouped_prices_match_independent_pandas_windows_exactly():
    rng = np.random.default_rng(42)
    frames = []
    for i, n in enumerate([1, 4, 20, 100, 87]):
        vals = np.round(rng.uniform(10, 30, n), i + 1)
        frames.append(
            pd.DataFrame(
                {
                    "symbol": str(i),
                    "dt": pd.date_range("2020-01-01", periods=n),
                    "open": vals + 0.005,
                    "close": vals,
                    "vol": rng.integers(0, 5, n),
                    "extra": i,
                }
            )
        )
    panel = pd.concat(frames).sample(frac=1, random_state=3)
    panel.loc[panel.symbol == "2", "vol"] = 0
    before = panel.copy()
    for digits, windows in itertools.product((None, 2, 5), [(1, 2, 3, 17, 200), (5, 10)]):
        expected = pd.concat(
            [wbt.cal_trade_price(part, digits, windows=windows) for _, part in panel.groupby("symbol", sort=False)],
            ignore_index=True,
        )
        assert_frame_equal(wbt.cal_trade_price(panel, digits, windows=windows, copy=False), expected, check_exact=True)
    assert_frame_equal(before, panel)


def test_timestamp_strings_cannot_wrap_nanoseconds_into_another_century():
    dates = [f"3000-01-0{i} 00:00:00.000000001" for i in range(1, 4)]
    with pytest.raises(ValueError, match="nanosecond"):
        wbt.WeightBacktest(_frame(dt=dates))


def test_sequential_pages_are_complete_and_detached():
    rows = 600
    data = _frame(np.resize([1.0, -1.0], rows), np.arange(rows) + 100.0, pd.date_range("2024-01-01", periods=rows))
    tables = [data.assign(symbol=f"A{i:02}") for i in range(20)]
    wb = wbt.WeightBacktest(pd.concat(tables, ignore_index=True))
    for fn, attr in [(wb.get_symbol_daily, "dailys"), (wb.get_symbol_pairs, "pairs")]:
        parts = [fn(name) for name in wb.symbols]
        expected = getattr(wb, attr)
        assert_frame_equal(pd.concat(parts), expected)
        last = wb.symbols[-1]
        parts[-1].iloc[0, 0] = "changed"
        assert_frame_equal(fn(last), expected[expected.symbol == last])
        assert fn("unknown").empty


def test_fractional_trades_are_visible_in_report_cells():
    from wbt.plotting._common import fmt_value

    assert fmt_value("交易次数", 0.001) == "0.001"
    assert fmt_value("年化交易次数", 0.13) == "0.13"


def test_snapshot_wire_cache_isolated_by_format_and_mode():
    import msgpack

    snapshot = wbt.WeightBacktest(_frame()).to_result()
    for full in [False, True, False]:
        before = snapshot.to_json(full=full)
        payload = snapshot.to_dict(full=full)
        payload["curves"]["多空"]["daily"][0] = 999.0
        assert snapshot.to_json(full=full) == before
        envelope = json.loads(before)
        assert envelope == msgpack.unpackb(snapshot.to_msgpack(full=full), raw=False)
        assert ("verdict" in envelope["payload"]) is full


@pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("warm", [False, True])
def test_curve_reshape_cannot_diverge_from_wire_payload(full, warm):
    import msgpack

    frame = _frame((1.0, 1.0, 0.0), (100.0, 101.0, 103.02))
    result = wbt.WeightBacktest(frame, fee_rate=0.0).to_result()
    if warm:
        result.to_json(full=full)
        result.to_msgpack(full=full)

    # A read-only NumPy buffer alone does not prevent in-place metadata changes.
    daily = result.curves["多空"].daily
    daily.shape = (1, 2)
    assert result.curves["多空"].daily.shape == (2,)
    payload = result.to_dict(full=full)
    assert payload["curves"]["多空"]["daily"] == pytest.approx([0.01, 0.02])
    assert json.loads(result.to_json(full=full))["payload"] == payload
    assert msgpack.unpackb(result.to_msgpack(full=full), raw=False)["payload"] == payload
