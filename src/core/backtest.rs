use crate::core::daily_performance::daily_performance;
use crate::core::native_engine::{DailyTotals, DailysSoA, PairsSoA, dt_to_date_key_fast};
use crate::core::period_win_rates::period_win_rates;
use crate::core::trade_dir::TradeDir;
use crate::core::utils::{RoundToNthDigit, date_key_to_naive_date, std_inline};
use crate::core::{
    WeightBacktest,
    errors::WbtError,
    evaluate_pairs::evaluate_rows,
    report::{Report, StatsReport},
    utils::WeightType,
};
use polars::prelude::*;
use serde_json::{Value, json};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Helper: build stats dict from returns + pairs
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_stats_dict(
    date_keys: &[i32],
    returns: &[f64],
    pairs_soa: &PairsSoA,
    indices: impl Iterator<Item = usize>,
    digits: i64,
    trade_dir: TradeDir,
    yearly_days: usize,
    long_rate: f64,
    short_rate: f64,
    symbols_count: usize,
) -> Result<HashMap<String, Value>, WbtError> {
    let dp = daily_performance(returns, Some(yearly_days))?;
    let ep = evaluate_rows(pairs_soa, trade_dir, digits, indices, false)?;
    let pwr = period_win_rates(date_keys, returns, yearly_days as i64);

    let n_dates = date_keys.len();
    let annual_trade_count = if n_dates > 0 {
        (ep.trade_count / (n_dates as f64 / yearly_days as f64)).round_to_2_digit()
    } else {
        0.0
    };

    let mut m = HashMap::new();
    // 收益
    m.insert("绝对收益".into(), json!(dp.absolute_return));
    m.insert("年化收益".into(), json!(dp.annual_returns));
    m.insert("夏普比率".into(), json!(dp.sharpe_ratio));
    m.insert("卡玛比率".into(), json!(dp.calmar_ratio));
    m.insert("新高占比".into(), json!(dp.new_high_ratio));
    m.insert("单笔盈亏比".into(), json!(ep.single_profit_loss_ratio));
    m.insert("单笔收益".into(), json!(ep.single_trade_profit));
    m.insert("日胜率".into(), json!(dp.daily_win_rate));
    m.insert("周胜率".into(), json!(pwr.week));
    m.insert("月胜率".into(), json!(pwr.month));
    m.insert("季胜率".into(), json!(pwr.quarter));
    m.insert("年胜率".into(), json!(pwr.year));
    // 风险
    m.insert("最大回撤".into(), json!(dp.max_drawdown));
    m.insert("年化波动率".into(), json!(dp.annual_volatility));
    m.insert("下行波动率".into(), json!(dp.downside_volatility));
    m.insert("新高间隔".into(), json!(dp.new_high_interval));
    // 特质
    m.insert("交易次数".into(), json!(ep.trade_count));
    m.insert("年化交易次数".into(), json!(annual_trade_count));
    m.insert("持仓K线数".into(), json!(ep.position_k_days));
    m.insert("交易胜率".into(), json!(ep.win_rate));
    m.insert("多头占比".into(), json!(long_rate));
    m.insert("空头占比".into(), json!(short_rate));
    m.insert("品种数量".into(), json!(symbols_count));
    Ok(m)
}

// ---------------------------------------------------------------------------
// Close times are monotone within each symbol. LIFO open times are not.
// Compare in days so the day after the maximum ns timestamp cannot overflow.
fn matching_rows<'a>(
    pairs: &'a PairsSoA,
    runs: &'a [std::ops::Range<usize>],
    start: i32,
    end: i32,
) -> impl Iterator<Item = usize> + 'a {
    let day = move |tick| super::native_engine::dt_to_days_since_epoch(tick, pairs.time_unit);
    runs.iter().flat_map(move |run| {
        let ticks = &pairs.close_dts[run.clone()];
        let lo = run.start + ticks.partition_point(|&x| day(x) < start);
        let hi = run.start + ticks.partition_point(|&x| day(x) <= end);
        (lo..hi).filter(move |&i| day(pairs.open_dts[i]) >= start)
    })
}

impl WeightBacktest {
    pub(crate) fn build_daily_return_df(
        dailys_soa: &DailysSoA,
        daily_totals: &DailyTotals,
    ) -> Result<DataFrame, WbtError> {
        let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
        let dr_dates: Vec<i32> = daily_totals
            .date_keys
            .iter()
            .map(|dk| {
                let nd = date_key_to_naive_date(*dk);
                (nd - epoch).num_days() as i32
            })
            .collect();

        let mut row_by_date = hashbrown::HashMap::with_capacity(daily_totals.date_keys.len());
        for (row, date_key) in daily_totals.date_keys.iter().copied().enumerate() {
            row_by_date.insert(date_key, row);
        }

        let mut columns = Vec::with_capacity(dailys_soa.symbol_dict.len() + 2);
        columns.push(
            Series::new("date".into(), dr_dates)
                .cast(&DataType::Date)
                .map_err(WbtError::Polars)?
                .into_column(),
        );
        let mut i = 0;
        for (id, sym) in dailys_soa.symbol_dict.iter().enumerate() {
            let mut values = vec![None; daily_totals.date_keys.len()];
            while dailys_soa.sym_ids.get(i) == Some(&(id as u32)) {
                let dk = dt_to_date_key_fast(dailys_soa.date_ticks[i], dailys_soa.time_unit);
                values[row_by_date[&dk]] = Some(dailys_soa.ret[i]);
                i += 1;
            }
            columns.push(Series::new(sym.as_str().into(), values).into_column());
        }
        columns.push(Series::new("total".into(), &daily_totals.totals).into_column());

        DataFrame::new_infer_height(columns).map_err(WbtError::Polars)
    }

    /// 执行回测逻辑并计算性能指标
    pub fn do_backtest(
        &mut self,
        weight_type: WeightType,
        yearly_days: usize,
    ) -> Result<(), WbtError> {
        if yearly_days == 0 || yearly_days > i64::MAX as usize {
            return Err(WbtError::InvalidInput(
                "yearly_days must be positive and fit i64".into(),
            ));
        }
        let symbols: Vec<_> = self.symbols.iter().map(|s| s.to_string()).collect();
        let output = super::native_engine::NativeEngine::process_portfolio(
            &self.dfw,
            &symbols,
            self.digits,
            self.fee_rate,
            weight_type == WeightType::TS,
        )?;
        let (symbols_report, dailys_soa, pairs_soa, daily_totals, symbol_dict) = output.tables;
        let (long_returns, short_returns) = output.directions;

        let start_date = date_key_to_naive_date(daily_totals.start_date_key);
        let end_date = date_key_to_naive_date(daily_totals.end_date_key);

        let dp = daily_performance(&daily_totals.totals, Some(yearly_days))?;

        let ep = evaluate_rows(
            &pairs_soa,
            TradeDir::LongShort,
            self.digits,
            0..pairs_soa.counts.len(),
            true,
        )?;

        let pwr = period_win_rates(
            &daily_totals.date_keys,
            &daily_totals.totals,
            yearly_days as i64,
        );

        let total_rows = daily_totals.total_weight_rows as f64;
        let (long_rate, short_rate) = if total_rows > 0.0 {
            (
                (daily_totals.long_count as f64 / total_rows).round_to_4_digit(),
                (daily_totals.short_count as f64 / total_rows).round_to_4_digit(),
            )
        } else {
            (0.0, 0.0)
        };

        let n_dates = daily_totals.date_keys.len();
        let annual_trade_count = if n_dates > 0 {
            (ep.trade_count / (n_dates as f64 / yearly_days as f64)).round_to_2_digit()
        } else {
            0.0
        };

        let trade_count = ep.trade_count;

        let stats = StatsReport {
            start_date,
            end_date,
            daily_performance: dp,
            evaluate_pairs: ep,
            period_win_rates: pwr,
            long_rate,
            short_rate,
            symbols_count: self.symbols.len(),
            trade_count,
            annual_trade_count,
        };

        let symbols_count = self.symbols.len();
        let long_stats = build_stats_dict(
            &daily_totals.date_keys,
            &long_returns,
            &pairs_soa,
            0..pairs_soa.counts.len(),
            self.digits,
            TradeDir::Long,
            yearly_days,
            long_rate,
            0.0,
            symbols_count,
        )?;
        let short_stats = build_stats_dict(
            &daily_totals.date_keys,
            &short_returns,
            &pairs_soa,
            0..pairs_soa.counts.len(),
            self.digits,
            TradeDir::Short,
            yearly_days,
            0.0,
            short_rate,
            symbols_count,
        )?;

        let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
        let dr_dates: Vec<i32> = daily_totals
            .date_keys
            .iter()
            .map(|dk| {
                let nd = date_key_to_naive_date(*dk);
                (nd - epoch).num_days() as i32
            })
            .collect();
        let daily_return_df = DataFrame::new_infer_height(vec![
            Series::new("date".into(), dr_dates)
                .cast(&DataType::Date)
                .map_err(WbtError::Polars)?
                .into_column(),
            Series::new("total".into(), daily_totals.totals.clone()).into_column(),
        ])
        .map_err(WbtError::Polars)?;

        self.daily_return_cache = None;
        self.dailys_cache = None;
        self.pairs_cache = None;
        self.agg_pairs_cache = None;
        self.holding_segments = None;
        self.direction_returns = (long_returns, short_returns);
        self.weight_prefix = Vec::with_capacity(daily_totals.weight_count_dates.len() + 1);
        let mut counts = [0u64; 3];
        self.weight_prefix.push(counts);
        for i in 0..daily_totals.weight_count_dates.len() {
            counts[0] += daily_totals.long_count_per_day[i];
            counts[1] += daily_totals.short_count_per_day[i];
            counts[2] += daily_totals.weight_rows_per_day[i];
            self.weight_prefix.push(counts);
        }
        self.pair_runs.clear();
        let mut start = 0;
        for block in pairs_soa.sym_ids.chunk_by(|a, b| a == b) {
            self.pair_runs.push(start..start + block.len());
            start += block.len();
        }
        self.weight_type = Some(weight_type);
        self.yearly_days = yearly_days;
        self.dailys_soa = Some(dailys_soa);
        self.pairs_soa = Some(pairs_soa);

        self.report = Some(Report {
            symbols: symbols_report,
            daily_return: daily_return_df,
            stats,
            symbol_dict,
            daily_totals,
            long_stats,
            short_stats,
        });

        Ok(())
    }

    // -----------------------------------------------------------------------
    // segment_stats
    // -----------------------------------------------------------------------

    /// 对指定日期范围 [sdt, edt] 做分段统计。
    /// kind: "多空" | "多头" | "空头"
    pub fn segment_stats(
        &self,
        sdt: Option<i32>,
        edt: Option<i32>,
        kind: &str,
    ) -> Result<HashMap<String, Value>, WbtError> {
        let pairs_soa = self
            .pairs_soa
            .as_ref()
            .ok_or_else(|| WbtError::NoneValue("pairs_soa not computed yet".into()))?;
        let report = self
            .report
            .as_ref()
            .ok_or_else(|| WbtError::NoneValue("report not computed yet".into()))?;
        let daily_totals = &report.daily_totals;

        let actual_sdt = sdt.unwrap_or(daily_totals.start_date_key);
        let actual_edt = edt.unwrap_or(daily_totals.end_date_key);

        let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
        let days = |key: i32| {
            chrono::NaiveDate::from_ymd_opt(
                key / 10000,
                (key / 100 % 100) as u32,
                (key % 100) as u32,
            )
            .filter(|_| (1..=9999).contains(&(key / 10000)))
            .map(|d| (d - epoch).num_days() as i32)
            .ok_or_else(|| WbtError::InvalidInput(format!("invalid date: {key}")))
        };
        // Display return dates as before. An omitted bound must not exclude the
        // initial position or single-bar symbols without a return on that date.
        let start = sdt.map(days).transpose()?.unwrap_or(i32::MIN);
        let end = edt.map(days).transpose()?.unwrap_or(i32::MAX);
        let dates = &daily_totals.date_keys;
        let lo = dates.partition_point(|&v| v < actual_sdt);
        let hi = dates.partition_point(|&v| v <= actual_edt).max(lo);
        let (trade_dir, returns) = match kind {
            "多头" => (TradeDir::Long, &self.direction_returns.0),
            "空头" => (TradeDir::Short, &self.direction_returns.1),
            "多空" => (TradeDir::LongShort, &daily_totals.totals),
            _ => {
                return Err(WbtError::InvalidInput(
                    "kind must be 多空, 多头 or 空头".into(),
                ));
            }
        };

        // Per-day weight row counts → long/short rate within [actual_sdt, actual_edt].
        // `weight_count_dates` is sorted ascending and decoupled from `date_keys`
        // (which may exclude the first bar of each symbol).
        let wt_dates = &daily_totals.weight_count_dates;
        let start_idx = wt_dates.partition_point(|&dk| dk < sdt.unwrap_or(i32::MIN));
        let end_idx = wt_dates.partition_point(|&dk| dk <= edt.unwrap_or(i32::MAX));
        let before = self.weight_prefix[start_idx];
        let after = self.weight_prefix[end_idx.max(start_idx)];
        let [seg_long_count, seg_short_count, seg_weight_rows] =
            std::array::from_fn(|i| after[i] - before[i]);
        let (long_rate, short_rate) = if seg_weight_rows > 0 {
            let lr = (seg_long_count as f64 / seg_weight_rows as f64).round_to_4_digit();
            let sr = (seg_short_count as f64 / seg_weight_rows as f64).round_to_4_digit();
            match kind {
                "多头" => (lr, 0.0),
                "空头" => (0.0, sr),
                _ => (lr, sr),
            }
        } else {
            (0.0, 0.0)
        };

        let mut stats = build_stats_dict(
            &dates[lo..hi],
            &returns[lo..hi],
            pairs_soa,
            matching_rows(pairs_soa, &self.pair_runs, start, end),
            self.digits,
            trade_dir,
            self.yearly_days,
            long_rate,
            short_rate,
            self.symbols.len(),
        )?;
        stats.insert(
            "开始日期".into(),
            json!(date_key_to_naive_date(actual_sdt).to_string()),
        );
        stats.insert(
            "结束日期".into(),
            json!(date_key_to_naive_date(actual_edt).to_string()),
        );
        Ok(stats)
    }

    // -----------------------------------------------------------------------
    // long_alpha_stats
    // -----------------------------------------------------------------------

    /// 波动率调整后的多头超额收益统计
    pub fn long_alpha_stats(&self) -> Result<HashMap<String, Value>, WbtError> {
        let report = self
            .report
            .as_ref()
            .ok_or_else(|| WbtError::NoneValue("report not computed yet".into()))?;
        let daily_totals = &report.daily_totals;
        let yearly_days = self.yearly_days;

        let long_returns = &self.direction_returns.0;
        let bench_returns = &daily_totals.benchmark_means;

        let yd_sqrt = (yearly_days as f64).sqrt();
        let long_vol = std_inline(long_returns) * yd_sqrt;
        let bench_vol = std_inline(bench_returns) * yd_sqrt;

        // If either vol is near zero, return default zeros
        if long_vol < 1e-12 || bench_vol < 1e-12 {
            let dp = daily_performance(&[], None)?;
            let pwr = period_win_rates(&[], &[], yearly_days as i64);
            let mut m = HashMap::new();
            m.insert("绝对收益".into(), json!(dp.absolute_return));
            m.insert("年化收益".into(), json!(dp.annual_returns));
            m.insert("夏普比率".into(), json!(dp.sharpe_ratio));
            m.insert("卡玛比率".into(), json!(dp.calmar_ratio));
            m.insert("新高占比".into(), json!(dp.new_high_ratio));
            m.insert("日胜率".into(), json!(dp.daily_win_rate));
            m.insert("周胜率".into(), json!(pwr.week));
            m.insert("月胜率".into(), json!(pwr.month));
            m.insert("季胜率".into(), json!(pwr.quarter));
            m.insert("年胜率".into(), json!(pwr.year));
            m.insert("最大回撤".into(), json!(dp.max_drawdown));
            m.insert("年化波动率".into(), json!(dp.annual_volatility));
            m.insert("下行波动率".into(), json!(dp.downside_volatility));
            m.insert("新高间隔".into(), json!(dp.new_high_interval));
            return Ok(m);
        }

        let target_vol = 0.20;
        let long_scale = target_vol / long_vol;
        let bench_scale = target_vol / bench_vol;

        let alpha_daily: Vec<f64> = long_returns
            .iter()
            .zip(bench_returns.iter())
            .map(|(&lr, &br)| lr * long_scale - br * bench_scale)
            .collect();

        let dp = daily_performance(&alpha_daily, Some(yearly_days))?;
        let pwr = period_win_rates(&daily_totals.date_keys, &alpha_daily, yearly_days as i64);

        let mut m = HashMap::new();
        m.insert("绝对收益".into(), json!(dp.absolute_return));
        m.insert("年化收益".into(), json!(dp.annual_returns));
        m.insert("夏普比率".into(), json!(dp.sharpe_ratio));
        m.insert("卡玛比率".into(), json!(dp.calmar_ratio));
        m.insert("新高占比".into(), json!(dp.new_high_ratio));
        m.insert("日胜率".into(), json!(dp.daily_win_rate));
        m.insert("周胜率".into(), json!(pwr.week));
        m.insert("月胜率".into(), json!(pwr.month));
        m.insert("季胜率".into(), json!(pwr.quarter));
        m.insert("年胜率".into(), json!(pwr.year));
        m.insert("最大回撤".into(), json!(dp.max_drawdown));
        m.insert("年化波动率".into(), json!(dp.annual_volatility));
        m.insert("下行波动率".into(), json!(dp.downside_volatility));
        m.insert("新高间隔".into(), json!(dp.new_high_interval));
        Ok(m)
    }

    // -----------------------------------------------------------------------
    // is_good_strategy
    // -----------------------------------------------------------------------

    /// 判定策略能不能搞。
    ///
    /// 业务口径与可调参数见 [`crate::core::is_good_strategy`] 模块文档。
    /// 必须先调用 [`Self::backtest`]；否则返回 [`WbtError::NoneValue`]。
    #[allow(clippy::too_many_arguments)]
    pub fn is_good_strategy(
        &self,
        mode: &str,
        target_vol: f64,
        max_dd_threshold: f64,
        max_alpha_dd_threshold: f64,
        min_full_sharpe: f64,
        min_year_days: usize,
        recent_days: usize,
        min_history_days: usize,
    ) -> Result<HashMap<String, Value>, WbtError> {
        use crate::core::is_good_strategy::{Mode, judge};

        let parsed_mode = match mode {
            "history" => Mode::History,
            "recent" => Mode::Recent,
            other => {
                return Err(WbtError::InvalidInput(format!(
                    "invalid mode {other:?}; expected 'history' or 'recent'"
                )));
            }
        };

        let report = self
            .report
            .as_ref()
            .ok_or_else(|| WbtError::NoneValue("report not computed yet".into()))?;
        let daily_totals = &report.daily_totals;
        let long_returns = &self.direction_returns.0;

        judge(
            parsed_mode,
            &daily_totals.date_keys,
            &daily_totals.totals,
            &daily_totals.benchmark_means,
            long_returns,
            self.yearly_days,
            target_vol,
            max_dd_threshold,
            max_alpha_dd_threshold,
            min_full_sharpe,
            min_year_days,
            recent_days,
            min_history_days,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_dataframe() -> DataFrame {
        let n = 20;
        let dates: Vec<String> = (0..10)
            .flat_map(|d| {
                vec![
                    format!("2024-01-{:02} 09:30:00", d + 1),
                    format!("2024-01-{:02} 09:30:00", d + 1),
                ]
            })
            .collect();
        let symbols: Vec<&str> = (0..10).flat_map(|_| vec!["SYM_A", "SYM_B"]).collect();
        let weights: Vec<f64> = (0..n)
            .map(|i| {
                let cycle = (i / 2) as f64;
                if i % 2 == 0 {
                    (cycle * 0.1 - 0.2).clamp(-1.0, 1.0)
                } else {
                    (-cycle * 0.15 + 0.3).clamp(-1.0, 1.0)
                }
            })
            .collect();
        let prices: Vec<f64> = (0..n)
            .map(|i| 100.0 + (i as f64) * 0.5 + ((i as f64) * 0.7).sin())
            .collect();

        df! {
            "dt" => dates,
            "symbol" => symbols,
            "weight" => weights,
            "price" => prices
        }
        .unwrap()
    }

    #[test]
    fn alpha_uses_portfolio_total_ts_cs() {
        for sparse in [false, true] {
            for mode in [WeightType::TS, WeightType::CS] {
                let (mut wb, expected) = aggregation_example(mode, sparse);
                let totals = wb
                    .daily_return_df()
                    .unwrap()
                    .column("total")
                    .unwrap()
                    .f64()
                    .unwrap();
                for (actual, expected) in totals.into_no_null_iter().zip(&expected) {
                    assert!((actual - expected).abs() < 1e-12);
                }
                let alpha = wb.alpha_df().unwrap();
                let strategy = alpha.column("策略").unwrap().f64().unwrap();
                let benchmark = alpha.column("基准").unwrap().f64().unwrap();
                let excess = alpha.column("超额").unwrap().f64().unwrap();
                let bench_expected = [-0.15, 0.1, 0.1, if sparse { -0.1 } else { -0.15 }, 0.1, 0.1];
                for i in 0..6 {
                    assert!(
                        (strategy.get(i).unwrap() - expected[i]).abs() < 1e-12,
                        "{mode}: day {i}"
                    );
                    assert!((benchmark.get(i).unwrap() - bench_expected[i]).abs() < 1e-12);
                    assert!(
                        (excess.get(i).unwrap() - (expected[i] - bench_expected[i])).abs() < 1e-12
                    );
                }
            }
        }
    }

    #[test]
    fn review_uses_portfolio_total_ts_cs() {
        for sparse in [false, true] {
            for mode in [WeightType::TS, WeightType::CS] {
                let (wb, expected) = aggregation_example(mode, sparse);
                let history = wb
                    .is_good_strategy("history", 0.2, 0.3, 0.3, 0.5, 1, 4, 0)
                    .unwrap();
                let years = history["yearly_metrics"].as_array().unwrap();
                assert_eq!(years.len(), 2);
                for (i, year) in years.iter().enumerate() {
                    let expected: f64 = expected[i * 3..(i + 1) * 3].iter().sum();
                    assert!(
                        (year["abs_return"].as_f64().unwrap() - expected).abs() < 1e-12,
                        "{mode}: year {i}"
                    );
                }
                let recent = wb
                    .is_good_strategy("recent", 0.2, 0.3, 0.3, 0.5, 1, 4, 0)
                    .unwrap();
                assert!(
                    (recent["recent_abs_return"].as_f64().unwrap()
                        - expected[2..].iter().sum::<f64>())
                    .abs()
                        < 1e-12
                );
            }
        }
    }

    fn aggregation_example(mode: WeightType, sparse: bool) -> (WeightBacktest, Vec<f64>) {
        let dates = [
            "2023-12-28 09:00:00",
            "2023-12-29 09:00:00",
            "2023-12-30 09:00:00",
            "2023-12-31 09:00:00",
            "2024-01-01 09:00:00",
            "2024-01-02 09:00:00",
            "2024-01-03 09:00:00",
        ];
        let b_len = if sparse { 2 } else { 7 };
        let df = df! {
            "dt" => dates.iter().chain(dates[..b_len].iter()).copied().collect::<Vec<_>>(),
            "symbol" => [vec!["A"; 7], vec!["B"; b_len]].concat(),
            "weight" => vec![0.5; 7 + b_len],
            "price" => [&[100.0, 90.0, 99.0, 108.9, 98.01, 107.811, 118.5921][..], &[100.0, 80.0, 88.0, 96.8, 77.44, 85.184, 93.7024][..b_len]].concat(),
        }.unwrap();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0)).unwrap();
        wb.backtest(Some(1), mode, 252).unwrap();
        let expected = if sparse {
            if mode == WeightType::TS {
                vec![-0.075, 0.05, 0.05, -0.05, 0.05, 0.05]
            } else {
                vec![-0.15, 0.05, 0.05, -0.05, 0.05, 0.05]
            }
        } else if mode == WeightType::TS {
            vec![-0.075, 0.05, 0.05, -0.075, 0.05, 0.05]
        } else {
            vec![-0.15, 0.1, 0.1, -0.15, 0.1, 0.1]
        };
        (wb, expected)
    }

    #[test]
    fn backtest_full_flow_ts() {
        let df = make_test_dataframe();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();

        let abs_ret = {
            let report = wb.report.as_ref().unwrap();
            // 2 symbols
            assert_eq!(report.symbol_dict.len(), 2);
            assert!(report.symbol_dict.contains(&"SYM_A".to_string()));
            assert!(report.symbol_dict.contains(&"SYM_B".to_string()));
            assert_eq!(report.stats.symbols_count, 2);

            // long_rate + short_rate should be <= 1.0 and >= 0.0
            assert!(report.stats.long_rate >= 0.0 && report.stats.long_rate <= 1.0);
            assert!(report.stats.short_rate >= 0.0 && report.stats.short_rate <= 1.0);

            // New fields exist (trade_count is f64, restored by weight digits)
            let _ = report.stats.trade_count;
            assert!(report.stats.annual_trade_count >= 0.0);

            // long_stats and short_stats populated
            assert!(report.long_stats.contains_key("年化收益"));
            assert!(report.short_stats.contains_key("年化收益"));

            report.stats.daily_performance.absolute_return
        };

        let daily_return = wb.daily_return_df().unwrap();
        // daily_return should expose per-symbol daily returns plus total
        assert_eq!(daily_return.width(), 4);
        assert!(daily_return.column("SYM_A").is_ok());
        assert!(daily_return.column("SYM_B").is_ok());
        assert!(daily_return.height() > 0);
        let sym_a: Vec<f64> = daily_return
            .column("SYM_A")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        let sym_b: Vec<f64> = daily_return
            .column("SYM_B")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        let total: Vec<f64> = daily_return
            .column("total")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        for i in 0..total.len() {
            assert!(
                (total[i] - (sym_a[i] + sym_b[i]) / 2.0).abs() < 1e-10,
                "total[{i}] should equal mean(symbol returns)"
            );
        }
        // total column values should sum to absolute_return (within rounding)
        let total_sum: f64 = daily_return
            .column("total")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap()
            .sum()
            .unwrap();
        assert!(
            (total_sum - abs_ret).abs() < 0.01,
            "daily total sum {total_sum} should ≈ absolute_return {abs_ret}"
        );

        // dailys_df should have 15 columns and rows = days * symbols
        let dailys = wb.dailys_df().unwrap();
        assert_eq!(dailys.width(), 15);
        assert!(dailys.height() > 0);

        // alpha should have 4 columns and same rows as daily_return
        let alpha = wb.alpha_df().unwrap();
        assert_eq!(alpha.width(), 4);
        // alpha excess = strategy - benchmark
        let excess: Vec<f64> = alpha
            .column("超额")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        let strategy: Vec<f64> = alpha
            .column("策略")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        let benchmark: Vec<f64> = alpha
            .column("基准")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        for i in 0..excess.len() {
            assert!(
                (excess[i] - (strategy[i] - benchmark[i])).abs() < 1e-10,
                "alpha excess[{i}] should equal strategy - benchmark"
            );
        }
    }

    #[test]
    fn backtest_full_flow_cs() {
        let df = make_test_dataframe();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::CS, 252).unwrap();
        let report = wb.report.as_ref().unwrap();
        assert_eq!(report.stats.symbols_count, 2);
        // CS mode: total = sum (not mean), so daily values should differ from TS
        assert!(report.daily_return.height() > 0);
    }

    #[test]
    fn backtest_ts_vs_cs_differ() {
        let df1 = make_test_dataframe();
        let df2 = make_test_dataframe();
        let mut wb_ts = WeightBacktest::new(df1, 2, Some(0.0002)).unwrap();
        let mut wb_cs = WeightBacktest::new(df2, 2, Some(0.0002)).unwrap();
        wb_ts.backtest(Some(1), WeightType::TS, 252).unwrap();
        wb_cs.backtest(Some(1), WeightType::CS, 252).unwrap();
        let ts_total = &wb_ts.report.as_ref().unwrap().daily_return;
        let cs_total = &wb_cs.report.as_ref().unwrap().daily_return;
        assert_ne!(
            ts_total
                .column("total")
                .unwrap()
                .as_materialized_series()
                .f64()
                .unwrap()
                .sum(),
            cs_total
                .column("total")
                .unwrap()
                .as_materialized_series()
                .f64()
                .unwrap()
                .sum(),
        );
    }

    #[test]
    fn backtest_pairs_df() {
        let df = make_test_dataframe();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();
        let pairs = wb.pairs_df().unwrap().unwrap();
        assert!(pairs.height() > 0);
        assert!(pairs.column("symbol").is_ok());
        assert!(pairs.column("交易方向").is_ok());
    }

    #[test]
    fn segment_stats_full_range() {
        let df = make_test_dataframe();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();
        // Full range segment should produce valid stats
        let stats = wb.segment_stats(None, None, "多空").unwrap();
        assert!(stats.contains_key("年化收益"));
        assert!(stats.contains_key("交易次数"));
    }

    #[test]
    fn segment_stats_long_only() {
        let df = make_test_dataframe();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();
        let stats = wb.segment_stats(None, None, "多头").unwrap();
        assert!(stats.contains_key("年化收益"));
    }

    /// segment_stats must include 多头占比 / 空头占比 / 品种数量 for every kind,
    /// and the per-day count vec must sum to the global counts.
    #[test]
    fn segment_stats_contains_long_short_rate() {
        let df = make_test_dataframe();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();

        let n_symbols = wb.report.as_ref().unwrap().symbol_dict.len() as i64;
        for kind in ["多空", "多头", "空头"] {
            let stats = wb.segment_stats(None, None, kind).unwrap();
            for key in ["多头占比", "空头占比", "品种数量"] {
                assert!(
                    stats.contains_key(key),
                    "segment_stats(kind={kind}) missing {key}"
                );
            }
            let lr = stats["多头占比"].as_f64().unwrap();
            let sr = stats["空头占比"].as_f64().unwrap();
            assert!((0.0..=1.0).contains(&lr), "多头占比 out of [0,1]: {lr}");
            assert!((0.0..=1.0).contains(&sr), "空头占比 out of [0,1]: {sr}");
            assert!(lr + sr <= 1.0 + 1e-9, "多头+空头 > 1: {lr}+{sr}");
            assert_eq!(stats["品种数量"].as_i64().unwrap(), n_symbols);
        }

        // kind 单边视图必须把反向占比置 0
        let long_only = wb.segment_stats(None, None, "多头").unwrap();
        assert_eq!(long_only["空头占比"].as_f64().unwrap(), 0.0);
        assert!(long_only["多头占比"].as_f64().unwrap() > 0.0);

        let short_only = wb.segment_stats(None, None, "空头").unwrap();
        assert_eq!(short_only["多头占比"].as_f64().unwrap(), 0.0);
        assert!(short_only["空头占比"].as_f64().unwrap() > 0.0);

        // long_stats / short_stats 同样遵循单边语义
        let report = wb.report.as_ref().unwrap();
        assert_eq!(report.long_stats["空头占比"].as_f64().unwrap(), 0.0);
        assert_eq!(report.short_stats["多头占比"].as_f64().unwrap(), 0.0);

        // 独立的每日计数向量必须与全局计数累计相等
        let dt = &wb.report.as_ref().unwrap().daily_totals;
        let sum_long: u64 = dt.long_count_per_day.iter().sum();
        let sum_short: u64 = dt.short_count_per_day.iter().sum();
        let sum_total: u64 = dt.weight_rows_per_day.iter().sum();
        assert_eq!(sum_long, dt.long_count);
        assert_eq!(sum_short, dt.short_count);
        assert_eq!(sum_total, dt.total_weight_rows);
        assert_eq!(
            dt.weight_count_dates.len(),
            dt.weight_rows_per_day.len(),
            "weight_count_dates length must match counts vec"
        );
    }

    #[test]
    fn long_alpha_stats_runs() {
        let df = make_test_dataframe();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();
        let alpha = wb.long_alpha_stats().unwrap();
        assert!(alpha.contains_key("年化收益"));
        assert!(alpha.contains_key("周胜率"));
    }

    #[test]
    fn weight_backtest_is_good_strategy_history_end_to_end() {
        let df = make_test_dataframe();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();

        let r = wb
            .is_good_strategy("history", 0.20, 0.20, 0.30, 0.5, 120, 252, 60)
            .expect("is_good_strategy history should succeed after backtest");
        assert_eq!(r.get("mode").and_then(|v| v.as_str()), Some("history"));
        assert!(r.get("is_good").and_then(|v| v.as_bool()).is_some());
        assert!(r.contains_key("yearly_metrics"));
        assert!(r.contains_key("cond_yearly_passed"));
        assert!(r.contains_key("complete_year_count"));
        // 全样本两道硬门已恢复返回对应 key。
        assert!(r.contains_key("history_alpha_max_drawdown"));
        assert!(r.contains_key("cond_history_dd_passed"));
        assert!(r.contains_key("history_alpha_sharpe"));
        assert!(r.contains_key("cond_history_sharpe_passed"));
    }

    #[test]
    fn weight_backtest_is_good_strategy_recent_end_to_end() {
        let df = make_test_dataframe();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();

        let r = wb
            .is_good_strategy("recent", 0.20, 0.20, 0.30, 0.5, 120, 252, 60)
            .expect("is_good_strategy recent should succeed after backtest");
        assert_eq!(r.get("mode").and_then(|v| v.as_str()), Some("recent"));
        assert!(r.contains_key("recent_abs_return"));
        assert!(r.contains_key("recent_alpha_max_drawdown"));
        assert!(r.contains_key("history_alpha_max_drawdown_excl_recent"));
        assert!(r.contains_key("history_window_empty"));
    }

    #[test]
    fn weight_backtest_is_good_strategy_returns_err_when_not_backtested() {
        let df = make_test_dataframe();
        let wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        let r = wb.is_good_strategy("history", 0.20, 0.20, 0.30, 0.5, 120, 252, 60);
        assert!(
            r.is_err(),
            "should error when backtest() has not been called"
        );
    }

    #[test]
    fn weight_backtest_is_good_strategy_rejects_invalid_mode() {
        let df = make_test_dataframe();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();
        let r = wb.is_good_strategy("xxx", 0.20, 0.20, 0.30, 0.5, 120, 252, 60);
        assert!(r.is_err(), "should error on invalid mode");
        let msg = format!("{}", r.unwrap_err());
        assert!(
            msg.contains("xxx") || msg.contains("invalid mode"),
            "msg: {msg}"
        );
    }

    #[test]
    fn yearly_days_stored() {
        let df = make_test_dataframe();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        assert_eq!(wb.yearly_days, 252); // default
        wb.backtest(Some(1), WeightType::TS, 365).unwrap();
        assert_eq!(wb.yearly_days, 365);
    }

    /// CS mode: total column = sum (not mean) of per-symbol columns for each row.
    #[test]
    fn backtest_cs_mode_total_is_sum() {
        // Build a 2-symbol, 5-day DataFrame with known weights and prices
        let dates: Vec<String> = (0..5)
            .flat_map(|d| {
                vec![
                    format!("2024-01-{:02} 09:30:00", d + 1),
                    format!("2024-01-{:02} 09:30:00", d + 1),
                ]
            })
            .collect();
        let symbols: Vec<&str> = (0..5).flat_map(|_| vec!["A", "B"]).collect();
        let weights: Vec<f64> = (0..10)
            .map(|i| if i % 2 == 0 { 0.3 } else { -0.2 })
            .collect();
        let prices: Vec<f64> = (0..10)
            .map(|i| {
                if i % 2 == 0 {
                    100.0 + (i / 2) as f64 * 0.5
                } else {
                    150.0 - (i / 2) as f64 * 0.3
                }
            })
            .collect();

        let df = df! {
            "dt" => dates,
            "symbol" => symbols,
            "weight" => weights,
            "price" => prices
        }
        .unwrap();

        let mut wb = WeightBacktest::new(df, 2, Some(0.0)).unwrap();
        wb.backtest(Some(1), WeightType::CS, 252).unwrap();

        let dr = wb.daily_return_df().unwrap();
        let sym_a: Vec<Option<f64>> = dr
            .column("A")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap()
            .into_iter()
            .collect();
        let sym_b: Vec<Option<f64>> = dr
            .column("B")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap()
            .into_iter()
            .collect();
        let total: Vec<Option<f64>> = dr
            .column("total")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap()
            .into_iter()
            .collect();

        for i in 0..total.len() {
            let a = sym_a[i].unwrap_or(0.0);
            let b = sym_b[i].unwrap_or(0.0);
            let t = total[i].unwrap_or(0.0);
            assert!(
                (t - (a + b)).abs() < 1e-10,
                "CS mode: total[{i}]={t} should equal A[{i}]({a}) + B[{i}]({b})"
            );
        }
    }

    #[test]
    fn invalid_segment_kind_and_calendar_keys_are_rejected() {
        let mut wb = WeightBacktest::new(make_test_dataframe(), 2, None).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();
        assert!(wb.segment_stats(None, None, "invalid_kind").is_err());
        assert!(wb.segment_stats(Some(20240230), None, "多空").is_err());
    }

    #[test]
    fn all_single_bar_symbols_keep_input_date_with_empty_returns() {
        let df = df! {
            "dt" => &["2024-01-02 09:30:00", "2024-01-02 09:30:00"],
            "symbol" => &["A", "B"],
            "weight" => &[0.5_f64, -0.5_f64],
            "price" => &[100.0_f64, 200.0_f64]
        }
        .unwrap();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();

        let report = wb.report.as_ref().unwrap();
        assert_eq!(report.daily_return.height(), 0);
        assert_eq!(report.stats.start_date.to_string(), "2024-01-02");
        assert_eq!(report.stats.end_date.to_string(), "2024-01-02");
    }

    #[test]
    fn stats_start_date_matches_first_daily_return_when_returns_exist() {
        let df = df! {
            "dt" => &["2024-01-02 09:30:00", "2024-01-03 09:30:00"],
            "symbol" => &["A", "A"],
            "weight" => &[0.5_f64, 0.5_f64],
            "price" => &[100.0_f64, 101.0_f64]
        }
        .unwrap();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();

        let report = wb.report.as_ref().unwrap();
        let first_daily_date = report
            .daily_return
            .column("date")
            .unwrap()
            .as_materialized_series()
            .date()
            .unwrap()
            .as_date_iter()
            .next()
            .flatten()
            .expect("daily_return contains a first date");
        assert_eq!(report.stats.start_date, first_daily_date);
        assert_eq!(first_daily_date.to_string(), "2024-01-03");
    }

    #[test]
    fn stats_and_default_segment_dates_match_daily_returns_without_trailing_single_bar() {
        let df = df! {
            "dt" => &[
                "2024-01-02 09:30:00",
                "2024-01-03 09:30:00",
                "2024-01-04 09:30:00",
            ],
            "symbol" => &["A", "A", "B"],
            "weight" => &[0.5_f64, 0.5_f64, 0.5_f64],
            "price" => &[100.0_f64, 101.0_f64, 200.0_f64]
        }
        .unwrap();
        let mut wb = WeightBacktest::new(df, 2, Some(0.0002)).unwrap();
        wb.backtest(Some(1), WeightType::TS, 252).unwrap();

        let report = wb.report.as_ref().unwrap();
        let daily_dates: Vec<_> = report
            .daily_return
            .column("date")
            .unwrap()
            .as_materialized_series()
            .date()
            .unwrap()
            .as_date_iter()
            .flatten()
            .collect();
        assert_eq!(daily_dates.len(), 1);
        assert_eq!(daily_dates[0].to_string(), "2024-01-03");
        assert_eq!(report.stats.start_date, daily_dates[0]);
        assert_eq!(report.stats.end_date, daily_dates[0]);

        let segment = wb.segment_stats(None, None, "多空").unwrap();
        assert_eq!(segment["开始日期"].as_str(), Some("2024-01-03"));
        assert_eq!(segment["结束日期"].as_str(), Some("2024-01-03"));
    }
}
