use crate::core::errors::WbtError;
use crate::core::native_engine::PairsSoA;
use crate::core::trade_dir::TradeDir;
use crate::core::utils::RoundToNthDigit;
use serde::Serialize;

#[derive(Clone, Serialize)]
pub struct EvaluatePairs {
    /// 交易方向
    pub trade_direction: TradeDir,
    /// 交易次数
    pub trade_count: f64,
    /// 累计收益
    pub total_profit: f64,
    /// 单笔收益
    pub single_trade_profit: f64,
    /// 盈利次数
    pub win_trade_count: f64,
    /// 累计盈利
    pub sum_win: f64,
    /// 单笔盈利
    pub win_one: f64,
    /// 亏损次数
    pub loss_trade_count: f64,
    /// 累计亏损
    pub sum_loss: f64,
    /// 单笔亏损
    pub loss_one: f64,
    /// 交易胜率
    pub win_rate: f64,
    /// 累计盈亏比
    pub total_profit_loss_ratio: f64,
    /// 单笔盈亏比
    pub single_profit_loss_ratio: f64,
    /// 盈亏平衡点
    pub break_even_point: f64,
    /// 持仓K线数
    pub position_k_days: f64,
}

impl Default for EvaluatePairs {
    fn default() -> EvaluatePairs {
        EvaluatePairs {
            trade_direction: TradeDir::LongShort,
            trade_count: 0.0,
            total_profit: 0.0,
            single_trade_profit: 0.0,
            win_trade_count: 0.0,
            sum_win: 0.0,
            win_one: 0.0,
            loss_trade_count: 0.0,
            sum_loss: 0.0,
            loss_one: 0.0,
            win_rate: 0.0,
            total_profit_loss_ratio: 0.0,
            single_profit_loss_ratio: 0.0,
            break_even_point: 0.0,
            position_k_days: 0.0,
        }
    }
}

/// Compute break-even point from sorted (profit, count) pairs.
/// Returns the fraction of trades needed to cover losses.
fn compute_break_even_point(profit_count_pairs: &mut [(f64, f64)], trade_count: f64) -> f64 {
    profit_count_pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut sum = 0.0;
    let mut seen = 0.0;
    let mut break_even_point = 1.0;
    let mut found = false;

    for (p, c) in profit_count_pairs.iter() {
        if *c <= 0.0 {
            continue;
        }
        if !found {
            if *p <= 0.0 {
                sum += p * c;
                seen += c;
                if sum >= 0.0 {
                    break_even_point = seen / trade_count;
                    found = true;
                }
            } else {
                let need = -sum / p;
                let mut k = need.ceil();
                if k < 1.0 {
                    k = 1.0;
                }
                if k > *c {
                    k = *c;
                }
                sum += p * k;
                seen += k;
                if sum >= 0.0 {
                    break_even_point = seen / trade_count;
                    found = true;
                }
                if k < *c {
                    sum += p * (*c - k);
                    seen += *c - k;
                }
            }
        } else {
            sum += p * c;
            seen += c;
        }
    }

    if sum <= 0.0 { 1.0 } else { break_even_point }
}

/// 评估交易对性能 — 从 PairsSoA 直接读取（零 DataFrame 构建）
#[cfg(test)]
pub fn evaluate_pairs_soa(
    pairs: &PairsSoA,
    trade_dir: TradeDir,
    digits: i64,
) -> Result<EvaluatePairs, WbtError> {
    evaluate_rows(pairs, trade_dir, digits, 0..pairs.counts.len(), true)
}

/// Keep equivalent volume at the input precision; annualize before display rounding.
/// Only the full Rust report exposes the sorted break-even statistic.
pub(super) fn evaluate_rows(
    pairs: &PairsSoA,
    trade_dir: TradeDir,
    digits: i64,
    indices: impl Iterator<Item = usize>,
    break_even: bool,
) -> Result<EvaluatePairs, WbtError> {
    let n = pairs.profit_bps.len();
    let volume_scale = 10_f64.powi(digits as i32);
    if n == 0 {
        return Ok(EvaluatePairs::default());
    }

    let dir_filter = match trade_dir {
        TradeDir::Long => Some("多头"),
        TradeDir::Short => Some("空头"),
        TradeDir::LongShort => None,
    };

    let mut trade_count = 0.0f64;
    let mut win_trade_count = 0.0f64;
    let mut sum_win = 0.0f64;
    let mut sum_loss = 0.0f64;
    let mut raw_trade_count = 0.0f64;
    let mut raw_win_trade_count = 0.0f64;
    let mut raw_loss_trade_count = 0.0f64;
    let mut sum_hold_bars = 0.0f64;
    let mut profit_count_pairs: Vec<(f64, f64)> =
        Vec::with_capacity(if break_even { n } else { 0 });

    for i in indices {
        // 方向过滤
        if let Some(filter_str) = dir_filter
            && pairs.dirs[i] != filter_str
        {
            continue;
        }

        let p = pairs.profit_bps[i];
        let raw_count = pairs.counts[i] as f64;
        if raw_count <= 0.0 {
            continue;
        }
        let count = raw_count / volume_scale;

        trade_count += count;
        raw_trade_count += raw_count;

        if p >= 0.0 {
            win_trade_count += count;
            raw_win_trade_count += raw_count;
            sum_win += p * raw_count;
        } else {
            raw_loss_trade_count += raw_count;
            sum_loss += p * raw_count;
        }

        sum_hold_bars += (pairs.hold_bars[i] as f64) * raw_count;
        if break_even {
            profit_count_pairs.push((p, raw_count));
        }
    }

    if trade_count <= 0.0 {
        return Ok(EvaluatePairs::default());
    }

    let position_k_days = sum_hold_bars / raw_trade_count;
    let win_one = if raw_win_trade_count > 0.0 {
        sum_win / raw_win_trade_count
    } else {
        0.0
    };
    let loss_one = if raw_loss_trade_count > 0.0 {
        sum_loss / raw_loss_trade_count
    } else {
        0.0
    };
    let win_rate = win_trade_count / trade_count;

    if !sum_win.is_finite() || !sum_loss.is_finite() {
        return Err(WbtError::InvalidInput("trade profit overflow".into()));
    }
    let break_even_point = if break_even {
        compute_break_even_point(&mut profit_count_pairs, raw_trade_count)
    } else {
        0.0
    };

    let total_profit_loss_ratio = if sum_loss == 0.0 {
        0.0
    } else {
        sum_win / sum_loss.abs()
    };
    let single_profit_loss_ratio = if loss_one == 0.0 {
        0.0
    } else {
        win_one / loss_one.abs()
    };

    Ok(EvaluatePairs {
        trade_direction: trade_dir,
        trade_count: raw_trade_count / volume_scale,
        total_profit: (sum_win + sum_loss).round_to_2_digit(),
        single_trade_profit: ((sum_win + sum_loss) / raw_trade_count).round_to_2_digit(),
        win_trade_count: raw_win_trade_count / volume_scale,
        sum_win: sum_win.round_to_2_digit(),
        win_one: win_one.round_to_4_digit(),
        loss_trade_count: raw_loss_trade_count / volume_scale,
        sum_loss: sum_loss.round_to_2_digit(),
        loss_one: loss_one.round_to_4_digit(),
        win_rate: win_rate.round_to_4_digit(),
        total_profit_loss_ratio: total_profit_loss_ratio.round_to_4_digit(),
        single_profit_loss_ratio: single_profit_loss_ratio.round_to_4_digit(),
        break_even_point: break_even_point.round_to_4_digit(),
        position_k_days: position_k_days.round_to_2_digit(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::TimeUnit;

    fn make_pairs(
        profit_bps: &[f64],
        counts: &[i64],
        hold_bars: &[i64],
        dirs: &[&'static str],
    ) -> PairsSoA {
        let n = profit_bps.len();
        PairsSoA {
            sym_ids: vec![0; n],
            dirs: dirs.to_vec(),
            open_dts: vec![0; n],
            close_dts: vec![1000; n],
            open_prices: vec![100.0; n],
            close_prices: vec![101.0; n],
            hold_bars: hold_bars.to_vec(),
            event_seqs: vec!["开多 -> 平多"; n],
            profit_bps: profit_bps.to_vec(),
            counts: counts.to_vec(),
            time_unit: TimeUnit::Milliseconds,
            symbol_dict: vec!["SYM0".into()],
        }
    }

    #[test]
    fn evaluate_empty_pairs() {
        let pairs = make_pairs(&[], &[], &[], &[]);
        let ep = evaluate_pairs_soa(&pairs, TradeDir::LongShort, 0).unwrap();
        assert_eq!(ep.trade_count, 0.0);
    }

    #[test]
    fn evaluate_all_win() {
        // profit_bps=[100, 50], counts=[1,1], hold_bars=[10, 5]
        // trade_count=2, win=2, loss=0
        // sum_win = 100*1 + 50*1 = 150, win_one = 150/2 = 75
        // total_profit = 150, single_trade_profit = 75
        // position_k_days = (10*1 + 5*1) / 2 = 7.5
        let pairs = make_pairs(&[100.0, 50.0], &[1, 1], &[10, 5], &["多头", "多头"]);
        let ep = evaluate_pairs_soa(&pairs, TradeDir::LongShort, 0).unwrap();
        assert_eq!(ep.trade_count, 2.0);
        assert_eq!(ep.win_trade_count, 2.0);
        assert_eq!(ep.loss_trade_count, 0.0);
        assert_eq!(ep.win_rate, 1.0);
        assert_eq!(ep.total_profit, 150.0);
        assert_eq!(ep.single_trade_profit, 75.0);
        assert_eq!(ep.sum_win, 150.0);
        assert_eq!(ep.win_one, 75.0);
        assert_eq!(ep.position_k_days, 7.5);
        // no loss => loss_one=0, profit_loss_ratio=0 (sum_loss=0)
        assert_eq!(ep.sum_loss, 0.0);
        assert_eq!(ep.total_profit_loss_ratio, 0.0);
    }

    #[test]
    fn evaluate_all_loss() {
        // profit_bps=[-100, -50], counts=[1,1], hold_bars=[10, 5]
        // loss_count=2, sum_loss = -100 + -50 = -150
        // loss_one = -150/2 = -75
        let pairs = make_pairs(&[-100.0, -50.0], &[1, 1], &[10, 5], &["空头", "空头"]);
        let ep = evaluate_pairs_soa(&pairs, TradeDir::LongShort, 0).unwrap();
        assert_eq!(ep.trade_count, 2.0);
        assert_eq!(ep.loss_trade_count, 2.0);
        assert_eq!(ep.win_rate, 0.0);
        assert_eq!(ep.sum_loss, -150.0);
        assert_eq!(ep.loss_one, -75.0);
        assert_eq!(ep.total_profit, -150.0);
        assert_eq!(ep.single_trade_profit, -75.0);
    }

    #[test]
    fn evaluate_mixed() {
        // profit_bps=[100, -50, 200], counts=[2,1,3], hold_bars=[10,5,20]
        // trade_count = 2+1+3 = 6
        // win: 100*2=200 + 200*3=600 => sum_win=800, win_count=5
        // loss: -50*1=-50 => sum_loss=-50, loss_count=1
        // total_profit = 800-50 = 750
        // single_trade_profit = 750/6 = 125.0
        // win_rate = 5/6 = 0.8333
        // win_one = 800/5 = 160.0
        // loss_one = -50/1 = -50.0
        // total_plr = 800/50 = 16.0
        // single_plr = 160/50 = 3.2
        // position_k_days = (10*2 + 5*1 + 20*3) / 6 = 85/6 = 14.17
        let pairs = make_pairs(
            &[100.0, -50.0, 200.0],
            &[2, 1, 3],
            &[10, 5, 20],
            &["多头", "空头", "多头"],
        );
        let ep = evaluate_pairs_soa(&pairs, TradeDir::LongShort, 0).unwrap();
        assert_eq!(ep.trade_count, 6.0);
        assert_eq!(ep.win_trade_count, 5.0);
        assert_eq!(ep.loss_trade_count, 1.0);
        assert_eq!(ep.win_rate, 0.8333);
        assert_eq!(ep.total_profit, 750.0);
        assert_eq!(ep.single_trade_profit, 125.0);
        assert_eq!(ep.sum_win, 800.0);
        assert_eq!(ep.win_one, 160.0);
        assert_eq!(ep.sum_loss, -50.0);
        assert_eq!(ep.loss_one, -50.0);
        assert_eq!(ep.total_profit_loss_ratio, 16.0);
        assert_eq!(ep.single_profit_loss_ratio, 3.2);
        assert_eq!(ep.position_k_days, 14.17);
    }

    #[test]
    fn evaluate_direction_filter_long() {
        let pairs = make_pairs(&[100.0, -50.0], &[1, 1], &[10, 5], &["多头", "空头"]);
        let ep = evaluate_pairs_soa(&pairs, TradeDir::Long, 0).unwrap();
        assert_eq!(ep.trade_count, 1.0);
        assert_eq!(ep.win_trade_count, 1.0);
    }

    #[test]
    fn evaluate_direction_filter_short() {
        let pairs = make_pairs(&[100.0, -50.0], &[1, 1], &[10, 5], &["多头", "空头"]);
        let ep = evaluate_pairs_soa(&pairs, TradeDir::Short, 0).unwrap();
        assert_eq!(ep.trade_count, 1.0);
        assert_eq!(ep.loss_trade_count, 1.0);
    }

    #[test]
    fn evaluate_restores_counts_by_digits_without_changing_weighted_metrics() {
        let pairs = make_pairs(&[100.0, -50.0], &[50, 25], &[10, 5], &["多头", "空头"]);
        let base = evaluate_pairs_soa(&pairs, TradeDir::LongShort, 0).unwrap();
        let scaled = evaluate_pairs_soa(&pairs, TradeDir::LongShort, 2).unwrap();

        assert_eq!(scaled.trade_count, 0.75);
        assert_eq!(scaled.win_trade_count, 0.5);
        assert_eq!(scaled.loss_trade_count, 0.25);
        assert_eq!(scaled.win_rate, base.win_rate);
        assert_eq!(scaled.single_trade_profit, base.single_trade_profit);
        assert_eq!(scaled.position_k_days, base.position_k_days);
        assert_eq!(scaled.break_even_point, base.break_even_point);
    }

    #[test]
    fn break_even_all_profit() {
        let mut pairs = vec![(100.0, 1.0), (50.0, 1.0)];
        let bep = compute_break_even_point(&mut pairs, 2.0);
        assert!(bep < 1.0);
    }

    #[test]
    fn break_even_all_loss() {
        let mut pairs = vec![(-100.0, 1.0), (-50.0, 1.0)];
        let bep = compute_break_even_point(&mut pairs, 2.0);
        assert_eq!(bep, 1.0);
    }

    /// Entries with count=0 should be skipped (defensive guard at line 74).
    #[test]
    fn break_even_zero_count_skipped() {
        // (profit, count): the zero-count entry should be ignored
        let mut pairs = vec![(100.0, 0.0), (-50.0, 1.0), (200.0, 1.0)];
        let bep = compute_break_even_point(&mut pairs, 2.0);
        // Only 2 real trades: -50 (loss) + 200 (win). Sorted: [-50, 200].
        // cumsum: [-50, 150]. First > 0 at index 1 → bep = 2/2 = 1.0
        assert_eq!(bep, 1.0);
    }
}
