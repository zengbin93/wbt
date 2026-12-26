//! Top-N drawdown analytics.
//!
//! Select one minimum per underwater interval, then rank by depth and time.
//!
//!   回撤开始 / 回撤结束 / 回撤修复 / 净值回撤 / 回撤天数 / 恢复天数 / 新高间隔
//!
//! `回撤修复` / `恢复天数` / `新高间隔` are nullable (drawdown not yet
//! recovered as of the last sample). `净值回撤` is the cumulative-return
//! delta at the valley (a non-positive f64).

use crate::core::daily_performance::calc_underwater;
use crate::core::errors::WbtError;
use anyhow::anyhow;
use chrono::NaiveDate;
use polars::{df, frame::DataFrame};

/// Identify the top-N drawdown windows in a return series.
pub fn top_drawdowns(
    returns: &[f64],
    dates: &[NaiveDate],
    top: Option<usize>,
) -> Result<DataFrame, WbtError> {
    if returns.len() != dates.len() {
        return Err(WbtError::Unexpected(anyhow!(
            "returns.len() ({}) must equal dates.len() ({})",
            returns.len(),
            dates.len()
        )));
    }
    if returns.is_empty() {
        return Err(WbtError::Unexpected(anyhow!("returns must not be empty")));
    }

    let underwater = calc_underwater(returns);
    if underwater.iter().any(|x| !x.is_finite()) || returns.iter().any(|x| !x.is_finite()) {
        return Err(WbtError::InvalidInput(
            "returns and cumulative returns must be finite".into(),
        ));
    }
    let spans = drawdown_spans(&underwater, top.unwrap_or(10));
    let top = spans.len();
    let mut drawdown_start_dates = Vec::with_capacity(top);
    let mut drawdown_end_dates = Vec::with_capacity(top);
    let mut drawdowns = Vec::with_capacity(top);
    let mut drawdown_days = Vec::with_capacity(top);
    let mut recovery_dates = Vec::with_capacity(top);
    let mut recovery_days = Vec::with_capacity(top);
    let mut new_high_interval = Vec::with_capacity(top);

    for (peak, valley, recovery) in spans {
        drawdown_start_dates.push(dates[peak]);
        drawdown_end_dates.push(dates[valley]);
        drawdowns.push(underwater[valley]);
        let dd_days = (dates[valley] - dates[peak]).num_days();
        drawdown_days.push(dd_days);

        if let Some(rec) = recovery {
            recovery_dates.push(Some(dates[rec]));
            let rec_days = (dates[rec] - dates[valley]).num_days();
            recovery_days.push(Some(rec_days));
            new_high_interval.push(Some(dd_days + rec_days));
        } else {
            recovery_dates.push(None);
            recovery_days.push(None);
            new_high_interval.push(None);
        }
    }

    let df = df!(
        "回撤开始" => drawdown_start_dates,
        "回撤结束" => drawdown_end_dates,
        "回撤修复" => recovery_dates,
        "净值回撤" => drawdowns,
        "回撤天数" => drawdown_days,
        "恢复天数" => recovery_days,
        "新高间隔" => new_high_interval,
    )
    .map_err(WbtError::Polars)?;
    Ok(df)
}

type Span = (usize, usize, Option<usize>);

pub(super) fn drawdown_spans(underwater: &[f64], top: usize) -> Vec<Span> {
    if top == 0 {
        return Vec::new();
    }
    // Daily performance and snapshots ask for 5 and 10. Keep a sorted prefix
    // while scanning; for larger requests use linear-time partial selection.
    let bounded = top <= 16;
    // Each complete negative excursion contributes exactly one valley. Equal
    // depths must retain the first valley, both locally and across excursions.
    let mut spans: Vec<Span> = Vec::with_capacity(if bounded { top } else { 0 });
    let mut i = 0;
    while i < underwater.len() {
        if underwater[i].is_nan() || underwater[i] == 0.0 {
            i += 1;
            continue;
        }
        let peak = i.saturating_sub(1);
        let mut valley = i;
        let mut depth = underwater[i];
        i += 1;
        while i < underwater.len() && underwater[i] != 0.0 {
            if underwater[i] < depth {
                depth = underwater[i];
                valley = i;
            }
            i += 1;
        }
        let span = (peak, valley, (i < underwater.len()).then_some(i));
        i += 1; // Skip the already scanned recovery day.
        if !bounded {
            spans.push(span);
            continue;
        }
        if spans.len() == top {
            if depth >= underwater[spans[top - 1].1] {
                continue;
            }
            spans.pop();
        }
        // A new record goes straight to the front. Equal records must still
        // follow earlier valleys, so only bypass the search for a strict low.
        let pos = if spans.first().is_some_and(|s| depth < underwater[s.1]) {
            0
        } else {
            spans.partition_point(|s| underwater[s.1] <= depth)
        };
        spans.insert(pos, span);
    }
    if bounded {
        return spans;
    }
    let cmp = |a: &Span, b: &Span| {
        underwater[a.1]
            .total_cmp(&underwater[b.1])
            .then(a.1.cmp(&b.1))
    };
    if top < spans.len() {
        spans.select_nth_unstable_by(top, cmp);
        spans.truncate(top);
    }
    spans.sort_unstable_by(cmp);

    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_drawdowns_keep_only_the_requested_candidates() {
        let underwater = [-1.0, 0.0, -2.0, 0.0].repeat(20_000);
        for top in [0, 1, 5, 10, 16] {
            let spans = drawdown_spans(&underwater, top);
            assert_eq!(spans.len(), top);
            assert!(spans.capacity() <= top);
            for (i, span) in spans.iter().enumerate() {
                assert_eq!(*span, (4 * i + 1, 4 * i + 2, Some(4 * i + 3)));
            }
        }
    }

    #[test]
    fn successive_record_lows_preserve_the_first_valley_of_each_tie() {
        let mut underwater = Vec::new();
        for i in 1..=100 {
            let depth = -(i as f64) / 1e6;
            underwater.extend([depth, 0.0, depth, 0.0]);
        }
        for top in [1, 5, 16] {
            let spans = drawdown_spans(&underwater, top);
            assert!(spans.capacity() <= top);
            let valleys: Vec<_> = spans.iter().map(|s| s.1).collect();
            let expected: Vec<_> = (0..top).map(|i| 4 * (99 - i / 2) + 2 * (i % 2)).collect();
            assert_eq!(valleys, expected);
        }
    }

    #[test]
    fn drawdown_selection_matches_stable_full_sort() {
        // Repeated minima, tied depths, an initial loss and an unrecovered tail.
        let mut underwater = Vec::new();
        let mut expected = Vec::new();
        for i in 0..257 {
            let start = underwater.len();
            let depth = -((i * 37 % 19 + 1) as f64);
            underwater.extend([depth / 2.0, depth, depth]);
            let recovery = (i < 256).then_some(underwater.len());
            if recovery.is_some() {
                underwater.push(0.0);
            }
            expected.push((start.saturating_sub(1), start + 1, recovery));
        }
        expected.sort_by(|a, b| underwater[a.1].total_cmp(&underwater[b.1]));
        for top in [0, 1, 5, 10, 16, 17, 100, usize::MAX] {
            assert_eq!(
                drawdown_spans(&underwater, top),
                expected[..top.min(expected.len())]
            );
        }
        assert_eq!(
            drawdown_spans(&[-1.0, -1.0, 0.0, -2.0], 2),
            [(2, 3, None), (0, 0, Some(2))]
        );
    }

    #[test]
    fn top_drawdowns_matches_rs_czsc_fixture() {
        // Same fixture as rs-czsc/crates/czsc-utils/src/top_drawdowns.rs::test_top_drawdowns
        let dates: Vec<NaiveDate> = (1..=9)
            .map(|d| NaiveDate::from_ymd_opt(2024, 12, d).unwrap())
            .collect();
        let returns = [1.0, 2.0, -3.0, -1.0, 5.0, 1.0, -7.0, 6.0, 16.0];
        let df = top_drawdowns(&returns, &dates, Some(2)).unwrap();
        assert_eq!(df.height(), 2);

        let dd = df.column("净值回撤").unwrap().f64().unwrap();
        assert_eq!(dd.get(0), Some(-7.0));
        assert_eq!(dd.get(1), Some(-4.0));

        let dd_days = df.column("回撤天数").unwrap().i64().unwrap();
        assert_eq!(dd_days.get(0), Some(1));
        assert_eq!(dd_days.get(1), Some(2));

        let rec_days = df.column("恢复天数").unwrap().i64().unwrap();
        assert_eq!(rec_days.get(0), Some(2));
        assert_eq!(rec_days.get(1), Some(1));

        let nhi = df.column("新高间隔").unwrap().i64().unwrap();
        assert_eq!(nhi.get(0), Some(3));
        assert_eq!(nhi.get(1), Some(3));
    }

    #[test]
    fn top_drawdowns_handles_unrecovered_tail() {
        let dates: Vec<NaiveDate> = (1..=9)
            .map(|d| NaiveDate::from_ymd_opt(2024, 12, d).unwrap())
            .collect();
        let returns = [1.0, 2.0, -3.0, -1.0, 5.0, 1.0, -7.0, -6.0, -16.0];
        let df = top_drawdowns(&returns, &dates, Some(10)).unwrap();
        // The deepest drawdown (extracted first) is unrecovered →
        // 回撤修复 / 恢复天数 / 新高间隔 should be null on row 0.
        assert!(df.height() >= 1);
        let recovery = df.column("回撤修复").unwrap();
        assert!(recovery.get(0).unwrap().is_null());
        let recovery_days = df.column("恢复天数").unwrap();
        assert!(recovery_days.get(0).unwrap().is_null());
    }

    #[test]
    fn top_drawdowns_rejects_length_mismatch() {
        let dates = vec![NaiveDate::from_ymd_opt(2024, 12, 1).unwrap()];
        let returns = [1.0, 2.0];
        let res = top_drawdowns(&returns, &dates, Some(1));
        assert!(res.is_err());
    }
}
