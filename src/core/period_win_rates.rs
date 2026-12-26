use crate::core::errors::WbtError;
use crate::core::utils::RoundToNthDigit;
use chrono::{Datelike, NaiveDate};

// ---------------------------------------------------------------------------
// PeriodWinRates
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PeriodWinRates {
    pub week: f64,
    pub month: f64,
    pub quarter: f64,
    pub year: f64,
}

impl Default for PeriodWinRates {
    fn default() -> Self {
        PeriodWinRates {
            week: 0.0,
            month: 0.0,
            quarter: 0.0,
            year: 0.0,
        }
    }
}

// Periods are contiguous runs. Only the yearly rate filters short runs.
#[derive(Default)]
struct PeriodCounter {
    key: (i32, u32),
    sum: f64,
    days: i64,
    min_days: i64,
    wins: usize,
    total: usize,
}

impl PeriodCounter {
    fn finish_period(&mut self) {
        if self.days > 0 && self.days >= self.min_days {
            self.total += 1;
            self.wins += usize::from(self.sum > 0.0);
        }
    }

    fn push(&mut self, key: (i32, u32), value: f64) {
        if key != self.key {
            self.finish_period();
            self.key = key;
            self.sum = 0.0;
            self.days = 0;
        }
        self.sum += value;
        self.days += 1;
    }

    fn rate(mut self) -> f64 {
        self.finish_period();
        if self.total == 0 {
            0.0
        } else {
            (self.wins as f64 / self.total as f64).round_to_4_digit()
        }
    }
}

/// Legacy API: expects sorted dates, substitutes the Unix epoch for invalid
/// calendar dates, and returns zero rates for misaligned or non-finite inputs.
pub fn period_win_rates(date_keys: &[i32], returns: &[f64], yearly_days: i64) -> PeriodWinRates {
    calculate::<false>(date_keys, returns, yearly_days).unwrap_or_default()
}

/// Requires valid, nondecreasing YYYYMMDD dates (years 1..=9999), aligned
/// finite returns and positive `yearly_days`. Equal dates are allowed.
pub fn try_period_win_rates(
    date_keys: &[i32],
    returns: &[f64],
    yearly_days: i64,
) -> Result<PeriodWinRates, WbtError> {
    calculate::<true>(date_keys, returns, yearly_days)
}

fn calculate<const CHECKED: bool>(
    date_keys: &[i32],
    returns: &[f64],
    yearly_days: i64,
) -> Result<PeriodWinRates, WbtError> {
    if date_keys.len() != returns.len()
        || yearly_days <= 0
        || returns.iter().any(|v| !v.is_finite())
    {
        return Err(WbtError::InvalidInput(
            "expected aligned finite returns and positive yearly_days".into(),
        ));
    }

    let mut week = PeriodCounter::default();
    let mut month = PeriodCounter::default();
    let mut quarter = PeriodCounter::default();
    let mut year = PeriodCounter {
        min_days: yearly_days / 2,
        ..Default::default()
    };
    // Parse once for all four rates. The backtest already supplies sorted
    // keys, so only the checked entry point needs to verify the date contract.
    for (i, (&key, &value)) in date_keys.iter().zip(returns).enumerate() {
        let y = key / 10000;
        let date = NaiveDate::from_ymd_opt(y, (key / 100 % 100) as u32, (key % 100) as u32);
        if CHECKED {
            if !(1..=9999).contains(&y) || date.is_none() {
                return Err(WbtError::InvalidInput(format!(
                    "invalid YYYYMMDD date at index {i}: {key}"
                )));
            }
            if i > 0 && key < date_keys[i - 1] {
                return Err(WbtError::InvalidInput(format!(
                    "date_keys must be nondecreasing: {key} at index {i}"
                )));
            }
        }
        let date = date.unwrap_or_default(); // legacy fallback: 1970-01-01
        let iso = date.iso_week();
        week.push((iso.year(), iso.week()), value);
        month.push((date.year(), date.month()), value);
        quarter.push((date.year(), date.month0() / 3), value);
        year.push((date.year(), 0), value);
    }
    Ok(PeriodWinRates {
        week: week.rate(),
        month: month.rate(),
        quarter: quarter.rate(),
        year: year.rate(),
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_dates_must_be_real_and_nondecreasing() {
        for dates in [
            [20240102, 20240201, 20240103],
            [20240228, 20240229, 20240230],
            [20230229, 20230301, 20230302],
            [101, 20240101, 20240102],       // year zero
            [20240101, 20240102, 100000101], // year 10000
        ] {
            assert!(matches!(
                try_period_win_rates(&dates, &[0.01, 0.01, -0.02], 252),
                Err(WbtError::InvalidInput(_))
            ));
        }
        let rates =
            try_period_win_rates(&[20240102, 20240103, 20240201], &[0.01, -0.02, 0.01], 252)
                .unwrap();
        assert_eq!((rates.week, rates.month), (0.5, 0.5));
    }

    #[test]
    fn checked_dates_allow_leap_days_duplicates_and_iso_week_rollover() {
        let dates = [20201231, 20210101, 20240229, 20240229];
        let returns = [0.01, -0.02, -0.01, 0.02];
        let rates = try_period_win_rates(&dates, &returns, 2).unwrap();
        assert_eq!(rates, period_win_rates(&dates, &returns, 2));
        assert_eq!(
            rates,
            PeriodWinRates {
                week: 0.5,
                month: 0.6667,
                quarter: 0.6667,
                year: 0.6667
            }
        );
        assert_eq!(
            try_period_win_rates(&[], &[], 252).unwrap(),
            PeriodWinRates::default()
        );
        assert!(try_period_win_rates(&dates, &returns, 0).is_err());
        assert!(try_period_win_rates(&[20240101], &[f64::NAN], 252).is_err());
    }

    #[test]
    fn legacy_preserves_adjacent_runs_and_epoch_fallback() {
        let dates = [20240102, 20240201, 20240103];
        let returns = [0.01, 0.01, -0.02];
        let rates = period_win_rates(&dates, &returns, 252);
        assert_eq!((rates.week, rates.month), (0.6667, 0.6667));
        assert!(try_period_win_rates(&dates, &returns, 252).is_err());

        // The invalid date joins the epoch run, reaching floor(7 / 2) days.
        let dates = [19700101, 20240230, 19700102];
        for (value, rate) in [(-0.03, 0.0), (0.01, 1.0)] {
            let rates = period_win_rates(&dates, &[0.01, value, 0.01], 7);
            assert_eq!(
                [rates.week, rates.month, rates.quarter, rates.year],
                [rate; 4]
            );
        }
    }

    #[test]
    fn mismatched_lengths_are_not_indexed() {
        let dates = [20250101, 20250102];
        assert!(try_period_win_rates(&dates, &[0.01], 252).is_err());
        assert_eq!(
            period_win_rates(&dates, &[0.01], 252),
            PeriodWinRates::default()
        );
    }

    #[test]
    fn empty_input_returns_default() {
        let result = period_win_rates(&[], &[], 252);
        assert_eq!(result, PeriodWinRates::default());
    }

    // --- single day ---
    // One day → one week, one month, one quarter (all win rate = 1.0 if return > 0)
    // Year has only 1 day which is < yearly_days/2, so it is filtered out → 0.0
    #[test]
    fn single_positive_day() {
        let result = period_win_rates(&[20240101], &[0.01], 252);
        assert_eq!(result.week, 1.0);
        assert_eq!(result.month, 1.0);
        assert_eq!(result.quarter, 1.0);
        assert_eq!(result.year, 0.0); // filtered: 1 day < 252/2 = 126
    }

    #[test]
    fn single_negative_day() {
        let result = period_win_rates(&[20240101], &[-0.01], 252);
        assert_eq!(result.week, 0.0);
        assert_eq!(result.month, 0.0);
        assert_eq!(result.quarter, 0.0);
        assert_eq!(result.year, 0.0);
    }

    #[test]
    fn invalid_date_falls_back_to_epoch_for_period_aggregation() {
        let result = period_win_rates(&[20241301, 19700102, 19710101], &[0.01, -0.02, 0.03], 2);

        assert_eq!(result.week, 0.5);
        assert_eq!(result.month, 0.5);
        assert_eq!(result.quarter, 0.5);
        assert_eq!(result.year, 0.5);
    }

    // --- two weeks with opposite returns → week = 0.5 ---
    #[test]
    fn two_weeks_opposite_returns() {
        // Week 1 of 2024: Jan 1-5, Week 2: Jan 8-12
        let date_keys = [20240101, 20240102, 20240103, 20240108, 20240109, 20240110];
        let returns = [0.01, 0.01, 0.01, -0.01, -0.01, -0.01];
        let result = period_win_rates(&date_keys, &returns, 252);
        assert_eq!(result.week, 0.5); // week1: +0.03 → win; week2: -0.03 → loss
    }

    // --- year filter: short year excluded ---
    #[test]
    fn year_filter_excludes_short_year() {
        // 2023 has 1 day (< 252/2=126), 2024 has 200 days
        // Build 200 dates in 2024 from Jan 2 onward (weekdays only approx.)
        let mut date_keys = vec![20231229i32]; // 1 day in 2023
        let mut returns = vec![-0.01f64];
        // Add 200 positive-return days in 2024
        for i in 1..=200i32 {
            // Use a simple sequential key: 20240101 + offset (not all valid dates, but
            // our code just parses via from_ymd_opt, fallback to 1970-01-01 on invalid)
            // Use real dates: Jan has 31, Feb has 29 (2024 leap), Mar has 31, ...
            // Easier: use 20240000 + day-of-year style won't work. Use explicit list.
            // Actually just use days from 20240102 cycling through valid dates.
            let month = ((i - 1) / 28) + 1;
            let day = ((i - 1) % 28) + 1;
            if month <= 12 {
                let dk = 20240000 + month * 100 + day;
                date_keys.push(dk);
                returns.push(0.01);
            }
        }
        let result = period_win_rates(&date_keys, &returns, 252);
        // 2023 filtered out (1 day < 126); 2024 included and all positive → year = 1.0
        assert_eq!(result.year, 1.0);
    }

    // --- year filter: sufficient year included ---
    #[test]
    fn year_filter_includes_sufficient_year() {
        // Build a year with exactly yearly_days/2 days (boundary: included)
        let yearly_days = 10i64;
        let min_days = (yearly_days / 2) as usize; // 5

        // 5 positive days in 2024
        let date_keys: Vec<i32> = (1..=min_days as i32)
            .map(|d| 20240100 + d) // 20240101..20240105
            .collect();
        let returns: Vec<f64> = vec![0.01; min_days];

        let result = period_win_rates(&date_keys, &returns, yearly_days);
        assert_eq!(result.year, 1.0); // included, all positive
    }

    #[test]
    fn year_filter_excludes_exactly_below_threshold() {
        let yearly_days = 10i64;
        let below_min = (yearly_days / 2 - 1) as usize; // 4

        let date_keys: Vec<i32> = (1..=below_min as i32).map(|d| 20240100 + d).collect();
        let returns: Vec<f64> = vec![0.01; below_min];

        let result = period_win_rates(&date_keys, &returns, yearly_days);
        assert_eq!(result.year, 0.0); // excluded
    }

    // --- quarter win rate with mixed quarters ---
    #[test]
    fn quarter_mixed() {
        // Q1 2024: Jan = positive
        // Q2 2024: Apr = negative
        // Q3 2024: Jul = positive
        let date_keys = [
            20240102, 20240103, // Q1 positive
            20240401, 20240402, // Q2 negative
            20240701, 20240702, // Q3 positive
        ];
        let returns = [0.01, 0.01, -0.01, -0.01, 0.01, 0.01];
        let result = period_win_rates(&date_keys, &returns, 252);
        // 2 wins out of 3 quarters = 0.6667
        assert_eq!(result.quarter, 0.6667);
    }

    // --- month win rate ---
    #[test]
    fn month_two_months_one_win() {
        // Jan positive, Feb negative
        let date_keys = [20240102, 20240103, 20240201, 20240202];
        let returns = [0.01, 0.01, -0.01, -0.01];
        let result = period_win_rates(&date_keys, &returns, 252);
        assert_eq!(result.month, 0.5);
    }

    // --- period exactly zero sum counts as loss ---
    #[test]
    fn period_zero_sum_is_loss() {
        // One week: +0.01 and -0.01 → sum = 0.0 → loss (not > 0)
        let date_keys = [20240101, 20240102];
        let returns = [0.01, -0.01];
        let result = period_win_rates(&date_keys, &returns, 252);
        assert_eq!(result.week, 0.0);
        assert_eq!(result.month, 0.0);
    }
}
