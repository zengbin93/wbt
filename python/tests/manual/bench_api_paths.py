"""Run in separate processes against the base and candidate release builds.

    python tests/manual/bench_api_paths.py --rounds 5

The timer excludes input generation and output checks. The first run of each
case warms the process and is discarded. Compare digests before comparing times.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import time

import numpy as np
import pandas as pd

import wbt


def panel(symbols: int, bars: int, anchor: int = 0) -> pd.DataFrame:
    i = np.repeat(np.arange(symbols), bars)
    j = np.tile(np.arange(bars), symbols)
    days = j + (37 * i % (anchor - bars) if anchor else 0)
    if anchor:
        i = np.r_[i, np.full(anchor, symbols)]
        j = np.r_[j, np.arange(anchor)]
        days = np.r_[days, np.arange(anchor)]
    return pd.DataFrame(
        {
            "dt": pd.Timestamp("1970-01-01") + pd.to_timedelta(days + 1000, unit="D"),
            "symbol": np.array([f"s{k:05}" for k in range(symbols + 1)])[i],
            "weight": np.array([1.0, 0.5, -1.0, 0.0, -0.5, 1.0, -1.0, 1.0])[(i + j) % 8],
            "price": 100.0 + (i * 5 + j * 71) % 199 / 100.0,
        }
    )


def digest(value):
    if isinstance(value, pd.DataFrame):
        raw = str(value.dtypes.to_dict()).encode() + pd.util.hash_pandas_object(value).to_numpy().tobytes()
    else:
        raw = json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def case(name):
    if name == "prices_stats":
        bars = wbt.mock_weights(tuple(f"s{i:05}" for i in range(1000)), sdt="20240101", edt="20240229")

        def prices():
            out = wbt.cal_trade_price(bars)
            inputs = out[["dt", "symbol", "weight", "TP_TWAP5"]].rename(columns={"TP_TWAP5": "price"})
            return wbt.WeightBacktest(inputs, n_jobs=4).stats

        return prices
    if name == "year_days":
        dates = pd.date_range("2017", periods=300000, freq="5min")
        return lambda: wbt.cal_yearly_days(dates)
    if name == "drawdowns":
        series = pd.Series(np.tile([-1.0, 1.0, -2.0, 2.0], 20000), index=pd.date_range("1970", periods=80000))
        return lambda: wbt.top_drawdowns(series, 20000)
    if name == "sparse_years":
        wb = wbt.WeightBacktest(panel(3200, 12, 5000), n_jobs=4)
        return lambda: wb.yearly_return(120)
    if name == "init":
        frame = panel(32, 800)
        return lambda: wbt.WeightBacktest(frame, n_jobs=4).stats
    if name == "symbol_rows":
        wb = wbt.WeightBacktest(panel(640, 240), n_jobs=4)
        names = wb.symbols
        return lambda: pd.concat([wb.get_symbol_daily(s) for s in names])
    frame = panel(12, 25000)
    keys = pd.date_range("1970", periods=26000).strftime("%Y%m%d").astype(int).tolist()
    size = 2520 if name == "segments_init" else 252
    windows = [(keys[i], keys[i + 4]) for i in range(25985 - size, 25985)]
    built = None if name == "segments_init" else wbt.WeightBacktest(frame, n_jobs=4)

    def segments():
        obj = built if built is not None else wbt.WeightBacktest(frame, n_jobs=4)
        return [obj.segment_stats(start, end) for start, end in windows]

    return segments


if __name__ == "__main__":
    cases = [
        "init",
        "prices_stats",
        "year_days",
        "symbol_rows",
        "sparse_years",
        "segments",
        "segments_init",
        "drawdowns",
    ]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--cases", nargs="+", choices=cases, default=cases)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    print(wbt.__file__, flush=True)
    for name in args.cases:
        run = case(name)
        expected = digest(run())
        timings = []
        for _ in range(args.rounds):
            gc.collect()
            start = time.perf_counter_ns()
            result = run()
            timings.append((time.perf_counter_ns() - start) / 1e6)
            assert digest(result) == expected
            del result
        print(
            json.dumps(
                {"case": name, "median_ms": statistics.median(timings), "sample_ms": timings, "digest": expected}
            ),
            flush=True,
        )
