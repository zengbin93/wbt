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
import platform
import statistics
import time

import numpy as np
import pandas as pd

import wbt
from wbt import _wbt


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
    if name in ("drawdowns", "drawdowns_top5"):
        series = pd.Series(np.tile([-1.0, 1.0, -2.0, 2.0], 20000), index=pd.date_range("1970", periods=80000))
        top = 5 if name == "drawdowns_top5" else 20000
        return lambda: wbt.top_drawdowns(series, top)
    if name == "dense_stats":
        returns = np.tile([-0.01, 0.01], 500000)
        return lambda: wbt.daily_performance(returns)
    if name == "deepening_stats":
        # Every dip sets a new record, so top-5 must update on every recovery.
        depth = np.arange(1, 80001) / 1e6
        returns = np.column_stack((-depth, depth)).ravel()
        return lambda: wbt.daily_performance(returns)
    if name in ("trades_init", "trades_warm"):
        # Identical scores exercise both rankings and their tie breakers.
        frame = pd.DataFrame(
            {
                "dt": pd.date_range("2024-01-01", periods=200000, freq="s"),
                "symbol": "A",
                "weight": np.tile([1.0, 0.0], 100000),
                "price": np.tile([100.0, 101.0], 100000),
            }
        )
        if name == "trades_init":
            return lambda: wbt.WeightBacktest(frame, fee_rate=0, n_jobs=1).key_trades(3)
        wb = wbt.WeightBacktest(frame, fee_rate=0, n_jobs=1)
        return lambda: pd.concat([wb.key_trades(3), wb.key_trades(1)])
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
        "drawdowns_top5",
        "dense_stats",
        "deepening_stats",
        "trades_init",
        "trades_warm",
    ]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--cases", nargs="+", choices=cases, default=cases)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    # A Python checkout can still point to an older native extension. Fingerprint
    # the binary once, outside the timings, to distinguish same-version builds.
    binary = hashlib.sha256()
    with open(_wbt.__file__, "rb") as extension:
        for chunk in iter(lambda: extension.read(65536), b""):
            binary.update(chunk)
    print(
        wbt.__file__,
        f"native_sha256={binary.hexdigest()} python={platform.python_version()} numpy={np.__version__} pandas={pd.__version__}",
        flush=True,
    )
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
