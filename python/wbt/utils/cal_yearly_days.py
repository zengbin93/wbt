"""Minimal Python adapter for the Rust ``_wbt.cal_yearly_days`` symbol.

All business rules (span check, 252 fallback, warning) live in Rust.
This module only converts Python date-like iterables to unix-ms i64 lists.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from wbt._wbt import cal_yearly_days as _cal_yearly_days_rs


def cal_yearly_days(dts: Iterable) -> int:
    """计算年度交易日数量。

    业务规则（跨度判定、252 兜底、warning）由 Rust 层完成；
    本函数仅负责把 Python 端的日期序列转成 Rust 接收的 unix-ms 列表。
    """
    if (
        isinstance(dts, (pd.Series, pd.DatetimeIndex))
        and isinstance(dts.dtype, np.dtype)
        and dts.dtype.kind == "M"
        and len(dts)
    ):
        days = dts.to_numpy().astype("datetime64[D]").view("i8")
        # Preserve the Rust adapter's warning/drop count for NaT or extreme dates.
        if days.min() >= -90_000_000 and days.max() <= 90_000_000:
            unique_runs = days[np.r_[True, days[1:] != days[:-1]]]
            return int(_cal_yearly_days_rs((unique_runs * 86_400_000).tolist()))
    ts_ms = pd.to_datetime(pd.Series(list(dts))).astype("datetime64[ms]").astype("int64").tolist()
    return int(_cal_yearly_days_rs(ts_ms))
