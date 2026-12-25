"""按 symbol 分组生成 TWAP / VWAP 等下根 K 线交易价表。

🟡 Experimental：windows 默认值可能调整。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cal_trade_price(df: pd.DataFrame, digits: int | None = None, **kwargs) -> pd.DataFrame:
    """计算给定品种基础周期 K 线数据的交易价格表。

    :param df: 基础周期 K 线，必须包含 symbol/dt/open/close/vol 列
    :param digits: 保留小数位数；None 时按各品种 close 列推断
    :param kwargs:
        - windows: TWAP/VWAP 窗口列表，默认 (5, 10, 15, 20, 30, 60)
        - copy: 是否复制输入，默认 True
    """
    assert "symbol" in df.columns, "数据中必须包含 symbol 列"
    for col in ("dt", "open", "close", "vol"):
        assert col in df.columns, f"数据中必须包含 {col} 列"

    windows = kwargs.get("windows", (5, 10, 15, 20, 30, 60))
    # Both paths work on new rows; copy=False must not modify the caller either.
    if (
        isinstance(windows, (list, tuple))
        and all(type(t) is int and 0 < t < 2**31 for t in windows)
        and len(set(windows)) == len(windows)
    ):
        batch = _batch_prices(df, digits, windows)
        if batch is not None:
            return batch

    symbols = df["symbol"].unique().tolist()
    dfs: list[pd.DataFrame] = []
    for symbol in symbols:
        sub = df[df["symbol"] == symbol].sort_values("dt").reset_index(drop=True)

        sym_digits = digits
        if sym_digits is None:
            sym_digits = sub["close"].astype(str).str.split(".").str[1].str.len().max()
            if pd.isna(sym_digits):
                sym_digits = 0
            sym_digits = int(sym_digits)

        sub["TP_CLOSE"] = sub["close"]
        sub["TP_NEXT_OPEN"] = sub["open"].shift(-1)
        sub["TP_NEXT_CLOSE"] = sub["close"].shift(-1)
        price_cols = ["TP_CLOSE", "TP_NEXT_OPEN", "TP_NEXT_CLOSE"]

        sub["_vcp"] = sub["vol"] * sub["close"]
        for t in windows:
            sub[f"TP_TWAP{t}"] = sub["close"].rolling(t).mean().shift(-t)
            vol_sum = sub["vol"].rolling(t).sum()
            vcp_sum = sub["_vcp"].rolling(t).sum()
            sub[f"TP_VWAP{t}"] = (vcp_sum / vol_sum).shift(-t)
            price_cols.extend([f"TP_TWAP{t}", f"TP_VWAP{t}"])
        del sub["_vcp"]

        for pc in price_cols:
            sub[pc] = sub[pc].fillna(sub["close"])
        sub[price_cols] = sub[price_cols].round(sym_digits)
        dfs.append(sub)

    return pd.concat(dfs, ignore_index=True)


class _SymbolWindows(pd.api.indexers.BaseIndexer):
    """Trailing windows restart at the first row of each symbol."""

    def get_window_bounds(self, num_values=0, min_periods=None, center=None, closed=None, step=None):
        ends = np.arange(1, num_values + 1, dtype="int64")
        return np.maximum(self.starts, ends - self.window_size), ends


def _batch_prices(df: pd.DataFrame, digits: int | None, windows: tuple | list) -> pd.DataFrame | None:
    # Keep pandas' per-symbol implementation for ambiguous sort ties, nullable
    # extension types, pre-existing output columns and special arithmetic.
    if (
        df.empty
        or not df.columns.is_unique
        or df["dt"].dtype.kind != "M"
        or not isinstance(df["dt"].dtype, np.dtype)
        or df["dt"].isna().any()
        or df["open"].dtype != "float64"
        or df["close"].dtype != "float64"
        or df["vol"].dtype not in (np.dtype("int64"), np.dtype("float64"))
        or "_vcp" in df
        or any(str(k).startswith("TP_") for k in df)
        or (digits is not None and type(digits) is not int)
    ):
        return None
    ids, symbols = pd.factorize(df["symbol"], sort=False)
    if len(symbols) < 2 or (ids < 0).any():
        return None
    ticks = df["dt"].to_numpy().view("i8")
    order = np.lexsort((ticks, ids))
    ids = ids[order]
    ticks = ticks[order]
    same = ids[1:] == ids[:-1]
    if np.any(same & (ticks[1:] == ticks[:-1])):
        return None
    data = df.take(order).reset_index(drop=True)
    close = data["close"].to_numpy()
    volume = data["vol"].to_numpy()
    opens = data["open"].to_numpy()
    if not (
        np.isfinite(close).all()
        and np.isfinite(opens).all()
        and np.isfinite(volume).all()
        and (close > 0).all()
        and (volume >= 0).all()
        and volume.max() < 2**53
    ):
        return None
    with np.errstate(over="ignore"):
        amount = data["vol"] * data["close"]
        if not np.isfinite(amount.to_numpy().max() * len(data)) or not np.isfinite(close.max() * len(data)):
            return None
    # Use the same decimal-string rule as the scalar path, including scientific
    # notation. Factorizing first avoids formatting repeated prices per row.
    if digits is None:
        codes, unique = pd.factorize(data["close"], sort=False)
        text = pd.Series(unique).astype(str)
        dot = text.str.find(".").to_numpy()
        width = np.where(dot >= 0, text.str.len().to_numpy() - dot - 1, 0)
        precision = np.zeros(len(symbols), dtype=np.int64)
        np.maximum.at(precision, ids, width[codes])
    else:
        precision = np.full(len(symbols), digits, dtype=np.int64)

    has_next = np.r_[same, False]
    starts = np.maximum.accumulate(np.where(np.r_[True, ~same], np.arange(len(ids)), 0))
    prices = {
        "TP_CLOSE": close.copy(),
        "TP_NEXT_OPEN": np.where(has_next, np.roll(opens, -1), close),
        "TP_NEXT_CLOSE": np.where(has_next, np.roll(close, -1), close),
    }
    for size in windows:
        twap, vwap = close.copy(), close.copy()
        # Rolling at i+size covers exactly i+1..i+size. Clip the left
        # boundary as well as masking the shift: no carry across symbols.
        inside = ids[size:] == ids[:-size]
        if inside.any():
            bounds = _SymbolWindows(window_size=size, starts=starts)
            mean = data["close"].rolling(bounds, min_periods=size).mean().to_numpy()
            qty = data["vol"].rolling(bounds, min_periods=size).sum().to_numpy()
            value = amount.rolling(bounds, min_periods=size).sum().to_numpy()
            np.copyto(twap[:-size], mean[size:], where=inside)
            np.divide(value[size:], qty[size:], out=vwap[:-size], where=inside & (qty[size:] != 0))
        prices[f"TP_TWAP{size}"] = twap
        prices[f"TP_VWAP{size}"] = vwap
    levels = np.unique(precision)
    for level in levels:
        if len(levels) == 1:
            for values in prices.values():
                np.round(values, int(level), out=values)
        else:
            selected = precision[ids] == level
            for values in prices.values():
                values[selected] = values[selected].round(int(level))
    return pd.concat([data, pd.DataFrame(prices)], axis=1)
