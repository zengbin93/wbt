"""BacktestResult：绘图与审核页面的统一输入数据模型。

设计见飞书文档 https://s0cqcxuy3p.feishu.cn/wiki/JwQjwdN4iiycLBkR9VCceHf4nih

核心约定：
- 字段即 plotly trace 的 x/y/z 直接入参，下游绘图零数据转换。
- 比例类数值一律原始小数（0.01 = 1%）；仅 ``*_pct`` 字段为百分比（已 ×100）。
- 轻量字段在 ``from_backtest`` 构造期算好；``curves_voladj`` / ``drawdowns`` /
  ``key_trades`` / ``verdict`` 为按需 ``cached_property``。
- ``to_dict()`` 产出 JSON 安全结构，供审核页面走 HTTP。
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from wbt._df_convert import arrow_bytes_to_pd_df
from wbt.top_drawdowns import top_drawdowns

if TYPE_CHECKING:
    from pathlib import Path

    from wbt.backtest import WeightBacktest

logger = logging.getLogger(__name__)

# curves 键 → daily_return / alpha 的来源列
_CURVE_KEYS = ("多空", "多头", "空头", "基准", "超额")


@dataclass(frozen=True, slots=True)
class _FrozenArray:
    # WRITEABLE=False protects the data, not ndarray.shape, dtype or strides.
    # Never expose a shared ndarray (even via .base) to a snapshot reader.
    data: bytes
    shape: tuple[int, ...]
    dtype: np.dtype


class _ArrayTuple(tuple):
    """Only sequences containing arrays need fresh views, not ordinary cached tuples."""


def _snapshot_view(value: Any) -> Any:
    if isinstance(value, _FrozenArray):
        return np.ndarray(value.shape, dtype=value.dtype, buffer=value.data)
    if isinstance(value, _ArrayTuple):
        return tuple(map(_snapshot_view, value))
    return value


class _ArrayFields:
    """Read frozen array fields as fresh, zero-copy NumPy views."""

    def __getattribute__(self, name: str) -> Any:
        return _snapshot_view(object.__getattribute__(self, name))


class _ArrayMapping(Mapping):
    """Apply the same isolation to individual lookups, e.g. pairs_dist.holds[side]."""

    def __init__(self, data: Mapping) -> None:
        self._data = data

    def __getitem__(self, key: Any) -> Any:
        return _snapshot_view(self._data[key])

    def __iter__(self) -> Iterator:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def copy(self) -> dict:
        return dict(self)


def _freeze(value: Any) -> Any:
    """Detach and freeze nested snapshot values; wire exports remain ordinary JSON values."""
    if isinstance(value, np.ndarray):
        # Object arrays contain pointers; freeze text as fixed-width Unicode instead.
        if value.dtype.hasobject:
            value = value.astype(str)
        return _FrozenArray(value.tobytes(), value.shape, value.dtype)
    if isinstance(value, Mapping):
        data = {key: _freeze(item) for key, item in value.items()}
        if any(isinstance(v, (_FrozenArray, _ArrayTuple)) for v in data.values()):
            return MappingProxyType(_ArrayMapping(data))
        return MappingProxyType(data)
    if isinstance(value, (list, tuple)):
        items = tuple(map(_freeze, value))
        return _ArrayTuple(items) if any(isinstance(v, (_FrozenArray, _ArrayTuple)) for v in items) else items
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{field.name: _freeze(getattr(value, field.name)) for field in fields(value)})
    return value


class _snapshot_cached_property(cached_property):  # noqa: N801
    def __init__(self, func):
        # 保留原函数的 docstring 与名字：cached_property 的 help()/IDE 提示
        # 走 self.func，直接包 lambda 会让 8 个快照字段的中文文档全部丢失。
        def wrapper(instance):
            return _freeze(func(instance))

        wrapper.__doc__ = func.__doc__
        wrapper.__name__ = getattr(func, "__name__", "<snapshot>")
        super().__init__(wrapper)


@dataclass(frozen=True)
class Curve(_ArrayFields):
    """一条收益曲线（原始口径）。三序列与 BacktestResult.dates 等长、一一对应。"""

    daily: np.ndarray
    cum: np.ndarray
    drawdown: np.ndarray


@dataclass(frozen=True)
class ReturnDist(_ArrayFields):
    """日收益分布（单位：百分比）。"""

    values_pct: np.ndarray
    mean_pct: float
    std_pct: float


@dataclass(frozen=True)
class MonthlyHeatmap(_ArrayFields):
    """月度收益热力图（year × month）。"""

    years: list[int]
    months: list[int]
    z: np.ndarray
    text: np.ndarray
    month_win_rate: float
    year_win_rate: float


@dataclass(frozen=True)
class SymbolReturns(_ArrayFields):
    """品种累计收益（已按收益升序）。"""

    symbols: list[str]
    values: np.ndarray


@dataclass(frozen=True)
class PairsDist:
    """交易对分布，按方向分组。"""

    pnl_pct: dict[str, np.ndarray]
    holds: dict[str, np.ndarray]


@dataclass(frozen=True)
class KeyTrade:
    """一笔聚合后的关键开平记录。"""

    symbol: str
    open_dt: str
    close_dt: str
    direction: str
    pnl: float  # 盈亏比例（原始小数）
    hold_bars: int
    count: int  # 聚合的原始开平记录数量


@dataclass(frozen=True)
class KeyTrades:
    """每年最赚/最亏各 N 笔。"""

    best: dict[int, list[KeyTrade]]
    worst: dict[int, list[KeyTrade]]


@dataclass(frozen=True)
class YearlyReturns(_ArrayFields):
    """逐年绝对收益与超额收益（原始小数），三者按年份升序一一对应。"""

    years: list[int]
    abs_returns: np.ndarray
    alpha_returns: np.ndarray


@dataclass(frozen=True)
class RollingMetrics(_ArrayFields):
    """滚动窗口指标时间序列；以窗口结束日 ``edt`` 为 x 轴，各序列与之等长。"""

    window: int
    edt: np.ndarray
    sharpe: np.ndarray
    annual_return: np.ndarray  # 原始小数
    annual_vol: np.ndarray  # 原始小数


def _build_curve(daily: np.ndarray) -> Curve:
    cum = np.cumsum(daily)
    drawdown = cum - np.maximum(0.0, np.maximum.accumulate(cum))
    return Curve(daily=daily, cum=cum, drawdown=drawdown)


def _json_safe(obj: Any) -> Any:
    """递归转 JSON 安全类型：ndarray→list、np 标量→python、日期/时间→ISO 字符串。

    非有限浮点（NaN / Infinity / -Infinity）统一转 None：这些是非标准 JSON 常量，
    orjson、Rust serde_json 等严格解析器会拒绝，跨语言共享时必须消除。
    """
    # ndarray.tolist() 的数值热路径。精确匹配，避免截获 np.float64 等子类。
    if type(obj) is float:
        return obj if math.isfinite(obj) else None
    if type(obj) is str or type(obj) is int:
        return obj
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "iubU" or (obj.dtype.kind == "f" and obj.dtype.itemsize <= 8 and np.isfinite(obj).all()):
            return obj.tolist()
        return _json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        val = obj.item()
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return val
    if isinstance(obj, (pd.Timestamp, _dt.date, _dt.datetime)):
        return obj.isoformat()
    if isinstance(obj, Mapping):
        return {(_json_safe(k) if not isinstance(k, str) else k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, Curve):
        return {"daily": _json_safe(obj.daily), "cum": _json_safe(obj.cum), "drawdown": _json_safe(obj.drawdown)}
    if isinstance(obj, KeyTrade):
        return {
            "symbol": obj.symbol,
            "open_dt": obj.open_dt,
            "close_dt": obj.close_dt,
            "direction": obj.direction,
            "pnl": obj.pnl,
            "hold_bars": obj.hold_bars,
            "count": obj.count,
        }
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if obj is None or isinstance(obj, (str, int)):
        return obj
    return str(obj)


class BacktestResult(_ArrayFields):
    """绘图与审核页面的统一输入。轻量字段构造期算好，重字段按需。"""

    def __setattr__(self, name: str, value: Any) -> None:
        if not name.startswith("_"):
            if getattr(self, "_sealed", False):
                raise AttributeError("BacktestResult is a read-only snapshot; create a new result to recompute")
            value = _freeze(value)
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if not name.startswith("_"):
            raise AttributeError("BacktestResult is a read-only snapshot")
        object.__delattr__(self, name)

    def __init__(
        self,
        *,
        wb: WeightBacktest,
        target_vol: float,
        start_date: str,
        end_date: str,
        symbol_count: int,
        weight_type: str,
        yearly_days: int,
        dates: np.ndarray,
        year_starts: np.ndarray,
        curves: dict[str, Curve],
        return_dist: ReturnDist,
        monthly: MonthlyHeatmap,
        symbol_returns: SymbolReturns,
        pairs_dist: PairsDist,
        stats: dict,
        stats_by_side: dict[str, dict],
    ) -> None:
        self._wb = wb  # 私有源引用，供 cached_property 懒算；不进入 to_dict
        self._target_vol = target_vol
        self.start_date = start_date
        self.end_date = end_date
        self.symbol_count = symbol_count
        self.weight_type = weight_type
        self.yearly_days = yearly_days
        self.dates = dates
        self.year_starts = year_starts
        self.curves = curves
        self.return_dist = return_dist
        self.monthly = monthly
        self.symbol_returns = symbol_returns
        self.pairs_dist = pairs_dist
        self.stats = stats
        self.stats_by_side = stats_by_side
        self._sealed = True

    # ------------------------------------------------------------------ build
    @classmethod
    def from_backtest(cls, wb: WeightBacktest, target_vol: float = 0.20) -> BacktestResult:
        if not math.isfinite(target_vol) or target_vol <= 0:
            raise ValueError(f"target_vol must be positive and finite, got {target_vol}")

        # All five legs share the engine's sorted portfolio calendar. Avoid
        # constructing three symbol × date matrices just to reduce each row.
        alpha = arrow_bytes_to_pd_df(wb._inner._result_curves())
        dr = alpha[["date", "策略"]].rename(columns={"策略": "total"})
        dr["date"] = pd.to_datetime(dr["date"])
        index = pd.DatetimeIndex(dr["date"])
        dates = index.to_numpy()
        curves = {
            key: _build_curve(alpha["策略" if key == "多空" else key].to_numpy(dtype=float)) for key in _CURVE_KEYS
        }

        # year_starts：每年最早日期
        ys = dr.groupby(index.year)["date"].min().to_numpy()

        # return_dist（百分比）
        total = dr["total"].to_numpy(dtype=float)
        total = total[~np.isnan(total)] * 100.0
        return_dist = ReturnDist(
            values_pct=total,
            mean_pct=float(np.mean(total)) if total.size else 0.0,
            std_pct=float(np.std(total, ddof=1)) if total.size > 1 else 0.0,
        )

        monthly = cls._build_monthly(dr)
        symbol_returns = cls._build_symbol_returns(wb._symbol_totals)
        pairs_dist = cls._build_pairs_dist(wb)

        stats = wb.stats
        # 基准/超额 stats 复用已解码的 alpha，避免再触发两次 alpha 解码
        stats_by_side = {
            "多头": wb.long_stats,
            "空头": wb.short_stats,
            "基准": wb._compute_stats(alpha, "基准"),
            "超额": wb._compute_stats(alpha, "超额"),
        }

        return cls(
            wb=wb,
            target_vol=target_vol,
            start_date=str(stats.get("开始日期", "")),
            end_date=str(stats.get("结束日期", "")),
            symbol_count=int(stats.get("品种数量", len(wb.symbols))),
            weight_type=wb.weight_type,
            yearly_days=wb.yearly_days,
            dates=dates,
            year_starts=ys,
            curves=curves,
            return_dist=return_dist,
            monthly=monthly,
            symbol_returns=symbol_returns,
            pairs_dist=pairs_dist,
            stats=stats,
            stats_by_side=stats_by_side,
        )

    @staticmethod
    def _build_monthly(dr: pd.DataFrame) -> MonthlyHeatmap:
        d = dr[["date", "total"]].copy()
        d["year"] = d["date"].dt.year
        d["month"] = d["date"].dt.month
        g = d.groupby(["year", "month"])["total"].sum()
        years = sorted(d["year"].unique().tolist())
        months = list(range(1, 13))
        z = np.zeros((len(years), 12), dtype=float)
        year_idx = {y: i for i, y in enumerate(years)}
        for (y, m), v in g.items():
            z[year_idx[y], m - 1] = v
        text = np.array([[f"{v * 100:.2f}%" for v in row] for row in z], dtype=object)
        month_win_rate = float((g.to_numpy() > 0).mean()) if len(g) else 0.0
        yearly = d.groupby("year")["total"].sum()
        year_win_rate = float((yearly.to_numpy() > 0).mean()) if len(yearly) else 0.0
        return MonthlyHeatmap(
            years=[int(y) for y in years],
            months=months,
            z=z,
            text=text,
            month_win_rate=month_win_rate,
            year_win_rate=year_win_rate,
        )

    @staticmethod
    def _build_symbol_returns(totals: pd.Series) -> SymbolReturns:
        sr = totals.sort_values(ascending=True)
        return SymbolReturns(symbols=[str(s) for s in sr.index.tolist()], values=sr.to_numpy(dtype=float))

    @staticmethod
    def _build_pairs_dist(wb: WeightBacktest) -> PairsDist:
        agg = arrow_bytes_to_pd_df(wb._inner._pair_distribution())
        pnl_pct: dict[str, np.ndarray] = {}
        holds: dict[str, np.ndarray] = {}
        if agg.empty or "交易方向" not in agg.columns:
            return PairsDist(pnl_pct=pnl_pct, holds=holds)
        for direction, sub in agg.groupby("交易方向"):
            key = str(direction)
            # 盈亏比例单位 BP → 百分比
            pnl_pct[key] = np.round(sub["盈亏比例"].to_numpy(dtype=float) / 100.0, 4)
            holds[key] = sub["持仓K线数"].to_numpy(dtype=int)
        return PairsDist(pnl_pct=pnl_pct, holds=holds)

    # -------------------------------------------------------- cached (按需)
    @_snapshot_cached_property
    def curves_voladj(self) -> dict[str, Curve]:
        """波动率归一后的同名曲线；总体标准差（ddof=0），与策略判定一致。任一腿年化波动率小于 1e-12 时对应超额置零。

        「多头超额」定义为 ``norm(多头) − norm(基准)``，「空头超额」定义为
        ``norm(空头) + norm(基准)``。二者均由各自归一后的曲线派生，年化波动率
        不一定等于 target_vol。
        """
        out: dict[str, Curve] = {}
        sqrt_yd = float(np.sqrt(self.yearly_days))
        valid = set()
        for key, c in self.curves.items():
            if key == "超额":
                continue  # 由 norm(多头) − norm(基准) 派生，循环结束后单独构造
            std = float(np.std(c.daily, ddof=0)) if c.daily.size > 1 else 0.0
            annual_vol = std * sqrt_yd
            if annual_vol >= 1e-12 and math.isfinite(annual_vol):
                valid.add(key)
                scale = self._target_vol / annual_vol
            else:
                scale = 0.0
            out[key] = _build_curve(c.daily * scale)
        if "多头" in out and "基准" in out:
            out["多头超额"] = _build_curve(
                out["多头"].daily - out["基准"].daily if {"多头", "基准"} <= valid else np.zeros_like(out["基准"].daily)
            )
        if "空头" in out and "基准" in out:
            out["空头超额"] = _build_curve(
                out["空头"].daily + out["基准"].daily if {"空头", "基准"} <= valid else np.zeros_like(out["基准"].daily)
            )
        return out

    @_snapshot_cached_property
    def drawdowns(self) -> list[dict]:
        """top_drawdowns 明细（基于多空日收益序列）。"""
        total = self.curves["多空"].daily
        if not total.size:
            return []
        series = pd.Series(total, index=pd.DatetimeIndex(self.dates))
        df = top_drawdowns(series, top=10)
        # top_drawdowns 的日期列是 datetime.date、数值列是 numpy 标量；统一转 JSON 安全类型，
        # 记录在缓存边界冻结；to_dict 再转换为可序列化的普通字典。
        return [_json_safe(rec) for rec in df.to_dict("records")]

    @_snapshot_cached_property
    def key_trades(self) -> KeyTrades:
        """每年最赚/最亏各 top=3 笔关键交易（Rust 聚合去重后的开平记录）。"""
        kt = self._wb.key_trades(3)
        best: dict[int, list[KeyTrade]] = {}
        worst: dict[int, list[KeyTrade]] = {}
        if kt.empty:
            return KeyTrades(best=best, worst=worst)
        for rec in kt.to_dict("records"):
            year = int(rec["year"])
            trade = KeyTrade(
                symbol=str(rec["symbol"]),
                open_dt=pd.Timestamp(rec["开仓时间"]).isoformat(),
                close_dt=pd.Timestamp(rec["平仓时间"]).isoformat(),
                direction=str(rec["交易方向"]),
                pnl=float(rec["盈亏比例"]) / 10000.0,  # BP → 原始小数
                hold_bars=int(rec["持仓K线数"]),
                count=int(rec["count"]),
            )
            bucket = best if rec["kind"] == "best" else worst
            bucket.setdefault(year, []).append(trade)
        return KeyTrades(best=best, worst=worst)

    @_snapshot_cached_property
    def verdict(self) -> dict:
        """history 模式判定（逐年）。yearly_returns 复用其 yearly_metrics。"""
        if not self.dates.size:
            return {
                "mode": "history",
                "alpha_degenerate": True,
                "is_good": False,
                "reason": "no daily returns",
                "yearly_metrics": [],
                "complete_year_count": 0,
                "cond_yearly_passed": False,
                "cond_history_dd_passed": False,
                "cond_history_sharpe_passed": False,
                "history_alpha_max_drawdown": None,
                "history_alpha_sharpe": None,
            }
        return self._wb.is_good_strategy(mode="history", target_vol=self._target_vol)

    @_snapshot_cached_property
    def verdict_recent(self) -> dict:
        """recent 模式判定（尾部 recent_days 天）。"""
        if not self.dates.size:
            return {
                "mode": "recent",
                "alpha_degenerate": True,
                "is_good": False,
                "reason": "no daily returns",
                "recent_start_date": None,
                "recent_end_date": None,
                "recent_actual_days": 0,
                "recent_abs_return": 0.0,
                "recent_alpha_return": None,
                "recent_alpha_max_drawdown": None,
                "history_window_empty": True,
                "history_alpha_max_drawdown_excl_recent": None,
                "cond_recent_return_passed": False,
                "cond_recent_dd_passed": False,
            }
        return self._wb.is_good_strategy(mode="recent", target_vol=self._target_vol)

    @_snapshot_cached_property
    def yearly_returns(self) -> YearlyReturns:
        """逐年绝对/超额收益，复用 verdict 的 yearly_metrics（不额外计算）。"""
        ym = sorted(self.verdict.get("yearly_metrics") or [], key=lambda m: m["year"])
        return YearlyReturns(
            years=[int(m["year"]) for m in ym],
            abs_returns=np.array([float(m["abs_return"]) for m in ym], dtype=float),
            alpha_returns=np.array([float(m["alpha_return"]) for m in ym], dtype=float),
        )

    @_snapshot_cached_property
    def rolling(self) -> RollingMetrics:
        """多空日收益的滚动窗口指标（夏普/年化/年化波动率），x 轴为窗口结束日。"""
        window = 252
        daily = self.curves["多空"].daily
        empty = np.array([], dtype=float)
        if daily.size == 0:
            return RollingMetrics(window=window, edt=empty, sharpe=empty, annual_return=empty, annual_vol=empty)
        roll = arrow_bytes_to_pd_df(self._wb._inner._rolling_metrics(window, 100))
        if roll.empty:
            return RollingMetrics(window=window, edt=empty, sharpe=empty, annual_return=empty, annual_vol=empty)
        return RollingMetrics(
            window=window,
            edt=pd.to_datetime(roll["edt"]).to_numpy(),
            sharpe=roll["夏普"].to_numpy(dtype=float),
            annual_return=roll["年化"].to_numpy(dtype=float),
            annual_vol=roll["年化波动率"].to_numpy(dtype=float),
        )

    @_snapshot_cached_property
    def segment_comparison(self) -> dict[str, dict]:
        """近 1 年 vs 全样本的关键指标对比（多空口径），值为 stats dict。"""
        out: dict[str, dict] = {"全样本": self.stats}
        n = len(self.dates)
        if 0 < n <= self.yearly_days:
            out["近1年"] = self.stats
        elif n > 0:
            sdt = pd.Timestamp(self.dates[max(0, n - self.yearly_days)])
            # 区间过短等异常时降级为仅全样本。segment_stats 的错误在 Rust FFI 边界统一
            # 转成 PyException（Python Exception 基类），无法收窄到更具体的类型，故这里
            # 捕获 Exception 但留一行 debug 痕迹，避免真实 bug 被静默成"近1年面板消失"。
            try:
                out["近1年"] = self._wb.segment_stats(sdt=sdt, kind="多空")
            except Exception:
                logger.debug("segment_stats 近1年区间计算失败，降级为仅全样本", exc_info=True)
        return out

    # ---------------------------------------------------------------- to_dict
    def to_dict(self, *, full: bool = False) -> dict:
        """返回 JSON 安全字典。

        ``full=True`` 时会包含审核字段：``verdict`` 是 history（逐年）判定，
        ``verdict_recent`` 是 recent（尾部 ``recent_days``，默认 252 个交易日）判定；
        recent 的实际窗口、收益和回撤字段以 ``verdict_recent`` 内的
        ``recent_start_date``、``recent_end_date``、``recent_actual_days``、
        ``recent_abs_return``、``recent_alpha_return`` 和
        ``recent_alpha_max_drawdown`` 为准。``full=False`` 不计算也不输出这两项。
        """
        # 曲线和分布等数组留给最后一次 _json_safe 统一展开，避免再复制整棵列表。
        out: dict[str, Any] = {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "symbol_count": self.symbol_count,
            "weight_type": self.weight_type,
            "yearly_days": self.yearly_days,
            "dates": [pd.Timestamp(d).isoformat() for d in self.dates],
            "year_starts": [pd.Timestamp(d).isoformat() for d in self.year_starts],
            "curves": self.curves,
            "return_dist": {
                "values_pct": self.return_dist.values_pct,
                "mean_pct": self.return_dist.mean_pct,
                "std_pct": self.return_dist.std_pct,
            },
            "monthly": {
                "years": self.monthly.years,
                "months": self.monthly.months,
                "z": self.monthly.z,
                "text": self.monthly.text,
                "month_win_rate": self.monthly.month_win_rate,
                "year_win_rate": self.monthly.year_win_rate,
            },
            "symbol_returns": {
                "symbols": self.symbol_returns.symbols,
                "values": self.symbol_returns.values,
            },
            "pairs_dist": {
                "pnl_pct": self.pairs_dist.pnl_pct,
                "holds": self.pairs_dist.holds,
            },
            "stats": self.stats,
            "stats_by_side": self.stats_by_side,
        }
        if full:
            out["curves_voladj"] = self.curves_voladj
            out["drawdowns"] = self.drawdowns
            out["key_trades"] = {
                "best": {str(y): rows for y, rows in self.key_trades.best.items()},
                "worst": {str(y): rows for y, rows in self.key_trades.worst.items()},
            }
            out["verdict"] = self.verdict
            out["verdict_recent"] = self.verdict_recent
            out["yearly_returns"] = {
                "years": self.yearly_returns.years,
                "abs_returns": self.yearly_returns.abs_returns,
                "alpha_returns": self.yearly_returns.alpha_returns,
            }
            out["rolling"] = {
                "window": self.rolling.window,
                "edt": [pd.Timestamp(d).isoformat() for d in self.rolling.edt],
                "sharpe": self.rolling.sharpe,
                "annual_return": self.rolling.annual_return,
                "annual_vol": self.rolling.annual_vol,
            }
            out["segment_comparison"] = self.segment_comparison
        return _json_safe(out)

    # --------------------------------------------------------------- msgpack
    def to_msgpack(self, *, full: bool = True) -> bytes:
        """序列化为 MessagePack 字节（完整嵌套结果对象的二进制交换格式）。

        封装格式见 ``wbt.serialization``：外层带 ``format`` / ``format_version``，
        payload 为 ``to_dict(full=full)``；``full=True`` 同时保留 history 的 ``verdict``
        与 recent 的 ``verdict_recent``。需要 ``msgpack`` 依赖（``pip install wbt[msgpack]``）。
        """
        from wbt.serialization import to_msgpack

        return to_msgpack(self, full=full)

    def dump_msgpack(self, path: str | Path, *, full: bool = True) -> None:
        """把结果写为 ``.msgpack`` 文件。参数同 :meth:`to_msgpack`。"""
        from wbt.serialization import dump_msgpack

        dump_msgpack(self, path, full=full)

    def to_json(self, *, full: bool = True) -> bytes:
        """序列化为带版本 envelope 的 UTF-8 JSON 字节。"""
        from wbt.serialization import to_json

        return to_json(self, full=full)

    def dump_json(self, path: str | Path, *, full: bool = True) -> None:
        """把结果写为带版本 envelope 的 ``.json`` 文件。"""
        from wbt.serialization import dump_json

        dump_json(self, path, full=full)
