"""打印策略数据的详细信息。"""

from __future__ import annotations

import pandas as pd
from loguru import logger


def log_strategy_info(strategy: str, df: pd.DataFrame) -> None:
    """打印策略数据详情，包括每个品种的数据详情。"""
    logger.info("-" * 100)
    if df.empty:
        logger.warning(f"策略 {strategy} 数据为空！")
        return

    df = df.loc[:, [c for c in ("dt", "symbol", "weight") if c in df]].assign(dt=pd.to_datetime(df["dt"]))

    logger.info(f"策略 {strategy} 数据详情：")
    logger.info(f"  总记录数: {len(df)}")
    logger.info(f"  时间范围: {df['dt'].min()} ~ {df['dt'].max()}; 时间点数: {df['dt'].nunique()}")
    logger.info(f"  品种数量: {df['symbol'].nunique()}")
    logger.info("  品种详情:")
    measures = {"rows": ("dt", "size"), "first": ("dt", "min"), "last": ("dt", "max")}
    if "weight" in df.columns:
        measures.update(low=("weight", "min"), high=("weight", "max"), avg=("weight", "mean"))
    summary = df.groupby("symbol", observed=True).agg(**measures)
    for row in summary.itertuples():
        message = f"    {row.Index}: 记录数={row.rows}, 时间={row.first}~{row.last}"
        if "weight" in df.columns:
            message += f", 权重范围=[{row.low:.3f}, {row.high:.3f}], 平均={row.avg:.3f}"
        logger.info(message)

    if "weight" in df.columns:
        null_w = int(df["weight"].isnull().sum())
        zero_w = int((df["weight"] == 0).sum())
        if null_w or zero_w:
            logger.warning(f"  数据质量提醒: 空权重={null_w}, 零权重={zero_w}")
    logger.info("-" * 100)
