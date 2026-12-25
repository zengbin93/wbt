"""BacktestResult 的 MessagePack 交换格式读写。

定位：**完整嵌套结果对象**（``BacktestResult.to_dict``）在 Python/Rust 之间的二进制
交换格式。不替代 Arrow IPC / Parquet 处理收益曲线、rolling、drawdowns、key_trades 等
列式表格热数据。

封装格式（envelope）::

    {
        "format": "wbt.backtest_result",
        "format_version": 2,
        "full": full,
        "payload": result.to_dict(full=full),
    }

第一版 ``load_msgpack`` 返回 ``dict`` payload，不反构造成 ``BacktestResult``：后者的懒加载
字段依赖私有源对象 ``_wb``，落盘结果无从恢复，强行还原只会得到半残对象。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from wbt.result import BacktestResult

FORMAT = "wbt.backtest_result"
FORMAT_VERSION = 2

# v2 minimum payload contract; v1 stays readable without retroactive validation.
BASE_FIELDS = {
    "start_date": str,
    "end_date": str,
    "symbol_count": int,
    "weight_type": str,
    "yearly_days": int,
    "dates": list,
    "year_starts": list,
    "curves": dict,
    "return_dist": dict,
    "monthly": dict,
    "symbol_returns": dict,
    "pairs_dist": dict,
    "stats": dict,
    "stats_by_side": dict,
}
FULL_FIELDS = {
    "curves_voladj": dict,
    "drawdowns": list,
    "key_trades": dict,
    "verdict": dict,
    "verdict_recent": dict,
    "yearly_returns": dict,
    "rolling": dict,
    "segment_comparison": dict,
}


def _require_msgpack():
    try:
        import msgpack
    except ImportError as e:  # pragma: no cover - 依赖缺失路径
        raise ImportError(
            "msgpack is required for BacktestResult MessagePack I/O; install with `pip install wbt[msgpack]`"
        ) from e
    return msgpack


def _encode(result: BacktestResult, full: bool, codec: str) -> bytes:
    from wbt.result import BacktestResult

    # Only sealed native snapshots are immutable. Never cache a custom
    # to_dict() or a mutable payload. Bound retained bytes per snapshot.
    cacheable = type(result) is BacktestResult and type(full) is bool and "to_dict" not in vars(result)
    key = (codec, FORMAT_VERSION, full)
    cache = vars(result).get("_wire_bytes", {}) if cacheable else {}
    if key in cache:
        return cache[key]
    envelope = _envelope(result, full=full)
    if codec == "msgpack":
        encoded = cast(bytes, _require_msgpack().packb(envelope, use_bin_type=True))
    else:
        encoded = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    if cacheable and sum(map(len, cache.values())) + len(encoded) <= 4 * 1024 * 1024:
        vars(result)["_wire_bytes"] = {**cache, key: encoded}
    return encoded


def to_msgpack(result: BacktestResult, *, full: bool = True) -> bytes:
    """把 ``BacktestResult`` 编码为 MessagePack 字节。"""
    return _encode(result, full, "msgpack")


def to_json(result: BacktestResult, *, full: bool = True) -> bytes:
    """把 ``BacktestResult`` 编码为 UTF-8 JSON 字节。"""
    return _encode(result, full, "json")


def dump_msgpack(result: BacktestResult, path: str | Path, *, full: bool = True) -> None:
    """把 ``BacktestResult`` 写为 ``.msgpack`` 文件。"""
    Path(path).write_bytes(to_msgpack(result, full=full))


def dump_json(result: BacktestResult, path: str | Path, *, full: bool = True) -> None:
    """把结果写为带版本 envelope 的 ``.json`` 文件。"""
    Path(path).write_bytes(to_json(result, full=full))


def load_msgpack(path: str | Path) -> dict[str, Any]:
    """读取 ``.msgpack`` 文件，校验封装头后返回 ``dict`` payload。

    ``format`` 不匹配或 ``format_version`` 未知时抛 ``ValueError``。
    """
    msgpack = _require_msgpack()
    envelope = msgpack.unpackb(Path(path).read_bytes(), raw=False)
    return _unwrap(envelope)


def load_json(path: str | Path) -> dict[str, Any]:
    """读取并校验带版本 envelope 的 JSON 文件。"""
    return _unwrap(json.loads(Path(path).read_bytes()))


def assert_payload_equal(left: Any, right: Any, path: str = "payload") -> None:
    """递归比较 wire payload，值和 Python 类型都必须相同。"""
    if type(left) is not type(right):
        raise AssertionError(f"type mismatch at {path}: {type(left).__name__} != {type(right).__name__}")
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError(f"key mismatch at {path}: {left.keys()!r} != {right.keys()!r}")
        for key in left:
            assert_payload_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, list):
        if len(left) != len(right):
            raise AssertionError(f"length mismatch at {path}: {len(left)} != {len(right)}")
        for index, value in enumerate(left):
            assert_payload_equal(value, right[index], f"{path}[{index}]")
    elif left != right:
        raise AssertionError(f"value mismatch at {path}: {left!r} != {right!r}")


def _envelope(result: BacktestResult, *, full: bool) -> dict[str, Any]:
    from wbt.result import BacktestResult

    payload = result.to_dict(full=full)
    if type(result) is BacktestResult and "to_dict" not in vars(result):
        # BacktestResult.to_dict has already normalized its entire tree.
        _validate_json_value(payload)
    else:
        payload = _normalize_payload(payload)
    _validate_payload(payload, full)
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "full": full,
        "payload": payload,
    }


def _normalize_payload(payload: Any) -> dict[str, Any]:
    from wbt.result import _json_safe

    normalized = _json_safe(payload)
    if not isinstance(normalized, dict):
        raise TypeError("BacktestResult payload must be a mapping")
    _validate_json_value(normalized)
    return normalized


def _validate_json_value(value: Any, path: str = "payload") -> None:
    # Keep components on a stack; format a path only if validation fails.
    parts: list[str | int] = []

    def location() -> str:
        return path + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in parts)

    def visit(item: Any) -> None:
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError(f"non-finite float at {location()}")
        elif item is None or isinstance(item, (bool, str, int)):
            return
        elif isinstance(item, list):
            for index, child in enumerate(item):
                parts.append(index)
                visit(child)
                parts.pop()
        elif isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise TypeError(f"object key at {location()} must be a string, got {type(key).__name__}")
                parts.append(key)
                visit(child)
                parts.pop()
        else:
            raise TypeError(f"unsupported JSON value at {location()}: {type(item).__name__}")

    visit(value)


def _unwrap(envelope: Any) -> dict[str, Any]:
    if not isinstance(envelope, dict):
        raise ValueError(f"invalid msgpack envelope: expected mapping, got {type(envelope).__name__}")
    fmt = envelope.get("format")
    if type(fmt) is not str or fmt != FORMAT:
        raise ValueError(f"unexpected format {fmt!r}, expected {FORMAT!r}")
    version = envelope.get("format_version")
    if type(version) is not int or version not in (1, FORMAT_VERSION):
        raise ValueError(f"unsupported format_version {version!r}, expected 1 or {FORMAT_VERSION}")
    payload = envelope.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("invalid msgpack envelope: missing or malformed payload")
    _validate_json_value(payload)
    if version == FORMAT_VERSION:
        _validate_payload(payload, envelope.get("full"))
    return payload


def _validate_payload(payload: dict[str, Any], full: Any) -> None:
    """Validate v2 structural minimum; unknown additive fields are preserved."""
    if type(full) is not bool:
        raise ValueError("invalid full: expected boolean")
    required = {**BASE_FIELDS, **(FULL_FIELDS if full else {})}
    for key, kind in required.items():
        if type(payload.get(key)) is not kind:
            raise ValueError(f"invalid payload.{key}: expected {kind.__name__}")
    if not full and FULL_FIELDS.keys() & payload.keys():
        raise ValueError("full=False payload must omit full-only fields")
    n = len(payload["dates"])
    for name in ("多空", "多头", "空头", "基准", "超额"):
        curve = payload["curves"].get(name)
        if not isinstance(curve, dict):
            raise ValueError(f"invalid payload.curves.{name}: expected mapping")
        for field in ("daily", "cum", "drawdown"):
            values = curve.get(field)
            if not isinstance(values, list) or len(values) != n:
                raise ValueError(f"invalid payload.curves.{name}.{field}: must align with dates")
