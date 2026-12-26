import json

import numpy as np
import pandas as pd
import pytest

from wbt import WeightBacktest


@pytest.mark.parametrize(
    "name,value", [("fee_rate", 0.1), ("digits", 6), ("weight_type", "cs"), ("yearly_days", 365), ("symbols", [])]
)
def test_effective_configuration_is_read_only(wb, name, value):
    original = getattr(wb, name)
    with pytest.raises(AttributeError):
        setattr(wb, name, value)
    assert getattr(wb, name) == original


def test_configuration_rejects_invalid_weight_type(sample_dfw):
    with pytest.raises(ValueError, match="invalid weight_type"):
        WeightBacktest(sample_dfw, weight_type="invalid")


@pytest.mark.parametrize("weight_type", ["ts", "cs"])
def test_configuration_reports_effective_fee_default(sample_dfw, weight_type):
    wb = WeightBacktest(sample_dfw, weight_type=weight_type, fee_rate=None)
    assert wb.weight_type == weight_type
    assert wb.fee_rate == 0.0002
    assert not wb.long_daily_return.empty


def test_input_and_table_mutation_do_not_change_snapshot(wb, sample_dfw):
    before = wb.to_result().to_dict(full=True)
    sample_dfw["price"] = 1.0
    detached_input = wb.dfw
    detached_input["price"] = 1.0
    wb.symbols.clear()
    for name in ["dailys", "daily_return", "pairs", "alpha", "aggregated_pairs"]:
        frame = getattr(wb, name)
        frame.drop(frame.index, inplace=True)
    assert wb.to_result().to_dict(full=True) == before


def test_snapshot_properties_keep_docstrings(wb):
    """快照属性的 docstring 不因 cached_property 包装而丢失（help/IDE 可见）。"""
    result = wb.to_result()
    for name in [
        "verdict",
        "verdict_recent",
        "drawdowns",
        "key_trades",
        "yearly_returns",
        "rolling",
        "segment_comparison",
        "curves_voladj",
    ]:
        doc = getattr(type(result), name).__doc__
        assert doc and doc.strip(), f"快照属性 {name} 的 docstring 丢失"


def test_nested_snapshot_is_read_only_and_export_is_detached(wb):
    result = wb.to_result()
    before = result.to_dict(full=True)
    with pytest.raises(AttributeError):
        result.yearly_days = 365
    with pytest.raises(AttributeError):
        result.verdict = {}
    with pytest.raises(AttributeError):
        del result.curves
    with pytest.raises(TypeError):
        result.stats["年化收益"] = 99
    with pytest.raises(TypeError):
        result.curves["多空"] = result.curves["多头"]
    with pytest.raises(ValueError):
        result.curves["多空"].daily[0] = 99
    with pytest.raises(ValueError):
        result.curves_voladj["多空"].daily.setflags(write=True)
    with pytest.raises(TypeError):
        result.verdict["is_good"] = False
    exported = result.to_dict(full=True)
    exported["curves"]["多空"]["daily"].clear()
    exported["curves_voladj"]["多空"]["cum"].clear()
    exported["pairs_dist"]["holds"].clear()
    exported["monthly"]["years"].clear()
    exported["stats"].clear()
    assert result.to_dict(full=True) == before
    json.dumps(before, allow_nan=False)


def test_new_backtest_recomputes_without_changing_old_result(wb, sample_dfw):
    result = wb.to_result()
    before = result.to_dict(full=True)
    changed = WeightBacktest(sample_dfw, fee_rate=0.1, weight_type="cs", yearly_days=365)
    assert changed.to_result().yearly_days == 365
    assert not np.array_equal(changed.daily_return["total"], wb.daily_return["total"])
    assert result.to_dict(full=True) == before
    pd.testing.assert_frame_equal(wb.dfw, sample_dfw.astype({"weight": float, "price": float}))


@pytest.mark.filterwarnings("ignore:Setting the (shape|dtype|strides) on a NumPy array:DeprecationWarning")
def test_snapshot_array_metadata_is_local_to_each_view(wb):
    result = wb.to_result()
    before = result.to_dict(full=True)
    daily = result.curves["多空"].daily
    assert np.shares_memory(daily, result.curves["多空"].daily)
    daily.dtype = np.int64
    result.dates.shape = (1, -1)
    result.monthly.text.shape = (-1,)
    result.curves_voladj["多空"].cum.strides = (0,)
    result.rolling.sharpe.shape = (1, -1)
    holds = result.pairs_dist.holds
    direction = next(iter(holds))
    holds[direction].shape = (1, -1)
    assert holds[direction].ndim == 1
    assert holds.copy()[direction].ndim == 1
    assert result.to_dict(full=True) == before


@pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
def test_arrays_in_nested_stats_sequences_keep_their_wire_type(sample_dfw):
    class ExtendedBacktest(WeightBacktest):
        @property
        def stats(self):
            return {**super().stats, "custom": [np.array([1, 2])]}

    result = ExtendedBacktest(sample_dfw).to_result()
    result.stats["custom"][0].shape = (1, 2)
    assert result.stats["custom"][0].shape == (2,)
    assert json.loads(result.to_json(full=False))["payload"]["stats"]["custom"] == [[1, 2]]
