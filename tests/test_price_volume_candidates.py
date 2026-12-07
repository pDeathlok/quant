from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.features.factor_execution import build_factor_execution_plan
from quant.features.factor_registry import FACTOR_REGISTRY
from quant.features.price_volume_candidates import (
    PRICE_VOLUME_CANDIDATE_COLUMNS,
    calculate_price_volume_candidates,
)
from quant.features.selector_buy_hold_factor_contract import (
    SELECTOR_BUY_HOLD_CANDIDATE_FACTOR_COLUMNS,
)


def _inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    days = pd.bdate_range("2025-01-01", periods=125).strftime("%Y%m%d")
    offset = np.arange(len(days), dtype=float)
    market = pd.DataFrame(
        {
            "ts_code": "000001.SZ",
            "trade_date": days,
            "pre_close": 10.0,
            "open": 10.0 + offset / 10,
            "high": 20.0 + offset / 10,
            "low": 9.0,
        }
    )
    basic = market[["ts_code", "trade_date"]].assign(turnover_rate=offset / 100)
    return market, basic


def test_price_volume_candidates_match_independent_windows() -> None:
    market, basic = _inputs()
    frame = calculate_price_volume_candidates(market.iloc[::-1], basic.iloc[::-1])
    gap, amplitude, turnover = PRICE_VOLUME_CANDIDATE_COLUMNS
    assert frame[gap].iloc[:19].isna().all()
    assert frame[[amplitude, turnover]].iloc[:99].isna().all().all()
    assert frame.loc[19, gap] == pytest.approx(np.mean(market.open.iloc[:20] / 10 - 1))
    assert frame.loc[99, amplitude] == pytest.approx(
        np.std((market.high.iloc[:100] - 9) / 10, ddof=1)
    )
    assert frame.loc[124, turnover] == pytest.approx(np.std(basic.turnover_rate.iloc[-120:], ddof=1))


def test_candidate_alignment_preserves_missing_and_partition_independence() -> None:
    market, basic = _inputs()
    basic = basic.drop(index=120)
    basic_with_other_stock = pd.concat(
        [basic, basic.assign(ts_code="000002.SZ", turnover_rate=42)], ignore_index=True
    )
    market_with_other_stock = pd.concat(
        [market, market.assign(ts_code="000002.SZ", open=10.0)], ignore_index=True
    )
    both = calculate_price_volume_candidates(market_with_other_stock, basic_with_other_stock)
    alone = calculate_price_volume_candidates(market, basic)
    pd.testing.assert_frame_equal(both[both.ts_code.eq("000001.SZ")], alone)
    assert pd.isna(alone.loc[120, "turnover_rate_std_120d"])
    assert alone.loc[124, "turnover_rate_std_120d"] == pytest.approx(
        np.std(basic.loc[5:, "turnover_rate"], ddof=1)
    )

    market.loc[124, "pre_close"] = 0
    revised = calculate_price_volume_candidates(market, basic)
    pd.testing.assert_frame_equal(revised.iloc[:124], alone.iloc[:124])
    assert pd.isna(revised.loc[124, "overnight_return_mean_20d"])
    assert pd.isna(revised.loc[124, "amplitude_std_120d"])
    with pytest.raises(ValueError, match="one observation"):
        calculate_price_volume_candidates(market, pd.concat([basic, basic.iloc[:1]]))


def test_candidates_have_an_on_demand_calculator_only() -> None:
    names = set(PRICE_VOLUME_CANDIDATE_COLUMNS)
    registered = {factor.name: factor for factor in FACTOR_REGISTRY}
    assert all(registered[name].lifecycle == "research_candidate" for name in names)
    assert all(registered[name].role == "research_feature" for name in names)
    assert names.isdisjoint(SELECTOR_BUY_HOLD_CANDIDATE_FACTOR_COLUMNS)
    (calculator,) = build_factor_execution_plan(names)
    assert set(calculator.produces) == names
    assert calculator.calculator_id == "price_volume_candidates"
    assert calculator.materialization == "on_demand"
    assert calculator not in build_factor_execution_plan()
