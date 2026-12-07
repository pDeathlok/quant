"""Post-close, per-stock price and turnover features for on-demand research."""

from __future__ import annotations

import numpy as np
import pandas as pd


PRICE_VOLUME_CANDIDATE_VERSION = "price-volume-candidates-v1"
PRICE_VOLUME_CANDIDATE_COLUMNS = (
    "overnight_return_mean_20d",
    "amplitude_std_120d",
    "turnover_rate_std_120d",
)
_KEYS = ["ts_code", "trade_date"]


def rolling_overnight_return_mean(
    open_price: pd.Series,
    reference_close: pd.Series,
    symbols: pd.Series,
    window: int,
) -> pd.Series:
    """Use the exchange reference close and preserve missing observations."""
    gap = open_price.where(open_price.gt(0)) / reference_close.where(reference_close.gt(0)) - 1
    return gap.groupby(symbols, sort=False).transform(
        lambda values: values.rolling(window, min_periods=window).mean()
    )


def _daily_fields(source: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    frame = source[[*_KEYS, *fields]].copy()
    dates = pd.to_datetime(frame["trade_date"].astype(str), format="%Y%m%d", errors="raise")
    frame["trade_date"] = dates.dt.strftime("%Y%m%d")
    if frame[_KEYS].isna().any().any() or frame.duplicated(_KEYS).any():
        raise ValueError("Expected one observation per stock and trade date")
    frame[fields] = frame[fields].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    return frame


def calculate_price_volume_candidates(
    daily: pd.DataFrame,
    daily_basic: pd.DataFrame,
) -> pd.DataFrame:
    """Align unadjusted OHLCV and daily_basic by exact Tushare stock/date keys.

    Windows count observed stock bars. The 120-bar statistics require 100
    valid values, including the current bar, and use sample standard deviation.
    Turnover is in percentage points, as supplied by daily_basic.
    """
    market = _daily_fields(daily, ["open", "high", "low", "pre_close"])
    basic = _daily_fields(daily_basic, ["turnover_rate"])
    frame = market.merge(basic, on=_KEYS, how="left", validate="one_to_one")
    frame = frame.sort_values(_KEYS, ignore_index=True)
    symbols = frame["ts_code"]
    reference_close = frame["pre_close"]
    amplitude = (frame["high"] - frame["low"]).where(
        frame["low"].gt(0) & frame["high"].ge(frame["low"])
    ) / reference_close.where(reference_close.gt(0))
    turnover = frame["turnover_rate"].where(frame["turnover_rate"].ge(0))

    overnight, amplitude_std, turnover_std = PRICE_VOLUME_CANDIDATE_COLUMNS
    result = frame[_KEYS].copy()
    result[overnight] = rolling_overnight_return_mean(
        frame["open"], reference_close, symbols, 20
    )
    for name, values in ((amplitude_std, amplitude), (turnover_std, turnover)):
        result[name] = values.groupby(symbols, sort=False).transform(
            lambda group: group.rolling(120, min_periods=100).std(ddof=1)
        ).where(values.notna())
    return result
