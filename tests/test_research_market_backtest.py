from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DIR = PROJECT_ROOT / "scripts" / "research"
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

import analyze_b1_entry_exit_grid as entry_exit  # noqa: E402
from analyze_b1_entry_exit_grid import add_future_prices  # noqa: E402
from analyze_b1_formal_combos import COMBOS, combo_mask  # noqa: E402
from refresh_chan_model_live_scores import (  # noqa: E402
    _add_predictions,
    _build_recent_feature_dataset,
    _candidate_daily_frames,
    _resolve_daily_path,
)
from quant.ml.feature_coverage import RequiredFeatureCoverageError  # noqa: E402
from train_chan_daily_models import select_live_model_features  # noqa: E402
from quant.data import MarketDataStore, MarketDataStoreConfig  # noqa: E402


class _UnifiedModel:
    feature_names_in_ = np.array(["factor_a", "factor_b"])
    selected_features_ = ["factor_a"]
    imputer = object()

    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        positive = np.full(len(frame), self.probability)
        return np.column_stack([1 - positive, positive])


def test_chan_live_score_resolver_preserves_beijing_exchange_suffix(
    monkeypatch,
    tmp_path: Path,
) -> None:
    raw_root = tmp_path / "raw"
    daily_dir = raw_root / "daily"
    monkeypatch.setenv("MARKET_DATA_BACKEND", "parquet")
    monkeypatch.setenv("MARKET_DATA_ROOT", str(raw_root))
    monkeypatch.delenv("MARKET_DATA_SQL_URL", raising=False)
    MarketDataStore(
        MarketDataStoreConfig(backend="parquet", root=raw_root)
    ).write_market_batch(
        pd.DataFrame(
            {
                "ts_code": ["920826.BJ"],
                "trade_date": ["20260729"],
                "close": [10.0],
            }
        )
    )

    resolved = _resolve_daily_path(daily_dir, "920826.BJ")

    assert resolved == daily_dir / "920826.BJ.parquet"


def test_formal_prediction_adapter_supports_unified_models(monkeypatch) -> None:
    probabilities = {
        "up5_es": 0.6,
        "up8_es": 0.7,
        "up10": 0.3,
        "down2_es": 0.2,
        "down3_es": 0.1,
    }
    monkeypatch.setattr(
        entry_exit,
        "MODEL_PATHS",
        {name: Path(f"{name}.joblib") for name in probabilities},
    )
    monkeypatch.setattr(
        entry_exit.joblib,
        "load",
        lambda path: _UnifiedModel(probabilities[path.stem]),
    )

    result = entry_exit.predict_models(pd.DataFrame({"factor_a": [1.0]}))

    assert result.iloc[0]["pred_up10"] == 0.3
    assert result.iloc[0]["pred_up10_es"] == 0.3
    assert result.iloc[0]["pred_down2_es"] == 0.2


def test_calibrated_formal_combo_masks_use_unified_probability_names() -> None:
    candidates = pd.DataFrame(
        {
            "pred_up5_es": [0.1, 0.1],
            "pred_up8_es": [0.6, 0.8],
            "pred_up10_es": [0.3, 0.1],
            "pred_down2_es": [0.2, 0.2],
            "pred_down3_es": [0.3, 0.3],
        }
    )

    assert combo_mask(candidates, COMBOS[0]).tolist() == [True, False]
    assert combo_mask(candidates, COMBOS[1]).tolist() == [False, True]


def test_add_future_prices_reads_canonical_market_partitions(monkeypatch, tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    monkeypatch.setenv("MARKET_DATA_BACKEND", "parquet")
    monkeypatch.setenv("MARKET_DATA_ROOT", str(raw_root))
    monkeypatch.delenv("MARKET_DATA_SQL_URL", raising=False)
    store = MarketDataStore(MarketDataStoreConfig(backend="parquet", root=raw_root))
    dates = ["20260715", "20260716", "20260717", "20260720"]
    store.write_market_batch(
        pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 4,
                "trade_date": dates,
                "open": [10.0, 10.1, 10.2, 10.3],
                "high": [10.2, 10.3, 10.4, 10.5],
                "low": [9.9, 10.0, 10.1, 10.2],
                "close": [10.0, 10.1, 10.2, 10.3],
                "pre_close": [9.9, 10.0, 10.1, 10.2],
            }
        )
    )
    candidates = pd.DataFrame(
        {"symbol": ["000001.SZ"], "date": [pd.Timestamp("2026-07-15")], "close": [10.0]}
    )

    result = add_future_prices(candidates, raw_root / "daily", max_hold_days=2)

    assert len(result) == 1
    assert result.iloc[0]["entry_open"] == 10.1
    assert result.iloc[0]["date_t1"] == pd.Timestamp("2026-07-16")
    assert result.iloc[0]["close_t2"] == 10.2


def test_chan_batched_histories_match_independent_sealed_reads(tmp_path: Path) -> None:
    from backtest_chan_daily import read_daily_file
    from quant.data.market_snapshot import export_market_snapshot, pinned_market_snapshot

    root = tmp_path / "raw"
    store = MarketDataStore(MarketDataStoreConfig(backend="parquet", root=root))
    symbols = [f"{i:06d}.SZ" for i in range(1, 66)]
    bars = pd.DataFrame([
        {"ts_code": s, "trade_date": date, "close": i + offset, "vol": i * 100}
        for i, s in enumerate(symbols, 1)
        for date, offset in [("20261207", 0), ("20261208", 1)]
    ])
    store.write_market_batch(bars)
    sealed = export_market_snapshot(store, tmp_path / "sealed", datasets=("daily",))
    daily = root / "daily"
    with pinned_market_snapshot(sealed.manifest_path):
        actual = dict(_candidate_daily_frames(daily, symbols))
        assert set(actual) == set(symbols)
        for symbol, frame in actual.items():
            pd.testing.assert_frame_equal(frame, read_daily_file(daily / f"{symbol}.parquet"))


def test_chan_live_features_read_canonical_market_partitions(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MARKET_DATA_BACKEND", "parquet")
    raw_root = tmp_path / "raw"
    monkeypatch.setenv("MARKET_DATA_ROOT", str(raw_root))
    daily_dir = raw_root / "daily"
    dates = pd.bdate_range("2026-01-01", periods=150)
    close = pd.Series(range(len(dates)), dtype=float) / 100 + 10.0
    store = MarketDataStore(MarketDataStoreConfig(backend="parquet", root=raw_root))
    store.write_market_batch(
        pd.DataFrame(
            {
                "ts_code": ["002440.SZ"] * len(dates),
                "trade_date": dates.strftime("%Y%m%d"),
                "date": dates,
                "open": close,
                "high": close + 0.2,
                "low": close - 0.2,
                "close": close,
                "pre_close": close.shift(1).fillna(close.iloc[0]),
                "vol": 1_000_000.0,
                "volume": 1_000_000.0,
                "amount": 10_000_000.0,
                "turnover_rate": 1.0,
            }
        )
    )
    signal_date = dates[-2]
    candidates = pd.DataFrame(
        {
            "symbol": ["002440.SZ"],
            "date": [signal_date],
            "signal_chan_daily_long": [1],
        }
    )

    result = _build_recent_feature_dataset(
        candidates,
        daily_dir,
        raw_root / "daily_basic",
        raw_root / "moneyflow",
        signal_date.strftime("%Y-%m-%d"),
        signal_date.strftime("%Y-%m-%d"),
    )

    assert len(result) == 1
    assert result.iloc[0]["symbol"] == "002440.SZ"
    assert pd.notna(result.iloc[0]["ret_20d"])


def test_chan_model_feature_contract_excludes_next_day_open_gap() -> None:
    data = pd.DataFrame(
        {
            "entry_gap_pct": [1.0, 2.0],
            "chan_stroke_amplitude": [0.1, 0.2],
            "ret_1d": [0.5, -0.2],
            "chan_score": [90.0, 95.0],
        }
    )

    features = select_live_model_features(data, data)

    assert "entry_gap_pct" not in features
    assert "chan_stroke_amplitude" not in features
    assert {"ret_1d", "chan_score"} <= set(features)


def test_chan_live_prediction_rejects_an_entirely_missing_required_feature() -> None:
    models = {
        "target_good": {
            "features": ["ret_1d", "db_volume_ratio"],
            "imputer": object(),
            "model": object(),
        }
    }

    with pytest.raises(RequiredFeatureCoverageError, match="db_volume_ratio"):
        _add_predictions(
            pd.DataFrame(
                {
                    "date": [pd.Timestamp("2026-08-12")],
                    "ret_1d": [1.0],
                    "db_volume_ratio": [np.nan],
                }
            ),
            models,
        )


def test_chan_live_turnover_history_comes_from_same_day_daily_basic(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MARKET_DATA_BACKEND", "parquet")
    raw_root = tmp_path / "raw"
    monkeypatch.setenv("MARKET_DATA_ROOT", str(raw_root))
    daily_dir = raw_root / "daily"
    daily_basic_dir = raw_root / "daily_basic"
    daily_basic_dir.mkdir(parents=True)
    dates = pd.bdate_range("2026-01-01", periods=150)
    close = pd.Series(range(len(dates)), dtype=float) / 100 + 10.0
    MarketDataStore(MarketDataStoreConfig(backend="parquet", root=raw_root)).write_market_batch(
        pd.DataFrame(
            {
                "ts_code": ["002440.SZ"] * len(dates),
                "trade_date": dates.strftime("%Y%m%d"),
                "date": dates,
                "open": close,
                "high": close + 0.2,
                "low": close - 0.2,
                "close": close,
                "pre_close": close.shift(1).fillna(close.iloc[0]),
                "pct_chg": close.pct_change().fillna(0.0) * 100,
                "vol": 1_000_000.0,
                "volume": 1_000_000.0,
                "amount": 10_000_000.0,
            }
        )
    )
    for offset, current in enumerate(dates[-30:], start=1):
        pd.DataFrame(
            {
                "ts_code": ["002440.SZ"],
                "trade_date": [current.strftime("%Y%m%d")],
                "turnover_rate": [float(offset)],
            }
        ).to_parquet(daily_basic_dir / f"{current:%Y%m%d}.parquet", index=False)
    signal_date = dates[-1]
    candidates = pd.DataFrame(
        {
            "symbol": ["002440.SZ"],
            "date": [signal_date],
            "signal_chan_daily_long": [1],
        }
    )

    result = _build_recent_feature_dataset(
        candidates,
        daily_dir,
        daily_basic_dir,
        raw_root / "moneyflow",
        signal_date.strftime("%Y-%m-%d"),
        signal_date.strftime("%Y-%m-%d"),
    )

    assert result.iloc[0]["turnover_rate"] == 30.0
    assert pd.notna(result.iloc[0]["turnover_rate_ma20"])
    assert pd.notna(result.iloc[0]["turnover_rate_rel20"])
