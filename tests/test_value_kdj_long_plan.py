from pathlib import Path

import pandas as pd
import pytest

from quant.application import value_kdj_long_plan as plan
from quant.features.value_kdj import peer_context


def test_industry_filter_excludes_self_and_falls_back_when_l2_has_too_few_peers():
    members = pd.DataFrame(
        {"ts_code": list("ABCDEFGHIJ"), "l1_name": "一级", "l2_name": ["二级"] * 8 + ["其他"] * 2}
    )
    base = members[["ts_code"]].assign(
        end_date="20230930", revenue=100, grossprofit_margin=10, n_cashflow_act=1
    )
    latest = base.assign(end_date="20240930", grossprofit_margin=9, n_cashflow_act=2)
    latest.loc[0, ["grossprofit_margin", "n_cashflow_act"]] = 99
    actual = peer_context("A", members, pd.concat([base, latest]), "20250115")
    assert actual == dict(
        industry="一级",
        quarter="20240930",
        peer_n=9,
        margin_change_pp=-1,
        cash_change_pp=1,
        improved=1,
    )
    assert peer_context("A", members.iloc[:8], pd.concat([base, latest]), "20250115") is None


def test_raw_observations_consume_cooldown_before_downstream_filters():
    days = pd.bdate_range("2025-01-01", periods=254).strftime("%Y%m%d")
    names = pd.DataFrame([dict(ann_date=days[0], start_date=days[0], end_date=None, name="样本")])
    events = [dict(day=days[i]) for i in (0, 252, 253)]
    assert plan._next_observation(events[:2], days, None, names, days[252]) is None
    assert plan._next_observation(events, days, None, names, days[253]) == events[2]


def test_published_empty_snapshot_and_exact_date(tmp_path: Path, monkeypatch):
    result = dict(
        version=plan.VERSION, variant="value_kdj", signal_date="2026-12-01", candidates=[]
    )
    monkeypatch.setattr(plan, "build", lambda root, day, api=None: result)
    plan.publish(tmp_path, "2026-12-01")
    folder = tmp_path / "data" / plan.FOLDER
    assert plan.read(folder) == plan.read(folder, "2026-12-01") == result
    with pytest.raises(FileNotFoundError):
        plan.read(folder, "2026-12-02")
