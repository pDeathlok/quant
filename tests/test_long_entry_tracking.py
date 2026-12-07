import pytest

from quant.application.long_entry_tracking import evaluate, tracked, save


@pytest.mark.parametrize(
    "price,expected", [(9.70, True), (10.30, True), (10.31, False), (9.69, False)]
)
def test_exact_gap_limit(price, expected):
    r = evaluate(price, 10, stock=True, risk=False, upper=11, volume=1)
    assert r["triggered"] == expected
    assert bool(r["shares"]) == expected


def test_unknown_risk_and_large_lot():
    assert evaluate(10.0, 10.0, stock=True, risk=None, upper=11, volume=1)["status"] == "待核实"
    assert (
        evaluate(410.0, 410.0, stock=True, risk=False, upper=450, volume=1)["status"]
        == "触发未建仓"
    )


def test_verified_cohort_and_separate_intraday_observation(tmp_path):
    items = [{"ts_code": "A"}]
    for phase in ("open", "close"):
        save(tmp_path, "value_kdj", "20261202", "20261203", items, phase, [{"status": "跳过"}])
    assert tracked(tmp_path, "value_kdj", "2026-12-02", items)["phase"] == "close"
    assert not tracked(tmp_path, "value_kdj", "2026-12-02", [{"ts_code": "B"}])["rows"]
