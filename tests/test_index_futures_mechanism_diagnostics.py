"""Diagnostic arithmetic and labels must not confuse future outcomes with gates."""
from types import SimpleNamespace

import numpy as np
import pytest

from index_futures_mechanism_diagnostics import required_equity, shock_flags, local_hold_outcome, shadow_candidates


def test_required_equity_exactly_matches_reserve_boundary():
    n = np.array([1_100_000., 800_000.]); s = np.array([1., -1.]); v = np.array([.05, .08])
    costs = 300.; margin = .25
    needed = required_equity(n, s, v, margin, costs)
    def permitted(equity):
        cash = equity-costs
        return equity >= n.sum()*margin+costs and cash-n@v-n.dot(1-s*v)*margin >= .2*cash-1e-8
    assert permitted(needed) and not permitted(needed-.01)


def test_ac_can_trigger_without_gk_and_short_is_symmetric():
    v = np.array([1., 2., .1, 1., .1, 100., .2, .01])
    assert shock_flags(v, 1) == (True, False, True)
    v[1:3] = [.1, 2.]; v[4] = .9
    assert shock_flags(v, -1) == (True, False, True)


def example_path():
    # A pre-existing long: at decision open 100, then open102, next open99.
    d = np.zeros((4, 34)); d[:, 10] = 0; d[:3, 14] = 1
    d[1, 22] = 2.; d[2, 22] = -3.; d[3, 22] = -.99
    prices = dict(opening=np.array([[99.], [100.], [102.], [99.]]),
                  ending=np.array([[100.], [102.], [99.], [99.]]),
                  settle=np.array([[100.], [101.], [100.], [99.]]))
    data = np.ones((4, 4, 17))
    e = SimpleNamespace(data=data, audit_prices=prices, dates=["d0", "d1", "d2", "d3"], ends=["d1", "d2", "d3", "d4"])
    return e, d


def test_local_label_includes_exit_cost_and_immediate_liquidation_comparator():
    e, d = example_path()
    out = local_hold_outcome(e, d, 0, 1, 0, .01)
    assert out["hold_minus_exit"] == pytest.approx(-.99)  # (2-3-.99)-(-1)
    assert out["maturity"] == "d3" and out["ended_native"]
    assert out["adverse_increment"] == pytest.approx(.99)


def test_horizon_liquidation_does_not_include_later_exit_or_new_trades():
    e, d = example_path()
    out = local_hold_outcome(e, d, 0, 1, 0, .01, horizon=1)
    assert out["hold_minus_exit"] == pytest.approx(1.98)  # 2-1.02+1
    d[2:, 22] = 1e9
    assert local_hold_outcome(e, d, 0, 1, 0, .01, horizon=1) == out


def test_terminal_incomplete_hold_label_is_censored():
    e, d = example_path(); d[3, 14] = 1
    out = local_hold_outcome(e, d, 0, 1, 0, .01)
    assert out["censored"] and np.isnan(out["hold_minus_exit"])


def test_native_exit_now_has_zero_increment():
    e, d = example_path(); d[1, 14] = 0; d[1, 22] = -1.
    out = local_hold_outcome(e, d, 0, 1, 0, .01)
    assert out["hold_minus_exit"] == 0 and out["label_sessions"] == 0


def test_shadow_features_do_not_use_future_data():
    data = np.ones((4, 4, 17)); data[:, :, 1] = 2000; data[:, :, 4] = 300
    data[:, :, 5] = .01; data[:, :, 7:9] = [.8, .1]; data[:, :, 13] = 0
    ev = np.ones((4, 4, 2, 2, 2, 6, 3)); ev[..., 0] = .8; ev[..., 1] = .03; ev[..., 2] = .01
    vol = np.ones((4, 4, 2, 8)); vol[..., 5] = 2000
    tails = np.ones((4, 4, 2, 4, 2, 3)); tails[..., 0] = 20000; tails[..., 1] = 22000; tails[..., 2] = 10000
    e = SimpleNamespace(data=data, old=SimpleNamespace(evidence=ev), vol=vol, products=["IC", "IF", "IH", "IM"])
    args = (1, 0, 1, 0, 500000., 600000., 0, 10000., False, "quote_slip1_m15")
    before = shadow_candidates(e, tails, *args)
    data[2:] = np.nan; ev[2:] = np.nan; vol[2:] = np.nan; tails[2:] = np.nan
    assert shadow_candidates(e, tails, *args) == before
    assert all(r["signal_ok"] and r["funds_ok"] and r["sigma_ok"] and r["es_ok"] and r["utility_ok"] for r in before)
