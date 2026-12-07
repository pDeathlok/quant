"""Two-lot cash accounting, reserve sizing and frozen model direction."""
import numpy as np
import pytest

from test_index_futures_risk_paths import scenario
from test_index_futures_funded import row
from evaluate_index_futures_risk_paths import risk_replay
from compare_index_futures_adaptation import trade_episodes
from refine_index_futures_adaptation import switch_cost


@pytest.mark.parametrize("direction",[1,-1])
def test_two_lot_roll_and_terminal_fees_reconcile(direction):
    groups,opens,closes=scenario([1000,1010,1020,1030],[1000,1005,1015],direction,roll=True)
    ledger,_,trace=risk_replay(groups,opens,closes,.00012536,.15,max_lots=2,trace=True)
    assert ledger.gross_lots.eq(2).all()
    assert trace.selected_lots.iloc[0]==2
    expected_fees=2*300*.00012536*(1000+2*1010+1030)
    assert np.isclose(ledger.fees.sum(),expected_fees)
    assert np.isclose(ledger.pnl.sum(),direction*2*30*300-expected_fees)
    trades=trade_episodes(ledger,opens,.00012536)
    assert len(trades)==1
    assert np.isclose(trades.pnl.sum(),ledger.pnl.sum())


def test_margin_only_two_lots_is_rejected_by_original_reserve():
    groups,opens,closes=scenario([3937,3937],[3937])
    assert 2*3937*300*.15<500000
    ledger,_,_=risk_replay(groups,opens,closes,.00012536,.15,max_lots=2)
    assert ledger.gross_lots.tolist()==[1]


def test_never_adds_to_existing_position_after_large_gain():
    groups,opens,closes=scenario([3937,5000,5000],[3937,5000])
    ledger,_,_=risk_replay(groups,opens,closes,0,.15,max_lots=2)
    assert ledger.gross_lots.tolist()==[1,1]


def test_two_lot_exit_model_receives_direction_not_quantity():
    groups,opens,closes=scenario([1000]*4,[1000]*3,-1)
    observed=[]
    def exit_model(day,entry,row,direction):
        observed.append(direction)
        return True,dict(exit_action="learned_exit")
    ledger,_,_=risk_replay(groups,opens,closes,.00012536,.15,max_lots=2,exit_decider=exit_model)
    assert observed==[-1]
    assert ledger.gross_lots.tolist()==[2,0,0]
    assert np.isclose(ledger.fees.sum(),4*1000*300*.00012536)


def test_opening_gap_can_force_two_lot_exit_without_topup():
    groups,opens,closes=scenario([2000,1400,1400],[2000,1400])
    groups[0][0].entry_settle=1400
    ledger,_,_=risk_replay(groups,opens,closes,0,.15,capital=400000,max_lots=2)
    assert ledger.gross_lots.tolist()==[2,0]
    assert ledger.settlement_breach.iloc[0]
    assert ledger.forced_exit.iloc[1]
    np.testing.assert_allclose(ledger.equity,400000+ledger.pnl.cumsum())


def test_switch_hurdle_includes_two_lot_close_and_new_position():
    r=row(price=1000)
    positions={"IF2206":(2,300000)}
    assert np.isclose(switch_cost([r],positions,500000,.0003,.15,max_lots=2),360)
    assert np.isclose(switch_cost([r],positions,500000,.0003,.15,max_lots=1),270)


def test_invalid_cap_is_rejected():
    with pytest.raises(ValueError,match="max_lots"):
        risk_replay([],{}, {}, .0003,.15,max_lots=3)
