"""Funding is a cash flow, not alpha; the old execution ABI is unchanged."""
import ctypes
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest

from test_index_futures_portfolio import engine, inputs, run
from index_futures_open_funding import fund_account, profit_metrics


@pytest.fixture(scope='module')
def funded(engine):
    source=Path(__file__).resolve().parents[1]/'scripts/research/index_futures_portfolio_fast.cpp'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    lib=ctypes.CDLL(str(Path(tempfile.gettempdir())/f'index_futures_portfolio_{digest}.dylib'))
    _,ptr,iptr=engine
    fn=lib.open_funding_replay
    fn.argtypes=[ptr]*5+[iptr]*2+[ctypes.c_int]*7+[ctypes.c_double]*4+[ptr]*3
    fn.restype=ctypes.c_int
    def execute(values,margin,capital=100.,family=4):
        x,f,e,cov,cal=values;n=len(x);vol=np.zeros((n,4,2,8))
        schedule=np.full(n,family,dtype=np.int32);out=np.zeros(9);daily=np.zeros((n,34))
        events=np.zeros((n,4,6))
        status=fn(*(a.ctypes.data_as(ptr) for a in (x,f,e,cov,vol)),
            cal.ctypes.data_as(iptr),schedule.ctypes.data_as(iptr),n,0,n,0,6,0,0,
            capital,.00012536,margin,0.,out.ctypes.data_as(ptr),daily.ctypes.data_as(ptr),events.ctypes.data_as(ptr))
        assert status==0
        return daily
    return execute


def test_funding_removes_capital_and_margin_gates_without_removing_lot_cap(engine,funded):
    values=inputs()
    _,old=run(engine,values,4,capital=100.)
    assert not old[:,2].any()
    a=funded(values,.15);b=funded(values,.8)
    assert np.all(a[:,2]==2) and np.all(abs(a[:,14:18])<=1)
    assert (a[:,1]<0).any()  # synthetic profit balance may cross zero
    assert not a[:,4:6].any()
    np.testing.assert_array_equal(a[:,np.r_[0:8,9:34]],b[:,np.r_[0:8,9:34]])


def test_absolute_risk_budget_is_not_a_hidden_cap(funded):
    values=inputs();values[3][:]*=100
    assert np.all(funded(values,.25,family=5)[:,2]==2)


def points(rows):
    return pd.DataFrame(rows,columns=['date','phase','pnl','margin','release','schedule_release'])


def test_deposits_do_not_restore_trading_pnl_and_release_needs_prior_settlement():
    p=points([('20260102','open',0.,600.,True,False),
              ('20260102','settle',-100.,600.,False,True),
              ('20260105','open',-100.,0.,True,False),
              ('20260105','settle',-100.,0.,False,True),
              ('20260106','open',-100.,0.,True,False)])
    flow,s=fund_account(p,initial=500.)
    assert s['peak_extra']==200 and s['cumulative_in']==200
    assert flow.extra.tolist()==[100.,200.,200.,200.,0.]
    assert flow.equity.iloc[-1]==400 and s['final_unreturned']==0
    assert s['longest_calendar_span']==4
    held,h=fund_account(p,initial=500.,withdraw=False)
    assert h['final_unreturned']==200 and held.equity.iloc[-1]==600
    np.testing.assert_array_equal(held.pnl,flow.pnl)


def test_funding_is_causal_and_unrecovered_loss_is_not_margin():
    p=points([('20260102','open',0.,600.,True,False),
              ('20260102','settle',-700.,0.,False,True)])
    a,s=fund_account(p,initial=500.)
    later=pd.concat([p,points([('20260105','open',1000.,0.,True,False)])],ignore_index=True)
    b,_=fund_account(later,initial=500.)
    pd.testing.assert_frame_equal(a,b.iloc[:2])
    assert s['final_unreturned']==200 and s['final_releasable']==0 and s['open_episodes']==1


def test_fixed_base_drawdown_can_exceed_100_percent():
    d=np.zeros((2,34));d[:,0]=[100000.,-700000.]
    m=profit_metrics(d)
    assert m['base_return']==-1.2 and m['base_drawdown']==1.4
