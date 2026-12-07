"""Causal OHLC features, profit gating and recovery-state execution tests."""
import ctypes
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest

from test_index_futures_portfolio import engine,inputs
from index_futures_volatility import contract_features


@pytest.fixture(scope="module")
def vol_engine(engine):
    source=Path(__file__).resolve().parents[1]/"scripts/research/index_futures_portfolio_fast.cpp"
    digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    lib=ctypes.CDLL(str(Path(tempfile.gettempdir())/f"index_futures_portfolio_{digest}.dylib"))
    _,ptr,iptr=engine;fn=lib.volatility_replay
    fn.argtypes=[ptr]*5+[iptr]*2+[ctypes.c_int]*7+[ctypes.c_double]*4+[ptr]*3
    fn.restype=ctypes.c_int
    return fn,ptr,iptr


def signal_inputs(days=7):
    values=inputs(days);values[0][:,1:,0]=0;values[4][:]=1
    v=np.ones((days,4,2,8));v[:,:,:,1:4]=.5;v[:,:,:,4]=.5
    v[:,:,:,5]=2000;v[:,:,:,6]=.2;v[:,:,:,7]=.01
    return values,v


def run(engine,values,vol,overlay):
    fn,ptr,iptr=engine;x,f,e,cov,cal=values;n=len(x)
    schedule=np.zeros(n,dtype=np.int32);out=np.zeros(9);d=np.zeros((n,34));events=np.zeros((n,4,6))
    status=fn(*(a.ctypes.data_as(ptr) for a in (x,f,e,cov,vol)),cal.ctypes.data_as(iptr),schedule.ctypes.data_as(iptr),
        n,0,n,0,6,0,overlay,500000.,.00012536,.15,0.,out.ctypes.data_as(ptr),d.ctypes.data_as(ptr),events.ctypes.data_as(ptr))
    assert status==0
    return d,events


def test_loss_exit_protects_first_position_but_profit_only_does_not(vol_engine):
    values,v=signal_inputs();v[1,0,0,1:4]=2;v[1,0,0,4]=.1
    v[1,0,0,5]=1980;values[0][0,0,2]=1980;values[0][1,0,1]=1980
    shock,ev=run(vol_engine,values,v,2);profit,_=run(vol_engine,values,v,1)
    assert shock[1,2]==0 and profit[1,2]==1
    assert shock[1,18]==7 and ev[1,0,1]<0
    assert shock[2,2]==1  # no same-open reentry, next global entry day allowed


def test_profit_gate_uses_previous_close_not_future_overnight_gap(vol_engine):
    values,v=signal_inputs();v[1,0,0,1:4]=2;v[1,0,0,4]=.1;v[1,0,0,5]=2010
    records=[]
    for opening in (1700.,2200.):
        changed=tuple(a.copy() for a in values)
        changed[0][0,0,2]=opening;changed[0][1,0,1]=opening
        d,ev=run(vol_engine,changed,v,1)
        assert d[1,2]==0
        records.append(ev[1,0,1])
    np.testing.assert_allclose(records,[3000-600000*.00012536-603000*.00012536]*2)


def test_profit_gate_deducts_both_paid_and_hypothetical_exit_cost(vol_engine):
    values,v=signal_inputs();v[1,0,0,1:4]=2;v[1,0,0,4]=.1;v[1,0,0,5]=2000.1
    d,ev=run(vol_engine,values,v,1)
    assert d[1,2]==1 and not ev[:,:,0].any()


def test_short_exit_is_symmetric(vol_engine):
    values,v=signal_inputs();values[0][:,:,7]=.1;values[0][:,:,8]=.8
    values[1][:,:,:,:,4]=-1
    v[1,0,0,2:4]=2;v[1,0,0,4]=.9
    d,ev=run(vol_engine,values,v,2)
    assert d[0,14]==-1 and d[1,2]==0 and ev[1,0,2]==3


def test_cooldown_needs_two_calm_closes_and_missing_data_does_not_release(vol_engine):
    values,v=signal_inputs(days=8);v[1,0,0,1:4]=2;v[1,0,0,4]=.1
    v[2,0,1,0]=0  # missing observation resets recovery count
    v[3,0,1,6]=2  # large overnight gap is not calm despite low GK
    d,ev=run(vol_engine,values,v,3)
    assert d[:,2].tolist()==[1,0,0,0,0,1,1,1]
    assert ev[2:5,0,4].sum()==3


def test_one_vote_does_not_exit(vol_engine):
    values,v=signal_inputs();v[1,0,0,4]=.1
    d,ev=run(vol_engine,values,v,2)
    assert np.all(d[:,2]==1) and not ev[:,:,0].any()


def bars(count=35):
    dates=pd.bdate_range("2024-01-01",periods=count).strftime("%Y%m%d").tolist()
    close=100*np.exp(np.arange(count)*.01)
    return pd.DataFrame(dict(ts_code="IF2406",trade_date=dates,open=close*.995,
        high=close*1.01,low=close*.99,close=close)),dates


def test_features_use_yesterday_variance_and_same_contract_returns():
    b,dates=bars();f=contract_features(b,dates)
    assert not f.valid.iloc[:21].any()
    np.testing.assert_allclose(f.sigma.iloc[21:],.01,atol=1e-14)
    changed=b.copy();changed.loc[21,"close"]*=.98;changed.loc[21,"low"]*=.97
    g=contract_features(changed,dates)
    assert g.sigma.iloc[21]==f.sigma.iloc[21]
    assert g.sigma.iloc[22]!=f.sigma.iloc[22]
    other=b.copy();other.ts_code="IF2409";other[["open","high","low","close"]]*=2
    both=contract_features(pd.concat([b,other]),dates)
    np.testing.assert_allclose(both[both.ts_code.eq("IF2409")].sigma,f.sigma,equal_nan=True)


def test_future_bars_do_not_change_features_and_gaps_reset_warmup():
    b,dates=bars();f=contract_features(b,dates)
    changed=b.copy();changed.loc[28:,["open","high","low","close"]]*=2
    g=contract_features(changed,dates)
    pd.testing.assert_frame_equal(f.iloc[:28],g.iloc[:28])
    missing=contract_features(b.drop(index=25),dates)
    assert not missing.valid.iloc[25:].any()


def test_flat_bar_is_not_a_calm_valid_observation():
    b,dates=bars();b.loc[24,["open","high","low"]]=b.loc[24,"close"]
    f=contract_features(b,dates)
    assert f.valid.iloc[24]==0 and np.isnan(f.location.iloc[24])
