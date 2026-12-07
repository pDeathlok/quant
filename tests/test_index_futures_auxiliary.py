"""Role isolation, hedge economics, cash alternatives and orphan prevention."""
import ctypes
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import pytest

from test_index_futures_portfolio import engine,inputs
from index_futures_auxiliary import tail_estimates


@pytest.fixture(scope="module")
def aux_engine(engine):
    source=Path(__file__).resolve().parents[1]/"scripts/research/index_futures_portfolio_fast.cpp"
    digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    lib=ctypes.CDLL(str(Path(tempfile.gettempdir())/f"index_futures_portfolio_{digest}.dylib"))
    _,ptr,iptr=engine;fn=lib.auxiliary_replay
    fn.argtypes=[ptr]*6+[iptr]*2+[ctypes.c_int]*7+[ctypes.c_double]*4+[ptr]*3
    fn.restype=ctypes.c_int
    return fn,ptr,iptr


def role_inputs(days=9):
    values=inputs(days);values[4][:]=1;values[1][:,:,:,:,3]=600000.
    v=np.ones((days,4,2,8));v[:,:,:,1:4]=.5;v[:,:,:,4]=.5;v[:,:,:,5]=2000;v[:,:,:,6]=.2;v[:,:,:,7]=.01
    tail=np.zeros((days,4,2,4,2,3));tail[...,0]=20000;tail[...,1]=22000;tail[...,2]=10000
    return values,v,tail


def run(engine,values,v,tail,role,capital=500000.):
    fn,ptr,iptr=engine;x,f,e,cov,cal=values;n=len(x)
    schedule=np.zeros(n,dtype=np.int32);out=np.zeros(9);d=np.zeros((n,34));a=np.zeros((n,16))
    status=fn(*(x.ctypes.data_as(ptr) for x in (x,f,e,cov,v,tail)),cal.ctypes.data_as(iptr),schedule.ctypes.data_as(iptr),
        n,0,n,0,6,0,role,capital,.00012536,.15,0.,out.ctypes.data_as(ptr),d.ctypes.data_as(ptr),a.ctypes.data_as(ptr))
    assert status==0
    return d,a


def test_alpha_adds_only_after_core_and_has_five_day_limit(aux_engine):
    values,v,tail=role_inputs();d,a=run(aux_engine,values,v,tail,2)
    assert d[0,2]==1 and d[1,2]==2 and a[1,4]==2
    assert d[6,2]==1 and d[6,19]==9  # auxiliary, not core, expires
    assert np.all(d[:,14]==1)


def test_second_position_never_substitutes_core_for_affordability(aux_engine):
    values,v,tail=role_inputs();d,a=run(aux_engine,values,v,tail,2,capital=280000.)
    assert np.all(d[:,2]==1) and np.all(d[:,14]==1)
    assert a[:,14].sum()>0


def test_alpha_requires_stronger_probability_and_incremental_tail_budget(aux_engine):
    values,v,tail=role_inputs();values[2][:,1:,:,:,:,:,0]=.59
    d,_=run(aux_engine,values,v,tail,2);assert np.all(d[:,2]==1)
    values,v,tail=role_inputs();tail[...,1]=30000
    d,_=run(aux_engine,values,v,tail,2);assert np.all(d[:,2]==1)


def test_hedge_is_opposite_reduces_risk_and_exits_when_protection_not_needed(aux_engine):
    values,v,tail=role_inputs();values[1][0,1,:,:,0]=-.001;tail[...,1]=5000
    d,a=run(aux_engine,values,v,tail,3)
    assert d[1,14]==1 and d[1,15]==-1 and a[1,4]==3
    assert d[2,2]==1 and d[2,14]==1


def test_hedge_rejected_if_cannot_beat_cash_and_core_alone(aux_engine):
    values,v,tail=role_inputs();values[1][0,1,:,:,0]=-.001;tail[...,1]=5000
    values[2][:,1:,:,:,:,:,1]=-.20
    d,a=run(aux_engine,values,v,tail,3)
    assert d[1,2]==1 and a[1,4]==0
    cash,ca=run(aux_engine,values,v,tail,4)
    assert cash[1,2]==0 and ca[1,4]==1


def test_primary_exit_cannot_leave_orphan_hedge(aux_engine):
    values,v,tail=role_inputs();values[1][0,1:3,:,:,0]=-.001;tail[...,1]=5000
    d,_=run(aux_engine,values,v,tail,3)
    assert d[1,2]==2 and d[2,2]==0 and d[2,19]==10


def test_combined_reserve_failure_removes_auxiliary_before_feasible_primary(aux_engine):
    values,v,tail=role_inputs()
    values[0][1,:2,2]=1400
    values[0][2:,:2,1:4]=1400
    d,_=run(aux_engine,values,v,tail,2)
    assert d[1,2]==2 and d[2,2]==1
    assert d[2,14]==1 and d[2,19]==4


def test_short_primary_gets_long_hedge(aux_engine):
    values,v,tail=role_inputs();values[0][:,:,7]=.1;values[0][:,:,8]=.8
    values[1][:,:,:,:,4]=-1;values[1][0,1,:,:,0]=-.001;tail[...,1]=5000
    d,a=run(aux_engine,values,v,tail,3)
    assert d[1,14]==-1 and d[1,15]==1 and a[1,4]==3


def test_cash_guard_acts_on_first_weakness_before_two_negative_core_exit(aux_engine):
    values,v,tail=role_inputs();values[1][0,1,:,:,0]=-.001
    d,a=run(aux_engine,values,v,tail,1)
    assert d[1,2]==0 and d[1,18]==8 and a[1,4]==1


@pytest.mark.parametrize("role",[1,2,3,4])
def test_future_market_and_tail_inputs_do_not_change_earlier_actions(aux_engine,role):
    values,v,tail=role_inputs();d,a=run(aux_engine,values,v,tail,role)
    changed=tuple(x.copy() for x in values);changed[0][6:,:,1:4]*=2
    changed_v=v.copy();changed_v[6:]*=3
    changed_tail=tail.copy();changed_tail[6:]*=10
    altered,aa=run(aux_engine,changed,changed_v,changed_tail,role)
    np.testing.assert_array_equal(d[:5],altered[:5]);np.testing.assert_array_equal(a[:5],aa[:5])


def test_historical_tail_uses_signed_notional_and_fails_closed_on_missing():
    daily=np.tile(np.linspace(-.02,.02,60)[:,None],(1,2));five=daily*2
    core,pair,sigma=tail_estimates(daily,five,np.array([1e6,-1e6]))
    assert core>0 and pair==pytest.approx(0,abs=1e-8) and sigma==pytest.approx(0,abs=1e-8)
    daily[0,1]=np.nan
    assert np.isnan(tail_estimates(daily,five,np.array([1e6,-1e6]))).all()
