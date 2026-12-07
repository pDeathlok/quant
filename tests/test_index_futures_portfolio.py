"""Synthetic portfolio execution invariants without historical data dependencies."""
import ctypes
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pytest


@pytest.fixture(scope="module")
def engine():
    if not shutil.which("clang++"):pytest.skip("clang++ unavailable")
    source=Path(__file__).resolve().parents[1]/"scripts/research/index_futures_portfolio_fast.cpp"
    digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    library=Path(tempfile.gettempdir())/f"index_futures_portfolio_{digest}.dylib"
    if not library.exists():subprocess.run(["clang++","-std=c++17","-O2","-ffp-contract=off","-shared","-fPIC",str(source),"-o",str(library)],check=True)
    lib=ctypes.CDLL(str(library));fn=lib.portfolio_replay
    ptr=ctypes.POINTER(ctypes.c_double);iptr=ctypes.POINTER(ctypes.c_int)
    fn.argtypes=[ptr]*4+[iptr]*2+[ctypes.c_int]*6+[ctypes.c_double]*4+[ptr]*2
    fn.restype=ctypes.c_int
    return fn,ptr,iptr


def inputs(days=5):
    x=np.zeros((days,4,17));x[:,:,0]=1;x[:,:,1:4]=2000;x[:,:,4]=300
    x[:,:,5]=.01;x[:,:,6]=.001;x[:,:,7]=[.8,.75,.7,.65];x[:,:,8]=.1
    x[:,:,9]=.8;x[:,:,10]=.1;x[:,:,11:13]=.8;x[:,:,13]=np.arange(4);x[:,:,14]=1
    x[:,:,15]=[-.1,-.01,0.,.01];x[:,:,16]=[.04,.03,.02,.01]
    f=np.zeros((days,21,4,2,5));f[:,:,:,:,0]=.01;f[:,:,:,:,4]=1
    e=np.ones((days,4,2,2,2,6,3))*.01;e[:,:,:,:,:,:,0]=.8;e[:,:,:,:,:,:,1]=.03
    cov=np.full((days,4,4),.00009)
    for i in range(4):cov[:,i,i]=.0001
    cal=np.zeros(days,dtype=np.int32);cal[0]=1
    return x,f,e,cov,cal


def run(engine,values,family,capital=500000.,margin_mode=0,schedule=None,second_budget_cap=0.):
    fn,ptr,iptr=engine;x,f,e,cov,cal=values;n=len(x)
    schedule=np.full(n,family,dtype=np.int32) if schedule is None else schedule
    out=np.zeros(9);daily=np.zeros((n,34))
    status=fn(*(a.ctypes.data_as(ptr) for a in (x,f,e,cov)),cal.ctypes.data_as(iptr),schedule.ctypes.data_as(iptr),
        n,0,n,0,6,margin_mode,capital,.00012536,.15,second_budget_cap,out.ctypes.data_as(ptr),daily.ctypes.data_as(ptr))
    assert status==0
    return out,daily


def test_two_positions_are_distinct_products_and_costs_reconcile(engine):
    _,d=run(engine,inputs(),4)
    assert np.all(d[:,2]==2)
    assert np.all(np.abs(d[:,14:18])<=1)
    assert np.all(d[:,10:12]==[0,1])
    assert np.isclose(d[:,3].sum(),4*600000*.00012536)
    np.testing.assert_allclose(d[:,22:26].sum(axis=1),d[:,0])
    np.testing.assert_allclose(500000+d[:,0].cumsum(),d[:,1])


def test_risk_budget_rejects_correlated_second_leg(engine):
    values=inputs();values[3][:]*=4
    _,d=run(engine,values,5)
    assert np.all(d[:,2]==1)


def test_hedge_is_opposite_and_closes_with_core(engine):
    values=inputs();values[1][0,1:,:,:,0]=-.01
    _,d=run(engine,values,6)
    assert d[0,14]==1 and d[0,15]==-1
    assert d[:2,2].tolist()==[2,2]
    assert d[2:,2].tolist()==[0,0,0]
    assert np.isclose(d[:,3].sum(),4*600000*.00012536)


def test_missing_covariance_blocks_hedge_but_retains_core(engine):
    values=inputs();values[3][:]=np.nan
    _,d=run(engine,values,6)
    assert np.all(d[:,2]==1)
    _,carry=run(engine,values,7)
    assert np.all(carry[:,2]==0)


def test_relative_carry_enters_pair_and_exits_when_carry_disappears(engine):
    values=inputs();values[0][2:,:,15]=0
    _,d=run(engine,values,7)
    assert d[0,2]==2 and sum(d[0,14:18])==0
    assert d[2:,2].tolist()==[0,0,0]
    assert np.isclose(d[:,3].sum(),4*600000*.00012536)


def test_no_carry_trade_when_relative_momentum_opposes(engine):
    values=inputs();values[0][:,:,16]=[-.04,-.03,-.02,-.01]
    _,d=run(engine,values,7)
    assert np.all(d[:,2]==0)


def test_switch_closes_all_legs_and_waits_for_later_entry_day(engine):
    values=inputs();values[4][:]=1
    _,d=run(engine,values,4,schedule=np.array([4,4,6,6,6],dtype=np.int32))
    assert d[2,2]==0 and d[3,2]==2
    assert np.all(d[2,18:20]==5)


def test_conditional_big_side_margin_does_not_discount_pnl(engine):
    values=inputs()
    _,full=run(engine,values,6,capital=290000.)
    _,big=run(engine,values,6,capital=290000.,margin_mode=1)
    assert full[0,2]==1 and big[0,2]==2
    assert np.isclose(big[:,3].sum(),2*full[:,3].sum())


def test_hedge_never_duplicates_core_even_when_only_one_product_exists(engine):
    values=inputs();values[0][:,1:,0]=0
    _,d=run(engine,values,6)
    assert np.all(d[:,2]==1)


def test_second_budget_ceiling_limits_expansion_without_resetting_equity(engine):
    values=inputs();values[3][:]*=4
    _,uncapped=run(engine,values,5,capital=1000000.)
    _,capped=run(engine,values,5,capital=1000000.,second_budget_cap=500000.)
    assert np.all(uncapped[:,2]==2) and np.all(capped[:,2]==1)
    np.testing.assert_allclose(1000000.+capped[:,0].cumsum(),capped[:,1])
    assert capped[-1,1]>990000.


def test_second_budget_ceiling_never_injects_missing_cash(engine):
    values=inputs()
    _,uncapped=run(engine,values,5,capital=290000.)
    _,capped=run(engine,values,5,capital=290000.,second_budget_cap=500000.)
    np.testing.assert_array_equal(uncapped,capped)
    assert np.all(capped[:,2]==1)


@pytest.mark.parametrize("family",[8,9,10])
def test_new_policy_families_retain_distinct_product_risk_budget(engine,family):
    _,d=run(engine,inputs(),family)
    assert np.all(d[:,2]==2) and np.all(np.abs(d[:,14:18])<=1)
    values=inputs();values[3][:]*=4
    _,d=run(engine,values,family)
    assert np.all(d[:,2]==1)


def test_auxiliary_and_confidence_policies_filter_entries(engine):
    values=inputs();values[0][:,:,11:13]=.5
    _,base=run(engine,values,5);_,aux=run(engine,values,8)
    assert base[0,2]==2 and np.all(aux[:,2]==0)
    values=inputs();values[0][:,:,7]=.59
    _,base=run(engine,values,5);_,confident=run(engine,values,9)
    assert base[0,2]==2 and np.all(confident[:,2]==0)


def test_opposing_policy_exits_held_legs(engine):
    values=inputs();values[0][2:,:,10]=.4
    _,base=run(engine,values,5);_,opposing=run(engine,values,10)
    assert np.all(base[:,2]==2)
    assert opposing[:2,2].tolist()==[2,2] and np.all(opposing[2:,2]==0)


@pytest.mark.parametrize("family",[5,8,9,10])
def test_future_inputs_do_not_change_prior_risk_decisions(engine,family):
    values=inputs(days=10)
    _,original=run(engine,values,family,second_budget_cap=500000.)
    changed=tuple(a.copy() for a in values)
    changed[0][5:,:,1:4]*=1.5
    changed[1][5:,:,:,:,0]=-.1
    changed[2][5:]=0
    changed[3][5:]*=10
    _,mutated=run(engine,changed,family,second_budget_cap=500000.)
    np.testing.assert_array_equal(original[:5],mutated[:5])
