import ctypes
import hashlib
from pathlib import Path
import tempfile
import numpy as np
from test_index_futures_portfolio import engine,inputs


def replay(engine,cold,intervention=1):
    values=inputs(9);x,f,e,cov,cal=values
    x[:,1:,0]=0;cal[:]=1
    v=np.ones((9,4,2,8));v[:,:,:,1:4]=.5;v[:,:,:,4]=.5;v[:,:,:,6]=.2
    # Later adverse candles must not turn a one-time branch into repeated exits.
    v[5:,:,:,1]=3;v[5:,:,:,3]=2;v[5:,:,:,4]=.1
    source=Path(__file__).resolve().parents[1]/'scripts/research/index_futures_portfolio_fast.cpp'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    lib=ctypes.CDLL(str(Path(tempfile.gettempdir())/f'index_futures_portfolio_{digest}.dylib'))
    fn=lib.intervention_replay;_,ptr,iptr=engine
    fn.argtypes=[ptr]*5+[iptr]*2+[ctypes.c_int]*8+[ctypes.c_double]*4+[ptr]*2;fn.restype=ctypes.c_int
    sch=np.zeros(9,dtype=np.int32);out=np.zeros(9);d=np.zeros((9,34))
    status=fn(*(a.ctypes.data_as(ptr) for a in (x,f,e,cov,v)),cal.ctypes.data_as(iptr),sch.ctypes.data_as(iptr),
              9,0,9,0,6,0,intervention,cold,500000.,.00012536,.15,0.,out.ctypes.data_as(ptr),d.ctypes.data_as(ptr))
    assert status==0
    return d


def test_one_time_exit_keeps_prefix_and_resumes_normal_calendar(engine):
    control=replay(engine,0,-1);normal=replay(engine,0)
    np.testing.assert_array_equal(control[:1],normal[:1])
    assert normal[1,2]==0 and normal[1,18]==11
    assert normal[2,2]==1 and (normal[3:,18]==11).sum()==0
    assert normal[1,3]>0 and normal[2,3]>0


def test_cold_branch_recovers_after_two_calm_closes_without_repeated_shock_exit(engine):
    d=replay(engine,1)
    assert list(d[:4,2])==[1,0,0,1]
    assert (d[4:,2]==1).all()


def test_absent_intervention_does_not_change_base_path(engine):
    a=replay(engine,0,-1);b=replay(engine,1,-1)
    np.testing.assert_array_equal(a,b)
