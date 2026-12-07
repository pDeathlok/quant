"""Causal distinct-product portfolio replay, with independent cash reconciliation."""
import ctypes
import hashlib
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from evaluate_index_futures_panic import PanicReplay
from index_futures_equity_fast import FastInner
from backtest_index_futures import ROOT, metrics
from compare_index_futures_adaptation import trade_episodes

FAMILIES=("base","aux55","confidence60","opposing_exit","diversified","risk_budget","hedged","relative_carry")
RISK_FAMILIES=("risk_budget","risk_aux55","risk_confidence60","risk_opposing_exit")
EXECUTION_FAMILIES=FAMILIES+RISK_FAMILIES[1:]


class PortfolioReplay:
    def __init__(self):
        self.replay=PanicReplay()
        self.old=FastInner(self.replay)
        old=self.old
        self.dates,self.ends,self.index,self.codes,self.products=old.dates,old.ends,old.index,old.codes,old.products
        self.data=np.zeros((len(self.dates),4,17),dtype=np.float64)
        self.data[:,:,:15]=old.data
        frame=self.replay.panel.set_index(["entry_date","symbol"])
        spots=pd.concat({p:pd.read_parquet(ROOT/f"{p}_spot.parquet").set_index("trade_date").close
                         for p in self.products},axis=1).sort_index()
        returns=spots.pct_change(fill_method=None)
        cov=returns.rolling(60,min_periods=60).cov()
        self.cov=np.full((len(self.dates),4,4),np.nan)
        for i,group in enumerate(self.replay.groups):
            date=group[0].trade_date
            assert date<group[0].entry_date
            for p,product in enumerate(self.products):
                if (self.dates[i],product) in frame.index:
                    r=frame.loc[(self.dates[i],product)]
                    self.data[i,p,15:]=[r.f_basis_annual,r.f_momentum_20]
            if date in cov.index.get_level_values(0):
                self.cov[i]=cov.loc[date].reindex(index=self.products,columns=self.products).to_numpy()
        source=Path(__file__).with_name("index_futures_portfolio_fast.cpp")
        digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        library=Path(f"/tmp/index_futures_portfolio_{digest}.dylib")
        if not library.exists():
            subprocess.run(["clang++","-std=c++17","-O2","-ffp-contract=off","-shared","-fPIC",str(source),"-o",str(library)],check=True)
        self.lib=ctypes.CDLL(str(library))
        self.fn=self.lib.portfolio_replay
        self.ptr=ctypes.POINTER(ctypes.c_double)
        self.iptr=ctypes.POINTER(ctypes.c_int)
        self.fn.argtypes=[self.ptr]*4+[self.iptr]*2+[ctypes.c_int]*6+[ctypes.c_double]*4+[self.ptr]*2
        self.fn.restype=ctypes.c_int
        self.pointers=[a.ctypes.data_as(self.ptr) for a in (self.data,old.forecast,old.evidence,self.cov)]

    def run(self,start,count,family,profile,capital=500000.,*,trace=False,schedule=None,margin_mode=0,second_budget_cap=0.):
        i=self.index[start] if isinstance(start,str) else start
        if schedule is None:schedule=np.full(len(self.dates),EXECUTION_FAMILIES.index(family),dtype=np.int32)
        if (schedule.shape!=(len(self.dates),) or schedule.dtype!=np.int32
                or not np.isin(schedule,np.arange(len(EXECUTION_FAMILIES))).all()):raise ValueError("Bad schedule")
        if margin_mode not in (0,1):raise ValueError("Bad margin mode")
        if not np.isfinite(second_budget_cap) or second_budget_cap<0:raise ValueError("Bad second-position budget")
        daily=np.zeros((count,34),dtype=np.float64) if trace else None
        out=np.zeros(9,dtype=np.float64)
        code=self.fn(*self.pointers,self.old.calendar.ctypes.data_as(self.iptr),schedule.ctypes.data_as(self.iptr),
            len(self.dates),i,count,int(profile.model_fee==.0006),len(self.old.evidence_names),margin_mode,
            capital,profile.friction,profile.margin,second_budget_cap,out.ctypes.data_as(self.ptr),daily.ctypes.data_as(self.ptr) if trace else None)
        if code:raise AssertionError(f"Portfolio replay error {code}: {start} {family}")
        stats=dict(start=self.dates[i],end=self.ends[i+count-1],horizon=count,policy=family,
            total_return=out[0],max_drawdown=out[1],trades=int(out[2]),active_days=int(out[3]),forced=int(out[4]),
            signal_opportunities=int(out[5]),blocked_opportunities=int(out[6]),
            blocked_ratio=out[6]/out[5] if out[5] else np.nan,settlement_breaches=int(out[7]),fees=out[8])
        return stats,daily

    def positions(self,start,daily):
        i=self.index[start] if isinstance(start,str) else start
        d=i+len(daily)-1
        return {self.codes[int(daily[-1,10+p])]:(int(daily[-1,14+p]),self.data[d,p,2]*self.data[d,p,4])
                for p in range(4) if daily[-1,14+p]}

    def ledger(self,start,daily):
        i=self.index[start] if isinstance(start,str) else start
        positions=[";".join(f"{self.codes[int(r[10+p])]}:{int(r[14+p]):+d}" for p in range(4) if r[14+p]) for r in daily]
        return pd.DataFrame(dict(entry_date=self.dates[i:i+len(daily)],exit_date=self.ends[i:i+len(daily)],
            pnl=daily[:,0],equity=daily[:,1],gross_lots=daily[:,2].astype(int),fees=daily[:,3],
            forced_exit=daily[:,4].astype(bool),settlement_breach=daily[:,5].astype(bool),
            margin_buffer=daily[:,8],positions=positions))

    def audit(self,start,daily,profile,capital=500000.,margin_mode=0):
        """Recompute every fill from source contract opens, not C++ PnL fields."""
        i=self.index[start] if isinstance(start,str) else start
        prior={};equity=capital
        max_error=0.
        for k,r in enumerate(daily):
            day,end=self.dates[i+k],self.ends[i+k]
            target={self.codes[int(r[10+p])]:int(r[14+p]) for p in range(4) if r[14+p]}
            assert len(target)<=2 and len({c[:2] for c in target})==len(target)
            assert all(abs(n)==1 for n in target.values())
            cost=gross=settled=0.
            margin_open=[0.,0.];margin_settle=[0.,0.]
            for code in prior.keys()|target.keys():
                mult=300 if code[:2] in ("IF","IH") else 200
                cost+=abs(target.get(code,0)-prior.get(code,0))*self.replay.opens[day,code]*mult*profile.friction
            for code,side in target.items():
                p=self.products.index(code[:2]);mult=self.data[i+k,p,4]
                opening=self.replay.opens[day,code];ending=self.replay.opens[end,code]
                settlement=self.data[i+k,p,3]
                gross+=side*(ending-opening)*mult
                settled+=side*(settlement-opening)*mult
                margin_open[int(side>0)]+=opening*mult*profile.margin
                margin_settle[int(side>0)]+=settlement*mult*profile.margin
            reducer=max if margin_mode else sum
            expected_buffer=min(equity-cost-reducer(margin_open),equity-cost+settled-reducer(margin_settle))
            if k==len(daily)-1:
                cost+=sum(self.replay.opens[end,c]*(300 if c[:2] in ("IF","IH") else 200)*profile.friction for c in target)
            equity+=gross-cost
            expected=np.array([gross-cost,equity,cost,expected_buffer])
            actual=r[[0,1,3,8]]
            max_error=max(max_error,float(abs(expected-actual).max()))
            np.testing.assert_allclose(expected,actual,rtol=0,atol=1e-6)
            np.testing.assert_allclose(r[22:26].sum(),r[0],rtol=0,atol=1e-6)
            np.testing.assert_allclose(r[26:30].sum(),r[3],rtol=0,atol=1e-6)
            prior=target
        return max_error

    def trades(self,start,daily,fee):
        i=self.index[start] if isinstance(start,str) else start
        parts=[]
        for p in range(4):
            ledger=pd.DataFrame(dict(entry_date=self.dates[i:i+len(daily)],exit_date=self.ends[i:i+len(daily)],
                pnl=daily[:,22+p],positions=[f"{self.codes[int(r[10+p])]}:{int(r[14+p]):+d}" if r[14+p] else "" for r in daily]))
            parts.append(trade_episodes(ledger,self.replay.opens,fee))
        result=pd.concat(parts,ignore_index=True)
        np.testing.assert_allclose(result.pnl.sum(),daily[:,0].sum(),rtol=0,atol=1e-6)
        return result.sort_values(["entry","exit"]).reset_index(drop=True) if len(result) else result

    def prefix(self,start,daily,count,fee):
        i=self.index[start] if isinstance(start,str) else start
        part=daily[:count].copy()
        if count<len(daily):
            for p in range(4):
                if part[-1,14+p]:
                    c=self.data[i+count-1,p,2]*self.data[i+count-1,p,4]*fee
                    part[-1,[0,1,22+p]]-=c
                    part[-1,[3,26+p]]+=c
        return part
