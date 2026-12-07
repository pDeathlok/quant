"""Prior-close EWMA/GK exits on actual contracts, never spliced roll prices."""
import ctypes
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_index_futures import ROOT
from index_futures_portfolio import PortfolioReplay

OVERLAYS=("control","profit_only","shock_exit","shock_cooldown")
FEATURES=("valid","long_retrace","short_retrace","gk_ratio","location","close","gap_ratio","sigma")


def contract_features(bars: pd.DataFrame, calendar: list[str]) -> pd.DataFrame:
    """Seed with 20 contiguous returns; today's OHLC divided by yesterday EWMA.

    Missing/invalid bars reset warmup rather than smoothing across a gap. A
    flat high-low bar has no valid location and cannot release cooldown.
    """
    required=["ts_code","trade_date","open","high","low","close"]
    b=bars[required].copy()
    if b.duplicated(["ts_code","trade_date"]).any():raise ValueError("Duplicate contract/day")
    records=[];alpha=2/21
    for code,part in b.groupby("ts_code",sort=False):
        start,end=part.trade_date.min(),part.trade_date.max()
        dates=[d for d in calendar if start<=d<=end]
        frame=part.set_index("trade_date").reindex(dates)
        previous=np.nan;variance=np.nan;seed=[]
        for date,row in zip(dates,frame.itertuples()):
            o,h,l,c=row.open,row.high,row.low,row.close
            good=bool(np.isfinite([o,h,l,c]).all() and min(o,h,l,c)>0 and l<=min(o,c)<=max(o,c)<=h)
            rec=dict(ts_code=code,trade_date=date,valid=0.,long_retrace=np.nan,short_retrace=np.nan,
                gk_ratio=np.nan,location=np.nan,close=c,gap_ratio=np.nan,sigma=np.sqrt(variance))
            if not good:
                previous=np.nan;variance=np.nan;seed=[]
                records.append(rec);continue
            if np.isfinite(variance) and variance>1e-12 and np.isfinite(previous):
                sigma=np.sqrt(variance)
                gk2=.5*np.log(h/l)**2-(2*np.log(2)-1)*np.log(c/o)**2
                rec.update(valid=float(h>l),long_retrace=np.log(h/c)/sigma,
                    short_retrace=np.log(c/l)/sigma,gk_ratio=np.sqrt(max(0.,gk2))/sigma,
                    location=(c-l)/(h-l) if h>l else np.nan,gap_ratio=abs(np.log(o/previous))/sigma)
            if np.isfinite(previous):
                square=np.log(c/previous)**2
                if np.isfinite(variance):variance=(1-alpha)*variance+alpha*square
                else:
                    seed.append(square)
                    if len(seed)==20:variance=float(np.mean(seed))
            previous=c
            records.append(rec)
    return pd.DataFrame(records)


def build_inputs(base: PortfolioReplay) -> tuple[np.ndarray,pd.DataFrame,dict]:
    bars=pd.concat([pd.read_parquet(ROOT/f"{p}_daily.parquet") for p in base.products],ignore_index=True)
    # Keep the research end frozen even when source caches contain newer data.
    bars=bars[bars.trade_date<=base.ends[-1]].copy()
    calendar=sorted(bars.trade_date.unique())
    features=contract_features(bars,calendar)
    lookup=features.set_index(["trade_date","ts_code"])
    vol=np.full((len(base.dates),4,2,len(FEATURES)),np.nan)
    vol[:,:,:,0]=0
    coverage=[]
    for i,group in enumerate(base.replay.groups):
        signal=group[0].trade_date
        assert signal<base.dates[i]
        for p,product in enumerate(base.products):
            for route in (0,1):
                source=i-1 if route==0 else i
                if source<0 or not base.data[source,p,0]:continue
                code=base.codes[int(base.data[source,p,13])]
                if (signal,code) in lookup.index:
                    vol[i,p,route]=lookup.loc[(signal,code),list(FEATURES)].to_numpy(dtype=float)
                coverage.append(dict(execution=base.dates[i],signal=signal,product=product,code=code,
                    route="held" if route==0 else "candidate",valid=bool(vol[i,p,route,0])))
    coverage=pd.DataFrame(coverage)
    audit=dict(rows=len(features),eligible_mappings=len(coverage),valid_mappings=int(coverage.valid.sum()),
        held_valid_fraction=float(coverage.loc[coverage.route.eq("held"),"valid"].mean()),
        candidate_valid_fraction=float(coverage.loc[coverage.route.eq("candidate"),"valid"].mean()),
        no_future_signals=bool(coverage.signal.lt(coverage.execution).all()),source_end=bars.trade_date.max())
    return np.ascontiguousarray(vol),features,audit


class VolatilityReplay(PortfolioReplay):
    def __init__(self, overlay: str="control", base: PortfolioReplay|None=None,
                 inputs: tuple|None=None):
        if overlay not in OVERLAYS:raise ValueError(f"Unknown overlay {overlay}")
        if base is None:super().__init__()
        else:self.__dict__.update(base.__dict__)
        self.overlay=OVERLAYS.index(overlay)
        self.vol,self.vol_features,self.coverage=build_inputs(self) if inputs is None else inputs
        self.native_volfn=self.lib.volatility_replay
        self.native_volfn.argtypes=[self.ptr]*5+[self.iptr]*2+[ctypes.c_int]*7+[ctypes.c_double]*4+[self.ptr]*3
        self.native_volfn.restype=ctypes.c_int
        self.last_events=None
        self.fn=self._invoke
        if not hasattr(self,"audit_prices"):
            raw=pd.concat([pd.read_parquet(ROOT/f"{p}_daily.parquet") for p in self.products])
            self.audit_prices={}
            for field,dates in (("opening",self.dates),("ending",self.ends),("settle",self.dates)):
                column="settle" if field=="settle" else "open"
                wide=raw.pivot(index="trade_date",columns="ts_code",values=column)
                self.audit_prices[field]=wide.reindex(index=dates,columns=self.codes).to_numpy()

    def _invoke(self,*args):
        trace=args[-1]
        self.last_events=np.zeros((args[8],4,6),dtype=float) if trace is not None else None
        ep=self.last_events.ctypes.data_as(self.ptr) if self.last_events is not None else None
        return self.native_volfn(*args[:4],self.vol.ctypes.data_as(self.ptr),*args[4:12],self.overlay,*args[12:],ep)

    def exit_events(self,index: int,daily: np.ndarray,events: np.ndarray) -> pd.DataFrame:
        records=[]
        for k,p in np.argwhere(events[:,:,0]>0):
            assert k>0 and daily[k-1,14+p]
            code=self.codes[int(daily[k-1,10+p])]
            v=self.vol[index+k,p,0]
            records.append(dict(date=self.dates[index+k],signal_date=self.replay.groups[index+k][0].trade_date,
                product=self.products[p],code=code,direction=int(daily[k-1,14+p]),
                original_entry=self.dates[int(daily[k-1,30+p])],signal_net_pnl=events[k,p,1],
                votes=int(events[k,p,2]),long_retrace=v[1],short_retrace=v[2],gk_ratio=v[3],
                location=v[4],gap_ratio=v[6],sigma=v[7]))
        return pd.DataFrame(records)

    def audit(self,start,daily,profile,capital=500000.,margin_mode=0):
        """Vectorized independent source-price cash audit for the large start grid."""
        i=self.index[start] if isinstance(start,str) else start
        n=len(daily);ix=np.arange(i,i+n)[:,None]
        codes=daily[:,10:14].astype(int);q=daily[:,14:18]
        before=np.vstack([np.full((1,4),-1),codes[:-1]])
        prior=np.vstack([np.zeros((1,4)),q[:-1]])
        assert np.abs(q).max()<=1 and np.abs(q).sum(axis=1).max()<=2
        mult=np.array([200 if p in ("IC","IM") else 300 for p in self.products])
        opening=self.audit_prices["opening"][ix,np.maximum(codes,0)]
        ending=self.audit_prices["ending"][ix,np.maximum(codes,0)]
        settled=self.audit_prices["settle"][ix,np.maximum(codes,0)]
        prior_open=self.audit_prices["opening"][ix,np.maximum(before,0)]
        same=(q==prior)&(codes==before)
        fees=(np.where((prior!=0)&~same,prior_open*mult*abs(prior),0)+
              np.where((q!=0)&~same,opening*mult*abs(q),0)).sum(axis=1)*profile.friction
        gross=np.where(q!=0,q*(ending-opening)*mult,0).sum(axis=1)
        settle_pnl=np.where(q!=0,q*(settled-opening)*mult,0).sum(axis=1)
        close_fee=np.where(q[-1]!=0,ending[-1]*mult*abs(q[-1]),0).sum()*profile.friction
        final_fees=fees.copy();final_fees[-1]+=close_fee
        net=gross-final_fees;eq=capital+np.cumsum(net);pre=np.r_[capital,eq[:-1]]
        def margin(price):
            longs=np.where(q>0,price*mult*abs(q)*profile.margin,0).sum(axis=1)
            shorts=np.where(q<0,price*mult*abs(q)*profile.margin,0).sum(axis=1)
            return np.maximum(longs,shorts) if margin_mode else longs+shorts
        buffer=np.minimum(pre-fees-margin(opening),pre-fees+settle_pnl-margin(settled))
        expected=np.column_stack([net,eq,final_fees,buffer])
        actual=daily[:,[0,1,3,8]]
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-6)
        np.testing.assert_allclose(daily[:,22:26].sum(axis=1),net,rtol=0,atol=1e-6)
        np.testing.assert_allclose(daily[:,26:30].sum(axis=1),final_fees,rtol=0,atol=1e-6)
        return float(np.abs(actual-expected).max())
