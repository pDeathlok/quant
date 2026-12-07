"""Separate primary and auxiliary roles using frozen forecasts and past scenarios."""
import ctypes

import numpy as np
import pandas as pd

from backtest_index_futures import ROOT
from index_futures_volatility import VolatilityReplay

ROLES=("hold","cash_guard","alpha","hedge","adaptive")
ACTION_FIELDS=("prior_core","aux_product","aux_kind","defensive","choice","core_mu",
    "core_es","pair_es","aux_mu","utility_edge","signal_candidates","funded_candidates",
    "risk_candidates","aux_probability","funding_rejections","live_core")


def tail_estimates(daily: np.ndarray,five_day: np.ndarray,notionals: np.ndarray) -> tuple[float,float,float]:
    """Conservative max of20/60-day ES95 of overlapping historical5-day outcomes.

    Columns: first/core and second/auxiliary; notionals carry direction signs.
    This is a historical stress estimate, NOT a calibrated loss bound.
    """
    if len(daily)!=60 or len(five_day)!=60 or not np.isfinite(daily).all() or not np.isfinite(five_day).all() or not np.isfinite(notionals).all():
        return np.nan,np.nan,np.nan
    core=[];pair=[];sigma=[]
    for n in (20,60):
        k=max(1,int(np.ceil(n*.05)))
        core_losses=-five_day[-n:,0]*notionals[0]
        pair_losses=-(five_day[-n:]@notionals)
        core.append(max(0.,float(np.partition(core_losses,-k)[-k:].mean())))
        pair.append(max(0.,float(np.partition(pair_losses,-k)[-k:].mean())))
        sigma.append(2*float(np.std(daily[-n:]@notionals,ddof=1)))
    return max(core),max(pair),max(sigma)


def build_tails(replay: VolatilityReplay) -> tuple[np.ndarray,dict]:
    spots=pd.concat({p:pd.read_parquet(ROOT/f"{p}_spot.parquet").set_index("trade_date").close
        for p in replay.products},axis=1).sort_index()
    spots=spots[spots.index<=replay.ends[-1]]
    daily=spots.pct_change(fill_method=None)
    five=spots.pct_change(5,fill_method=None).where(spots.notna().rolling(6).sum().eq(6))
    lookup={date:i for i,date in enumerate(spots.index)}
    result=np.full((len(replay.dates),4,2,4,2,3),np.nan)
    for i,group in enumerate(replay.replay.groups):
        date=group[0].trade_date
        assert date<replay.dates[i]
        if date not in lookup or lookup[date]<59:continue
        j=lookup[date];dr=daily.iloc[j-59:j+1].to_numpy();fr=five.iloc[j-59:j+1].to_numpy()
        nominal=replay.vol[i,:,1,5]*replay.data[i,:,4]
        for c in range(4):
            for p in range(4):
                for cs in (-1,1):
                    for side in (-1,1):
                        result[i,c,int(cs>0),p,int(side>0)]=tail_estimates(dr[:,[c,p]],fr[:,[c,p]],np.array([cs*nominal[c],side*nominal[p]]))
    return np.ascontiguousarray(result),dict(valid_scenario_cells=int(np.isfinite(result[:,:,:,:,:,0]).sum()),
        total_scenario_cells=int(result[:,:,:,:,:,0].size),end=replay.ends[-1],lookbacks=[20,60],horizon=5,tail_fraction=.05)


class AuxiliaryReplay(VolatilityReplay):
    def __init__(self,role: str="hold",base: VolatilityReplay|None=None,tail_inputs: tuple|None=None):
        if role not in ROLES:raise ValueError(f"Invalid auxiliary role: {role}")
        if base is None:super().__init__("control")
        else:super().__init__("control",base,(base.vol,base.vol_features,base.coverage))
        self.role=ROLES.index(role)
        self.tail,self.tail_audit=build_tails(self) if tail_inputs is None else tail_inputs
        self.native_auxfn=self.lib.auxiliary_replay
        self.native_auxfn.argtypes=[self.ptr]*6+[self.iptr]*2+[ctypes.c_int]*7+[ctypes.c_double]*4+[self.ptr]*3
        self.native_auxfn.restype=ctypes.c_int
        self.last_actions=None;self.fn=self._invoke_aux

    def _invoke_aux(self,*args):
        self.last_actions=np.zeros((args[8],16),dtype=float) if args[-1] is not None else None
        ap=self.last_actions.ctypes.data_as(self.ptr) if self.last_actions is not None else None
        return self.native_auxfn(*args[:4],self.vol.ctypes.data_as(self.ptr),self.tail.ctypes.data_as(self.ptr),
            *args[4:12],self.role,*args[12:],ap)

    def action_frame(self,index: int,actions: np.ndarray) -> pd.DataFrame:
        result=pd.DataFrame(actions,columns=ACTION_FIELDS)
        result["date"]=self.dates[index:index+len(actions)]
        result["signal_date"]=[g[0].trade_date for g in self.replay.groups[index:index+len(actions)]]
        return result

    def annotated_trades(self,index: int,daily: np.ndarray,actions: np.ndarray,fee: float) -> pd.DataFrame:
        result=self.trades(index,daily,fee)
        if not len(result):return result.assign(leg_role=pd.Series(dtype=str))
        categories=[]
        for r in result.itertuples():
            k=self.index[r.entry]-index;p=self.products.index(r.product)
            if self.role==0 or int(actions[k,15])==p:category="core"
            else:
                assert int(actions[k,1])==p and int(actions[k,2]) in (1,2)
                category="alpha" if int(actions[k,2])==1 else "hedge"
            categories.append(category)
        result["leg_role"]=categories
        return result
