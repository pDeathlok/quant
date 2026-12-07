"""One intervention, complete account recovery; fixed entry policy first.

These are conditional action outcomes, not a stitched deployable strategy.
"""
from __future__ import annotations
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from index_futures_volatility import VolatilityReplay
from index_futures_mechanism_diagnostics import ROOT, PROFILES

OUT=ROOT/"action_branches"


class BranchReplay(VolatilityReplay):
    def __init__(self, base: VolatilityReplay):
        super().__init__("control",base,(base.vol,base.vol_features,base.coverage))
        self.intervention=-1;self.cold=0
        self.native_branch=self.lib.intervention_replay
        self.native_branch.argtypes=[self.ptr]*5+[self.iptr]*2+[ctypes.c_int]*8+[ctypes.c_double]*4+[self.ptr]*2
        self.native_branch.restype=ctypes.c_int
        self.fn=self.invoke_branch

    def invoke_branch(self,*args):
        return self.native_branch(*args[:4],self.vol.ctypes.data_as(self.ptr),*args[4:12],
                                  self.intervention,self.cold,*args[12:])


def register() -> None:
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=dict(date="2026-11-18",end="20261106",capital=500000,
        scope="Fixed base first; same290starts and3main profiles plus annual2bp. One-lot primary only. No new two-lot rule, no quarterly reselection claims.",
        anchors="Frozen original fixed-policy paths: already-held states where native exit is not due and either first nonpositive continuation or frozen EWMA2of3 shock. No future-loss/date/product selection.",
        actions=["hold original policy","one-time exit then original normal recovery","one-time exit then existing two-calm-close product cooldown"],
        execution="Signal close precedes intervention open. Replay entire same account prefix, identical capital/state/calendar/predictions before fork. One intervention only, no same-open reentry; future original entries/exits,rolls,margin,reserve and fees all retained. Cold branch does NOT enable repeated shock exits. Other products eligible. No topups.",
        outcomes="Complete5/20/60session windows, all actions terminal-liquidated at SAME end. Actual equity denominators. Incomplete windows omitted. Return,DD,fees,flat time,trade entries,blocked signal days; delta-account-PnL reconciled to per-product differences. These overlapping conditional forks cannot be summed into annual strategy returns.",
        oracle="Retrospective best return action is an unattainable diagnostic upper bound, never a trading decision. Compare historical mean selector to demonstrate selection gap, not claim market predictability.",
        selector="20session action utility=return+.5DD(DDnegative), all3actions; quarterly cutoff previous quarter-end; past36months labels with maturity strictly before cutoff; first average accounts per date/product/side then dates. Three frozen contexts weak_only/shock_only/both. Require20unique dates and2quarters else hold. Choose max historical mean utility; no new threshold search. Existing2022+ anchor sample only so earlyperiod fallback; no preceding-data claim.",
        reporting="Each marketyear,profile,allyears; event/date balanced and independent date counts. Retain original annual/continuous/equalwindow reports; no new deployable-policy annual net curve. Existing historical research not untouchedOOT.")
    p=OUT/"protocol.json";body=json.dumps(protocol,ensure_ascii=False,indent=2)
    if p.exists() and p.read_text()!=body:raise RuntimeError("Frozen protocol changed")
    p.write_text(body)


def stats(d: np.ndarray, equity: float) -> dict:
    path=np.r_[equity,d[:,1]]
    dd=float(np.min(path/np.maximum.accumulate(path)-1))
    return dict(return_value=float(d[-1,1]/equity-1),drawdown=dd,fees=float(d[:,3].sum()),
                flat_days=int((d[:,2]==0).sum()),entries=int(d[:,9].sum()),
                funding_block_days=int(((d[:,6]>0)&(d[:,7]==0)).sum()))


def main() -> None:
    register();base=VolatilityReplay();branch=BranchReplay(base)
    sources=ROOT/"mechanism_diagnostics"
    frozen=json.loads((sources/"input_hashes.json").read_text())
    for r in frozen:assert hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest()==r["sha256"]
    (OUT/"input_hashes.json").write_text(json.dumps(frozen,indent=2))
    checks=dict(base_accounts=0,branches=0,prefix_checks=0,cash_error=0.,anchors=0,full_account_attribution=True)
    for year in range(2022,2027):
        held=pd.read_parquet(sources/f"held_states_{year}.parquet")
        held=held[held['style'].eq('fixed')&~held.native_exit&(held.weak|held.shock)]
        rows=[]
        for number,((start,profile),g) in enumerate(held.groupby(['start','profile']),1):
            p=PROFILES[profile];i=next(j for j,date in enumerate(base.dates) if date>=start)
            _,control=base.run(i,len(base.dates)-i,'base',p,trace=True)
            prior=pd.read_parquet(ROOT/'volatility_exits'/str(year)/'ledgers'/f'{start}_fixed_one__control_{profile}.parquet')
            np.testing.assert_allclose(control[:,[0,1,3]],prior[['pnl','equity','fees']],atol=1e-6,rtol=0)
            checks['base_accounts']+=1
            for anchor in g.itertuples():
                j=base.index[anchor.date];k=j-i
                horizons=[h for h in (5,20,60) if j+h<=len(base.dates)]
                if not horizons:continue
                count=k+max(horizons);equity=control[k-1,1]
                branch.intervention=j
                paths={'hold':base.prefix(i,control,count,p.friction)}
                for action,cold in [('exit_normal',0),('exit_cold',1)]:
                    branch.cold=cold
                    _,d=branch.run(i,count,'base',p,trace=True)
                    np.testing.assert_allclose(d[:k],control[:k],atol=1e-6,rtol=0)
                    assert d[k,2]==0 and (d[k,18:22]==11).sum()==1
                    checks['cash_error']=max(checks['cash_error'],branch.audit(i,d,p))
                    checks['branches']+=1;checks['prefix_checks']+=1;paths[action]=d
                for h in horizons:
                    for action,path in paths.items():
                        d=base.prefix(i,path,k+h,p.friction)[k:]
                        baseline=base.prefix(i,paths['hold'],k+h,p.friction)[k:]
                        delta=d[:,0].sum()-baseline[:,0].sum()
                        np.testing.assert_allclose(delta,(d[:,22:26]-baseline[:,22:26]).sum(),atol=1e-6,rtol=0)
                        rows.append(dict(start=start,profile=profile,date=anchor.date,signal_date=anchor.signal_date,
                            product=anchor.product,side=anchor.side,original_entry=anchor.original_entry,
                            context='both' if anchor.weak and anchor.shock else 'weak_only' if anchor.weak else 'shock_only',
                            nominal_equity=anchor.nominal_equity,reserve_surplus_ratio=anchor.reserve_surplus_ratio,
                            horizon=h,end=base.ends[j+h-1],action=action,equity=equity,
                            incremental_pnl=delta,**stats(d,equity)))
                checks['anchors']+=1
            if number%30==0:print(year,number,'accounts; branches',checks['branches'],flush=True)
        pd.DataFrame(rows).to_parquet(OUT/f'branches_{year}.parquet',index=False)
        (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
        print('finished',year,'rows',len(rows),flush=True)
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__':main()
