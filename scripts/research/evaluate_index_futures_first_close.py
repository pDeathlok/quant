"""Compare two first-close decisions with the same quarterly core and 3-day overlay."""
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from analyze_index_futures_second_cases import OUT as CASES, SOURCE, POLICIES, PROFILE, OpenFundingReplay
from evaluate_index_futures_cautious_second import replay
from index_futures_open_funding import BASE, checkpoints, fund_account, profit_metrics

OUT=CASES.parent/'first_close_15'


def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(scope="High-score auxiliary only, same quarterly core, prior 3-session deadline, open funding, 15%, max two lots distinct products. No refits or threshold grid.",
        first_close="Current contract open to close on entry day. If signed return <0 exit following open (loss). Relative arm additionally requires side*(aux return-beta*core instrument return)<0. Beta from pre-entry 60-day spot covariance. Missing data falls back to original deadline. One check per trade. Short signs symmetric.",
        comparison="All 290 original accounts, same complete windows, dates and costs. Reconcile unchanged control to previous results. De-duplicate auxiliary dates for episode evidence. Exploratory reused history through 20261106.")
    encoded=json.dumps(protocol,indent=2)
    reg=OUT/'protocol.json'
    if reg.exists() and reg.read_text()!=encoded:raise ValueError('Protocol changed')
    reg.write_text(encoded)
    e=OpenFundingReplay()
    old=pd.read_csv(CASES/'cap3_accounts.csv',dtype={'start':str}).query("rule=='strong'")
    decisions=pd.read_csv(SOURCE/'decisions.csv',dtype={'start':str,'execution':str})
    @lru_cache(None)
    def decision(d,c,p,side):
        vals=[]
        for j in (c,p):
            r=e.data[d,j]
            code=e.codes[int(r[13])]
            close=e.replay.closes.get((e.dates[d],code),np.nan)
            vals.append(close/r[1]-1.)
        cov=e.cov[d];beta=cov[p,c]/cov[c,c] if cov[c,c]>0 else np.nan
        raw=side*vals[1];residual=side*(vals[1]-beta*vals[0])
        return bool(np.isfinite(raw) and raw<0),bool(np.isfinite(residual) and raw<0 and residual<0)
    arms={'cap3':None,'loss':lambda *x:decision(*x)[0],'relative':lambda *x:decision(*x)[1]}
    cache={};rows=[];events=[];errors=[]
    for start,g in decisions.groupby('start'):
        g=g.sort_values('execution');i=e.index[g.execution.iloc[0]]
        schedule=np.zeros(len(e.dates),np.int32)
        for r in g.itertuples():
            schedule[e.index[r.execution]:]=POLICIES.index(r.selected)
        _,core=e.run(i,len(schedule)-i,'base',PROFILE,trace=True,schedule=schedule)
        for arm,exit_fn in arms.items():
            trace,trades=replay(e,i,core,'strong',cache,max_sessions=3,first_close_exit=exit_fn)
            events.extend(dict(start=start,arm=arm,**t) for t in trades)
            points=checkpoints(e,i,trace,PROFILE.friction,.15)
            marks=points[points.phase.isin(['open_post','settle'])]
            trace[:,8]=(BASE+marks.pnl-marks.margin).to_numpy().reshape(-1,2).min(axis=1)
            errors.append(e.audit(i,trace,PROFILE))
            for w in old[old.start.eq(start)].itertuples():
                n=int(w.days);part=e.prefix(i,trace,n,PROFILE.friction)
                perf=profit_metrics(part)
                _,fund=fund_account(points if n==len(trace) else checkpoints(e,i,part,PROFILE.friction,.15))
                if arm=='cap3':
                    np.testing.assert_allclose([perf['net_profit'],perf['base_drawdown'],fund['peak_extra']],
                                               [w.net_profit,w.base_drawdown,w.peak_extra],rtol=0,atol=1e-6)
                rows.append(dict(start=start,arm=arm,window=w.window,end=w.end,**perf,**fund))
    pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(events).to_csv(OUT/'trades.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(paths=len(errors),max_error=max(errors))))
if __name__=='__main__':main()
