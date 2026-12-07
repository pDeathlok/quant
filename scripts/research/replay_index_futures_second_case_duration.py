"""Conditional full-account three-session sensitivity after the episode review."""
import numpy as np
import pandas as pd
from analyze_index_futures_second_cases import OUT, SOURCE, POLICIES, PROFILE, OpenFundingReplay
from evaluate_index_futures_cautious_second import replay
from index_futures_open_funding import BASE, checkpoints, fund_account, profit_metrics


def main():
    engine=OpenFundingReplay()
    old=pd.read_csv(SOURCE/'summary.csv',dtype={'start':str})
    decisions=pd.read_csv(SOURCE/'decisions.csv',dtype={'start':str,'execution':str})
    rows=[];cache={}
    for start, g in decisions.groupby('start'):
        g=g.sort_values('execution')
        i=engine.index[g.execution.iloc[0]]
        schedule=np.zeros(len(engine.dates),np.int32)
        for r in g.itertuples():
            schedule[engine.index[r.execution]:]=POLICIES.index(r.selected)
        _,core=engine.run(i,len(schedule)-i,'base',PROFILE,trace=True,schedule=schedule)
        windows=old[old.start.eq(start)&old.rule.eq('one')]
        for rule in ['ordinary','strong']:
            trace,_=replay(engine,i,core,rule,cache,max_sessions=3)
            points=checkpoints(engine,i,trace,PROFILE.friction,.15)
            marks=points[points.phase.isin(['open_post','settle'])]
            trace[:,8]=(BASE+marks.pnl-marks.margin).to_numpy().reshape(-1,2).min(axis=1)
            engine.audit(i,trace,PROFILE)
            for w in windows.itertuples():
                n=int(w.days); part=engine.prefix(i,trace,n,PROFILE.friction)
                ps=points if n==len(trace) else checkpoints(engine,i,part,PROFILE.friction,.15)
                _,fund=fund_account(ps)
                rows.append(dict(start=start,rule=rule,window=w.window,end=w.end,**profit_metrics(part),**fund))
    summary=pd.DataFrame(rows)
    assert len(summary)==2*len(old[old.rule.eq('one')])
    summary.to_csv(OUT/'cap3_accounts.csv',index=False)


if __name__=='__main__':main()
