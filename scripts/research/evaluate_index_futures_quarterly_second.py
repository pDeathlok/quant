"""Quarterly core re-selection under open funding, with paired auxiliary overlays."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from evaluate_index_futures_cautious_second import PRIOR, PROFILE, replay
from evaluate_index_futures_risk_budget_starts import Selector, POLICIES, audit_training
from evaluate_index_futures_multistart import select_policy, summarize_policy
from index_futures_open_funding import BASE, OpenFundingReplay, profit_metrics, checkpoints, fund_account

OUT = PRIOR.parent / 'quarterly_second_15'
RULES = ('one', 'ordinary', 'strong')


def main():
    OUT.mkdir(exist_ok=True)
    protocol = dict(end='20261106', base=BASE, margin=.15, open_funding=True, policies=POLICIES,
        history='Same previous36m monthly 122/244 complete window starts from validated reference calendar. Recompute all candidate PnL under open funding. Return and absolute PnL drawdown scaled by 500k in selection and evaluation. Prior year half-life. Startup then original quarter changes.',
        switch='Original eligibility, score and incumbent drawdown gates. Expected 61-day edge >= max(2500 yuan, 3x estimated switch cost). Use prior close mark of incumbent plus largest available prior close candidate notional (stable conservative estimate across listed contract months). No affordability gate.',
        overlay='Identical quarterly core schedule/positions for all arms. Same frozen ordinary/strong synchronous auxiliary definitions, independent of primary policy. Aux does not feed back to primary selection.',
        eval='15% only, original friction, 290 starts, single year, start to end, 122/244, continuous annual marks. No parameter search.')
    body=json.dumps(protocol,indent=2)
    path=OUT/'protocol.json'
    if path.exists() and path.read_text()!=body: raise ValueError('Protocol differs')
    path.write_text(body)
    engine=OpenFundingReplay()
    grid=Selector(engine)
    training=audit_training(engine)
    marks={}
    for product in engine.products:
        bars=pd.read_parquet(PRIOR.parent/f'{product}_daily.parquet')
        mult=200 if product in ('IC','IM') else 300
        for date, price in (bars[bars.vol.gt(0)].groupby('trade_date').close.max()*mult).items():
            marks[date]=max(marks.get(date,0.),float(price))
    validation=[]; choices=[]; windows_out=[]; events=[]; annual=[]; prefixes=0
    cache={}; errors=[]; scorelog=[]
    @lru_cache(None)
    def history(start,horizon,policy):
        stats,trace=engine.run(start,horizon,policy,PROFILE,trace=True)
        metrics=profit_metrics(trace)
        stats.update(max_drawdown=-metrics['base_drawdown'], total_return=metrics['base_return'])
        validation.append(stats.copy())
        return stats
    @lru_cache(None)
    def scores(cutoff):
        template=grid.template(cutoff)
        result={}
        for policy in POLICIES:
            df=pd.DataFrame([history(r.start,int(r.horizon),policy) for r in template.itertuples()])
            assert df.end.max()<=cutoff and not df.duplicated(['start','horizon']).any()
            result[policy]=summarize_policy(df,cutoff)
            scorelog.append(dict(cutoff=cutoff,policy=policy,**result[policy]))
        return result

    groups=engine.replay.groups
    boundaries=[j for j in range(1,len(groups)) if groups[j][0].quarter!=groups[j-1][0].quarter]
    prior=pd.read_csv(PRIOR/'summary.csv',dtype={'start':str})
    for start, windows in prior[prior.strategy.eq('one')].groupby('start'):
        i=next(j for j,day in enumerate(engine.dates) if day>=start)
        current='base'
        schedule=np.zeros(len(groups),dtype=np.int32)
        for j in [i]+[j for j in boundaries if j>i]:
            cutoff=groups[j][0].trade_date
            assert cutoff<engine.dates[j]
            closing=0.
            if i!=j:
                _,prefix=engine.run(i,j-i,'base',PROFILE,trace=True,schedule=schedule)
                for p in np.flatnonzero(prefix[-1,14:18]):
                    code=engine.codes[int(prefix[-1,10+p])]
                    closing+=engine.replay.closes[cutoff,code]*engine.data[j-1,p,4]
            cost=(closing+marks[cutoff])*PROFILE.friction
            selected,reason,details=select_policy(scores(cutoff),current,'multi_funded',
                initial=j==i,equity=BASE,estimated_cost=cost)
            choices.append(dict(start=start,execution=engine.dates[j],cutoff=cutoff,
                incumbent=current,selected=selected,stage='startup' if i==j else 'quarter',reason=reason,**details))
            current=selected
            schedule[j:]=POLICIES.index(selected)
        _,core=engine.run(i,len(groups)-i,'base',PROFILE,trace=True,schedule=schedule)
        for rule in RULES:
            daily,trades=(core.copy(),[]) if rule=='one' else replay(engine,i,core,rule,cache)
            events.extend(dict(start=start,rule=rule,**trade) for trade in trades)
            all_points=checkpoints(engine,i,daily,PROFILE.friction,.15)
            post=all_points[all_points.phase.isin(['open_post','settle'])]
            daily[:,8]=(BASE+post.pnl-post.margin).to_numpy().reshape(-1,2).min(axis=1)
            errors.append(engine.audit(i,daily,PROFILE))
            assert np.all((core[:,14:18]==0)|(daily[:,14:18]==core[:,14:18]))
            if start.endswith('0101'):
                check=min(122,len(daily))
                _,shortcore=engine.run(i,check,'base',PROFILE,trace=True,schedule=schedule)
                short=shortcore if rule=='one' else replay(engine,i,shortcore,rule,cache)[0]
                np.testing.assert_allclose(engine.prefix(i,daily,check,PROFILE.friction)[:,0],short[:,0],atol=1e-6)
                prefixes+=1
                years=np.array([v[:4] for v in engine.ends[i:]])
                for y in np.unique(years):
                    annual.append(dict(start=start,rule=rule,year=y,**profit_metrics(daily[years==y])))
            for w in windows.itertuples():
                n=int(w.days);part=engine.prefix(i,daily,n,PROFILE.friction)
                points=all_points if n==len(daily) else checkpoints(engine,i,part,PROFILE.friction,.15)
                _,fund=fund_account(points)
                windows_out.append(dict(start=start,rule=rule,window=w.window,end=w.end,**profit_metrics(part),**fund))
        if start.endswith('0101'):print(start,flush=True)
    for name,rows in [('summary',windows_out),('decisions',choices),('history',validation),('scores',scorelog),('trades',events),('continuous_annual',annual)]:
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    checks=dict(training=training,max_cash_error=max(errors),paths=len(errors),prefix_checks=prefixes,code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))


if __name__=='__main__':
    main()
