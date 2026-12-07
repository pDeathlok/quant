"""Frozen quarterly core, paired auxiliary holding caps and entry executions."""
import numpy as np
import pandas as pd
from evaluate_index_futures_quarterly_second import OUT as SOURCE, POLICIES, PROFILE
from evaluate_index_futures_cautious_second import replay
from evaluate_index_futures_limit_orders import passive_fill
from index_futures_open_funding import BASE, OpenFundingReplay, checkpoints, fund_account

OUT = SOURCE.parent / 'longer_aux_15'
CAPS = (3,5,10,20,None)


def metrics(pnl):
    path = np.r_[0., pnl.cumsum()]
    return dict(net=pnl.sum(), dd=(np.maximum.accumulate(path)-path).max(),
                daily_sd=pnl.std(ddof=1) if len(pnl)>1 else np.nan)


def main():
    OUT.mkdir(exist_ok=True)
    engine=OpenFundingReplay()
    decisions=pd.read_csv(SOURCE/'decisions.csv',dtype={'start':str,'execution':str})
    years=np.array([int(z[:4]) for z in engine.ends])
    bars={}
    for p in engine.products:
        for r in pd.read_parquet(SOURCE.parent/f'{p}_daily.parquet').itertuples():
            bars[r.ts_code,r.trade_date]=r
    rows=[]; events=[]; funding=[]; cache={}
    for start,g in decisions.groupby('start'):
        g=g.sort_values('execution')
        i=engine.index[g.execution.iloc[0]]
        schedule=np.zeros(len(years),np.int32)
        for r in g.itertuples():
            schedule[engine.index[r.execution]:]=POLICIES.index(r.selected)
        _,core=engine.run(i,len(years)-i,'base',PROFILE,trace=True,schedule=schedule)
        keys=None
        for cap in CAPS:
            trace,trades=replay(engine,i,core,'strong',cache,max_sessions=cap or len(years))
            identity=[(t['entry'],t['side'],t['product']) for t in trades]
            if keys is None: keys=identity
            assert keys==identity
            label=str(cap or 'uncapped')
            pnl=trace[:,0]
            passive=pnl.copy()
            for t in trades:
                d=engine.index[t['entry']]; k=d-i
                p=engine.products.index(t['product'])
                code=engine.codes[int(engine.data[d,p,13])]
                bar=bars[code,t['entry']]
                m=engine.data[d,p,4]; side=t['side']; h=t['days']
                fill=passive_fill(bar,side,1)
                if fill is not None:
                    adj=(bar.open-fill)*(side+PROFILE.friction)*m
                    passive[k]+=adj
                elif h>1:
                    retry=bars[code,engine.dates[d+1]].open
                    passive[k]+=((bar.open-retry)*side+bar.open*PROFILE.friction)*m
                    passive[k+1]-=retry*PROFILE.friction*m
                    adj=(bar.open-retry)*(side+PROFILE.friction)*m
                else:
                    end=bars[code,t['exit']].open
                    passive[k]-=m*(side*(end-bar.open)-bar.open*PROFILE.friction)
                    passive[min(k+1,len(pnl)-1)]+=end*m*PROFILE.friction
                    adj=-t['net']
                events.append(dict(start=start,cap=label,**t,limit_net=t['net']+adj))
            if start=='20220101':
                _,fund=fund_account(checkpoints(engine,i,trace,PROFILE.friction,PROFILE.margin))
                funding.append(dict(start=start,cap=label,**fund))
            for execution,vec in [('open',pnl),('limit_next',passive)]:
                for window,n in [('full',len(vec)),('122',122),('244',244)]:
                    if n<=len(vec):
                        rows.append(dict(start=start,cap=label,execution=execution,window=window,**metrics(vec[:n])))
                if start=='20220101':
                    for year in np.unique(years[i:]):
                        rows.append(dict(start=start,cap=label,execution=execution,window=str(year),**metrics(vec[years[i:]==year])))
    result=pd.DataFrame(rows)
    for cap,folder in [('3','limit_order_followup_15')]:
        old=pd.read_csv(SOURCE.parent/folder/'accounts.csv',dtype={'start':str})
        for execution,rule in [('open','open'),('limit_next','entry_next')]:
            ref=old[(old.leg=='aux')&(old.rule==rule)]
            match=result[(result.cap==cap)&(result.execution==execution)&(result.window=='full')].merge(ref,on='start',validate='one_to_one')
            assert len(match)==290
            np.testing.assert_allclose(match[['net_x','dd_x']],match[['net_y','dd_y']],atol=1e-6,rtol=0)
    for name,df in [('metrics',result),('trades',pd.DataFrame(events)),('funding',pd.DataFrame(funding))]:
        df.to_csv(OUT/f'{name}.csv',index=False)


if __name__=='__main__':
    main()
