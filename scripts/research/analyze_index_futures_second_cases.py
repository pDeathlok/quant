"""Reconcile individual quarterly auxiliary fills and compare paired exit times."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import pandas as pd

from evaluate_index_futures_quarterly_second import OUT as SOURCE, POLICIES, PROFILE
from index_futures_open_funding import OpenFundingReplay

OUT=SOURCE.parent/'quarterly_second_cases_15'
FEE=PROFILE.friction


def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'protocol.txt').write_text(
        'All ordinary/strong observed trade episodes, de-duplicate by rule, entry, exit, pair and side. '
        'Entry indicators as of preceding close; actual contract open/close, spot open proxy; '
        'caps 1/3 vs original 5 sessions. First adverse close exits next open. '
        'Delayed confirmation requires favorable first close vs entry open; enter next open, retain original exit. '
        'Sixth session only after 5-session exit while original core continues and contract does not roll. '
        'All alternative fills pay both sides. Event-level only, no threshold search. '
        'Choose worst ordinary, worst strong, worst strong short and best strong profit as case anchors.')
    engine=OpenFundingReplay()
    types={k:str for k in ('entry','exit','start','execution')}
    log=pd.read_csv(SOURCE/'trades.csv',dtype=types)
    decisions=pd.read_csv(SOURCE/'decisions.csv',dtype=types)
    bars={};spots={}
    for p in engine.products:
        df=pd.read_parquet(SOURCE.parent/f'{p}_daily.parquet')
        for code,g in df.groupby('ts_code'):
            bars[code]=g.set_index('trade_date').sort_index()
        spots[p]=pd.read_parquet(SOURCE.parent/f'{p}_spot.parquet').set_index('trade_date').sort_index()
    @lru_cache(None)
    def core_path(start):
        policy=decisions[decisions.start.eq(start)].sort_values('execution')
        begin=engine.index[policy.execution.iloc[0]]
        schedule=np.zeros(len(engine.dates),np.int32)
        for row in policy.itertuples():
            schedule[engine.index[row.execution]:]=POLICIES.index(row.selected)
        _,path=engine.run(begin,len(engine.dates)-begin,'base',PROFILE,trace=True,schedule=schedule)
        return begin,path
    rows=[];path_rows=[]
    # Starts can diverge after an identical entry; verify every account for the optional extension.
    keys=['rule','entry','exit','core','product','side']
    for key,g in log.groupby(keys):
        rule,entry,end,core,product,side=key
        row=g.iloc[0]; d=engine.index[entry];p=engine.products.index(product);c=engine.products.index(core)
        data=engine.data[d,p];code=engine.codes[int(data[13])];mult=data[4]
        b=bars[code]; spot=spots[product]; signal=engine.replay.groups[d][0].trade_date
        assert signal<entry
        entry_price=b.at[entry,'open']
        def net(a,z):
            o=b.at[a,'open']; e=b.at[z,'open']
            return mult*(side*(e-o)-FEE*(e+o))
        n=int(row.days); dates=engine.dates[d:d+n]; ends=engine.ends[d:d+n]
        assert dates[0]==entry and ends[-1]==end
        core_rows=[];extend=[];reasons=[]
        for start in g.start.unique():
            begin,cp=core_path(start); k=d-begin
            assert cp[k,14+c] and (cp[k:k+n,14+c]==cp[k,14+c]).all()
            core_rows.append((cp[k,14+c],cp[k:k+n,22+c].sum()))
            if end not in engine.index: reasons.append('样本结束');extend.append(False);continue
            u=d+n
            if not cp[k+n,14+c]:reasons.append('主仓退出');extend.append(False)
            elif not engine.data[u,p,0] or engine.codes[int(engine.data[u,p,13])]!=code:
                reasons.append('合约切换或缺报价');extend.append(False)
            else: reasons.append('5日到期');extend.append(n==5)
        assert len(set(a for a,_ in core_rows))==1
        core_side=core_rows[0][0]
        # Core mark-to-market includes each execution interval, excludes close fee at following open.
        coregross=sum(core_side*(engine.data[u,c,2]-engine.data[u,c,1])*engine.data[u,c,4] for u in range(d,d+n))
        def tr(o,z):return side*(z/o-1)
        cov=engine.cov[d][np.ix_([c,p],[c,p])]
        nom=engine.vol[d,[c,p],1,5]*engine.data[d,[c,p],4]*[core_side,side]
        risk_ratio=float(np.sqrt(nom@cov@nom/(nom[0]**2*cov[0,0])))
        corr=cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])
        prob,mu,risk=engine.old.evidence[d,p,int(side>0),0,0,3]
        history=spot.loc[:signal].close
        known_close=b.at[signal,'close']
        spot_component=side*mult*(spot.at[end,'open']-spot.at[entry,'open'])
        gross=side*mult*(b.at[end,'open']-entry_price)
        vals=[];intraday=gap=0.;first_adverse=None
        for j,(day,z) in enumerate(zip(dates,ends)):
            o,cl=b.loc[day,['open','close']];e=b.at[z,'open']
            oc=side*(cl-o)*mult;co=side*(e-cl)*mult;intraday+=oc;gap+=co
            if cl!=entry_price and side*(cl-entry_price)<0 and first_adverse is None:first_adverse=j
            vals.append(net(entry,z))
            path_rows.append(dict(rule=rule,entry=entry,core=core,product=product,day=day,next_open=z,open=o,close=cl,
                next_open_price=e,intraday=oc,overnight=co,liquidated_next_open=vals[-1]))
        np.testing.assert_allclose(vals[-1],g.net,rtol=0,atol=1e-6)
        np.testing.assert_allclose(intraday+gap,gross,rtol=0,atol=1e-6)
        additional=net(entry,engine.ends[d+n])-vals[-1] if all(extend) else 0.
        rows.append(dict(rule=rule,entry=entry,end=end,core=core,core_side=core_side,product=product,
            side=side,code=code,signal=signal,days=n,calendar_days=(pd.Timestamp(end)-pd.Timestamp(entry)).days,
            exit_reason='/'.join(sorted(set(reasons))),direction_score=max(data[7:9]),win_score=prob,
            forecast_net=mu,forecast_risk=risk,signed_spot5=tr(history.iloc[-6],history.iloc[-1]),
            signed_spot20=tr(history.iloc[-21],history.iloc[-1]),opening_gap=tr(known_close,entry_price),
            corr=corr,vol_ratio=risk_ratio,core_gross=coregross,spot_pnl=spot_component,basis=gross-spot_component,
            fees=gross-vals[-1],intraday=intraday,overnight=gap,actual=vals[-1],cap1=vals[0],cap3=vals[min(n,3)-1],
            adverse_exit=vals[first_adverse] if first_adverse is not None else vals[-1],
            delayed=net(dates[1],end) if n>1 and tr(entry_price,b.at[entry,'close'])>0 else 0.,
            extendable=all(extend),extension_mixed=any(extend)!=all(extend),extend6=vals[-1]+additional))
    df=pd.DataFrame(rows); df.to_csv(OUT/'events.csv',index=False)
    pd.DataFrame(path_rows).to_csv(OUT/'path.csv',index=False)
    assert not df.extension_mixed.any()
    print(df.groupby('rule').actual.agg(['size','sum']))
    for _,g in df.groupby('rule'):
        print(g.groupby(g.actual.lt(0)).size())
        print(g[['actual','cap1','cap3','adverse_exit','delayed','extend6']].sum().round())
    print(df[df.rule.eq('strong')].sort_values('actual').iloc[[0,1,2,-1]].T)
if __name__=='__main__': main()
