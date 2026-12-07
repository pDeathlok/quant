"""Causal 2020/21 action-label extension, retaining historical warmup behavior."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from index_futures_volatility import VolatilityReplay
from index_futures_mechanism_diagnostics import analyze_control, ROOT, MAIN, PROFILES
from evaluate_index_futures_action_branches import BranchReplay, stats
from evaluate_index_futures_risk_budget_starts import specs,audit_training
import evaluate_index_futures_action_models as models

OUT=ROOT/'action_history_extension'


def main() -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(date='2026-11-18',history='2020/2021 only, labels end<=20211231. 2010+ prices are not causal model predictions; do not backfill pre2020 model outputs.',
        anchors='Same fixed base,monthly+next4session starts,50w,three main profiles. Existing global calendar, predictions and historical warmup/fallback behavior. No IM before actual listing.',
        arms=['original2022+','all available causal historical fallback paths','only early anchors with finite continuation and trained QVIX at original entry'],
        training='Original36month window,12month decay,alpha20,40dates/4quarters and feature sets unchanged. Train-only extra data; external2022+evaluation rows unchanged.',
        expectation='2020/21 labels expire from36month training before2025, except20211231 may remain at2025Q1 cutoff20241231. 2026 must be identical; wideningwindow is a separate untested hypothesis.',
        limits='Frozen historical vendor snapshots not point-in-time revision archive. Warmup paths causally executable but not mature equivalent models. No new continuous strategy or live promotion.')
    p=OUT/'protocol.json';body=json.dumps(protocol,ensure_ascii=False,indent=2)
    if p.exists() and p.read_text()!=body:raise RuntimeError('Frozen protocol changed')
    p.write_text(body)
    e=VolatilityReplay();branch=BranchReplay(e);checks=dict(training=audit_training(e),accounts=0,branches=0,cash_error=0.,prefix_checks=0)
    tail=np.load(ROOT/'auxiliary_roles/tail_scenarios.npy')
    end=next(i for i,d in enumerate(e.ends) if d>'20211231')
    panic=pd.read_parquet(ROOT/'panic_factors/forecasts.parquet')
    ready={(r.entry_date,r.symbol,r.direction,r.bps):bool(r.ready and r.fallback=='none') for r in panic[panic.model.eq('qvix')].itertuples()}
    coverage=[]
    for product in e.products:
        bars=pd.read_parquet(ROOT/f'{product}_daily.parquet')
        coverage.append(dict(product=product,raw_first=bars.trade_date.min(),raw_last=bars.trade_date.max(),
            panel_first=e.replay.panel.loc[e.replay.panel.symbol.eq(product),'entry_date'].min()))
    pd.DataFrame(coverage).to_csv(OUT/'data_coverage.csv',index=False)
    rows=[];features=[]
    for year in (2020,2021):
        for number,spec in enumerate(specs(e.replay.panel,year),1):
            i=next(j for j,d in enumerate(e.dates) if d>=spec['start'])
            for profile in MAIN:
                p=PROFILES[profile];_,control=e.run(i,end-i,'base',p,trace=True)
                checks['cash_error']=max(checks['cash_error'],e.audit(i,control,p));checks['accounts']+=1
                assert np.all(control[:,17]==0), 'IM cannot be traded before listing'
                fields=dict(start=spec['start'],style='fixed',profile=profile)
                held,_,_=analyze_control(e,tail,control,i,np.zeros(len(e.dates),np.int32),fields)
                for anchor in held:
                    if anchor['native_exit'] or not (anchor['weak'] or anchor['shock']):continue
                    j=e.index[anchor['date']];k=j-i
                    if j+20>end:continue
                    features.append(anchor)
                    branch.intervention=j;paths={'hold':e.prefix(i,control,k+20,p.friction)}
                    for action,cold in [('exit_normal',0),('exit_cold',1)]:
                        branch.cold=cold;_,d=branch.run(i,k+20,'base',p,trace=True)
                        np.testing.assert_allclose(d[:k],control[:k],atol=1e-6,rtol=0)
                        assert d[k,2]==0
                        checks['cash_error']=max(checks['cash_error'],branch.audit(i,d,p))
                        checks['branches']+=1;checks['prefix_checks']+=1;paths[action]=d
                    eq=control[k-1,1];baseline=stats(paths['hold'][k:],eq)
                    mature=bool(np.isfinite(anchor['forecast_net']) and ready.get((anchor['original_entry'],anchor['product'],anchor['side'],3 if p.model_fee==.0003 else 6),False))
                    for action,path in paths.items():
                        result=stats(path[k:],eq)
                        rows.append(dict(**{c:anchor[c] for c in models.KEYS},signal_date=anchor['signal_date'],
                            context='both' if anchor['weak'] and anchor['shock'] else 'weak_only' if anchor['weak'] else 'shock_only',
                            horizon=20,end=e.ends[j+19],action=action,equity=eq,mature_components=mature,
                            delta_return=result['return_value']-baseline['return_value'],delta_dd=result['drawdown']-baseline['drawdown'],**result))
            if number%12==0:print(year,number,'starts',checks['branches'],'branches',flush=True)
    labels=pd.DataFrame(rows);h=pd.DataFrame(features)
    h['forecast_ratio']=h.forecast_net/h.equity_signal;h['forecast_missing']=~np.isfinite(h.forecast_ratio)
    extra=labels.merge(h[models.KEYS+models.ACCOUNT],on=models.KEYS,how='left',validate='many_to_one')
    assert extra.end.le('20211231').all() and extra.signal_date.lt(extra.date).all()
    extra.to_parquet(OUT/'early_training_labels.parquet',index=False)
    h.to_parquet(OUT/'early_states.parquet',index=False)
    checks.update(early_rows=len(extra),early_dates=extra.date.nunique(),mature_dates=extra.loc[extra.mature_components,'date'].nunique())
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    for arm,data in [('all_causal',extra),('mature_only',extra[extra.mature_components])]:
        target=OUT/arm;target.mkdir(exist_ok=True);(target/'protocol.json').write_text(body)
        models.OUT=target;models.main(extra_data=data)
    old=pd.read_csv(ROOT/'action_models/summary.csv',dtype={'year':str})
    comparisons=[]
    for arm in ('all_causal','mature_only'):
        new=pd.read_csv(OUT/arm/'summary.csv',dtype={'year':str})
        m=new.merge(old,on=['profile','model','scope','year'],suffixes=('','_old'),validate='one_to_one')
        m['arm']=arm;m['change_return']=m.delta_return-m.delta_return_old;m['change_dd']=m.delta_dd-m.delta_dd_old
        comparisons.append(m)
        a=pd.read_parquet(ROOT/'action_models/decisions.parquet');b=pd.read_parquet(OUT/arm/'decisions.parquet')
        keys=models.KEYS+['model'];a=a[a.date.ge('20250101')];b=b[b.date.ge('20250101')]
        joined=a.merge(b,on=keys,validate='one_to_one',suffixes=('_old','_new'))
        assert (joined.selected_old==joined.selected_new).all()
        np.testing.assert_allclose(joined.delta_return_old,joined.delta_return_new,atol=1e-12,rtol=0)
        checks[arm+'_recent_identical_rows']=len(joined)
    pd.concat(comparisons).to_csv(OUT/'comparison.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    (OUT/'code_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(models.__file__)]},indent=2))
    print(checks,flush=True)


if __name__=='__main__':main()
