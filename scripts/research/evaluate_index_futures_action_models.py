"""Small past-only incremental return/risk models on complete action branches.

Conditional-action evaluation only; not a continuously executed policy backtest.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from backtest_index_futures import ROOT

OUT=ROOT/'action_models'
KEYS=['start','profile','date','product','side','original_entry']
SIGNAL=['age','forecast_ratio','forecast_missing','weak','shock']
ACCOUNT=SIGNAL+['nominal_equity','reserve_surplus_ratio','sigma','giveback_ratio']
ACTIONS=['hold','exit_normal','exit_cold']
LOOKBACK_MONTHS=36


def date_weights(frame: pd.DataFrame, cutoff: str) -> np.ndarray:
    counts=frame.groupby('date').date.transform('size').to_numpy()
    age=(pd.Timestamp(cutoff)-pd.to_datetime(frame.date)).dt.days.to_numpy()
    w=np.exp(-np.log(2)*age/365.25)/counts
    return w*(frame.date.nunique()/w.sum())


def training_rows(frame: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    lower=(pd.Timestamp(cutoff)-pd.DateOffset(months=LOOKBACK_MONTHS)).strftime('%Y%m%d')
    return frame[frame.end.lt(cutoff)&frame.date.ge(lower)].copy()


def weighted_fill(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    values=[]
    for column in x.T:
        valid=np.isfinite(column)
        if not valid.any():values.append(0.);continue
        order=np.argsort(column[valid]);v=column[valid][order];w=weights[valid][order]
        values.append(float(v[np.searchsorted(w.cumsum(),w.sum()/2)]))
    return np.array(values)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str], cutoff: str) -> tuple[np.ndarray,dict]:
    w=date_weights(train,cutoff)
    x=train[features].to_numpy(dtype=float);z=test[features].to_numpy(dtype=float)
    fill=weighted_fill(x,w);x=np.where(np.isfinite(x),x,fill);z=np.where(np.isfinite(z),z,fill)
    scale=StandardScaler().fit(x,sample_weight=w)
    model=Ridge(alpha=20.).fit(scale.transform(x),train[['delta_return','delta_dd']],sample_weight=w)
    pred=model.predict(scale.transform(z))
    return pred,dict(features=features,fill=fill.tolist(),mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),
                     coef=model.coef_.tolist(),intercept=model.intercept_.tolist(),weight_sum=float(w.sum()))


def register() -> None:
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=dict(date='2026-11-18',end='20261106',phase='Small incremental models; no live change, no new continuous policy backtest.',
        labels='Frozen fixed-base complete-account action branches;20sessions primary, delta return and delta DD relative hold; mature strictly before quarterly cutoff. Earlier5/60 labels retained, no horizon selection.',
        features=dict(signal=SIGNAL,account=ACCOUNT),
        weights='Each execution date total weight1 before12month half-life; normalize sum to unique date count. Never count repeated account starts as independent information. Imputation/scaling training-only, weighted.',
        models='Two multi-output Ridge models per exit action, alpha20 fixed. Signal-only and account-expanded. Missing forecast has explicit indicator. Separate profiles, no cost pooling, no raw date/product/account IDs, no interactions or hyperparameter search.',
        training='Past36months, minimum40unique dates and4quarters. Before readiness all learned arms hold. No pre2022 sample invented. Quarterly refit using labels end<cutoff, cutoff previous quarter end.',
        selectors='Hold,always normal exit,always cold exit,previous context mean selector,pooled historical mean,sig Ridge,account Ridge,account Ridge normal-only. Utility delta=pred_delta_return+.5pred_delta_DD. Hold utility0, choose max>0, deterministic hold on tie. Same maturity/readiness for pooled and Ridge.',
        evaluation='Date/event-balanced realized delta return,deltaDD,utility,exit fraction,readiness,independent dates; peryear since2022,main15/25/highcost,annual2bpsensitivity; also same model-ready sample and direct account-minus-signal paired delta. MAE on ready predictions vs pooledmean. No annualizing or stitching overlapping forks.',
        leakage='Rules frozen before results. Quarterly train audit and future-append invariance. All history repeatedly researched, causal split is not freshOOT.',
        advancement='Do not promote from in-sample fit,oracle bound or one year. Need incremental benefit over hold and pooled/simple baselines in recent years across15/25margin, with return and risk both reported; otherwise do not run/publish a learned continuous strategy as an improvement.')
    text=json.dumps(protocol,ensure_ascii=False,indent=2);p=OUT/'protocol.json'
    if p.exists() and p.read_text()!=text:raise RuntimeError('Protocol already frozen')
    p.write_text(text)


def build_data() -> pd.DataFrame:
    branches=pd.read_parquet(ROOT/'action_branches/paired_branches.parquet')
    branches=branches[branches.horizon.eq(20)].copy()
    held=pd.concat([pd.read_parquet(ROOT/'mechanism_diagnostics'/f'held_states_{y}.parquet') for y in range(2022,2027)])
    held=held[held['style'].eq('fixed')].copy()
    held['forecast_ratio']=held.forecast_net/held.equity_signal
    held['forecast_missing']=~np.isfinite(held.forecast_ratio)
    cols=[*KEYS,*[f for f in ACCOUNT if f not in branches.columns]]
    d=branches.merge(held[cols],on=KEYS,how='left',validate='many_to_one')
    assert d.age.notna().all() and d.signal_date.lt(d.date).all()
    return d


def main(extra_data: pd.DataFrame | None = None) -> None:
    if extra_data is None:register()
    d=build_data();predictions=[];audit=[];outcomes=[]
    legacy=pd.read_csv(ROOT/'action_branches/selection_outcomes.csv',dtype={'date':str,'original_entry':str})
    old_select=legacy.set_index(['profile','date','product','side','original_entry']).selected.to_dict()
    prefix_checks=0
    for profile,g in d.groupby('profile'):
        pool=g if extra_data is None else pd.concat([g,extra_data[extra_data.profile.eq(profile)]],ignore_index=True)
        for quarter,test in g.groupby(pd.to_datetime(g.date).dt.to_period('Q')):
            cutoff=(quarter.start_time-pd.Timedelta(days=1)).strftime('%Y%m%d')
            train=training_rows(pool,cutoff)
            base=train[train.action.eq('exit_normal')]
            dates=base.date.nunique();quarters=pd.to_datetime(base.date).dt.to_period('Q').nunique()
            ready=dates>=40 and quarters>=4
            anchors=test[test.action.eq('hold')].set_index(KEYS)
            arrays={a:test[test.action.eq(a)].set_index(KEYS).reindex(anchors.index) for a in ACTIONS}
            scores={m:np.zeros((len(anchors),3)) for m in ['pooled','ridge_signal','ridge_account','account_normal_only']}
            for a in ACTIONS[1:]:
                tr=train[train.action.eq(a)];te=arrays[a].reset_index();ai=ACTIONS.index(a)
                for model,features in [('pooled',[]),('ridge_signal',SIGNAL),('ridge_account',ACCOUNT)]:
                    pred=np.zeros((len(te),2));parameters={}
                    if ready:
                        assert tr.end.max()<cutoff
                        if model=='pooled':
                            mean=np.average(tr[['delta_return','delta_dd']],axis=0,weights=date_weights(tr,cutoff))
                            pred[:]=mean;parameters={'mean':mean.tolist()}
                        else:
                            pred,parameters=fit_predict(tr,te,features,cutoff)
                            if model=='ridge_account' and a=='exit_normal':
                                # Appending future outcomes cannot affect the selected training set or fitted output.
                                future=g[g.date.ge(cutoff)].copy();future['delta_return']=1000.;future['delta_dd']=-999.
                                check=training_rows(pd.concat([tr,future[future.action.eq(a)]]),cutoff)
                                np.testing.assert_array_equal(check.index,tr.index)
                                repeat,_=fit_predict(check,te,features,cutoff)
                                np.testing.assert_allclose(pred,repeat,rtol=0,atol=1e-12);prefix_checks+=1
                    scores[model][:,ai]=pred[:,0]+.5*pred[:,1]
                    if model=='ridge_account' and a=='exit_normal':scores['account_normal_only'][:,ai]=scores[model][:,ai]
                    audit.append(dict(profile=profile,quarter=str(quarter),cutoff=cutoff,action=a,model=model,
                        ready=ready,history_dates=dates,history_quarters=quarters,train_rows=len(tr),
                        last_maturity=tr.end.max() if len(tr) else '',parameters=json.dumps(parameters)))
                    pr=te[KEYS+['end','delta_return','delta_dd']].copy()
                    pr=pr.assign(quarter=str(quarter),action=a,model=model,ready=ready,
                                 pred_return=pred[:,0],pred_dd=pred[:,1])
                    predictions.append(pr)
            selections={m:np.argmax(s,axis=1) for m,s in scores.items()}
            selections.update(hold=np.zeros(len(anchors),int),always_normal=np.ones(len(anchors),int),always_cold=np.full(len(anchors),2,int))
            selections['past_context']=np.array([ACTIONS.index(old_select[(k[1],k[2],k[3],k[4],k[5])]) for k in anchors.index])
            for model,selected in selections.items():
                dr=np.column_stack([arrays[a].delta_return for a in ACTIONS]);dd=np.column_stack([arrays[a].delta_dd for a in ACTIONS])
                ix=np.arange(len(anchors));rr=dr[ix,selected];rd=dd[ix,selected]
                out=anchors.reset_index()[KEYS+['end','context']].copy()
                outcomes.append(out.assign(model=model,ready=ready,selected=np.array(ACTIONS)[selected],
                    delta_return=rr,delta_dd=rd,delta_utility=rr+.5*rd,exit_chosen=selected>0,
                    positive_delta=rr>1e-10,negative_delta=rr< -1e-10))
            print(profile,quarter,'dates',dates,'ready',ready,flush=True)
    pred=pd.concat(predictions,ignore_index=True);out=pd.concat(outcomes,ignore_index=True);aud=pd.DataFrame(audit)
    pred.to_parquet(OUT/'predictions.parquet',index=False);out.to_parquet(OUT/'decisions.parquet',index=False);aud.to_csv(OUT/'training_audit.csv',index=False)
    events=out.groupby(['profile','date','product','side','original_entry','end','model','ready'])[
        ['delta_return','delta_dd','delta_utility','exit_chosen','positive_delta','negative_delta']].mean().reset_index()
    events.to_csv(OUT/'event_decisions.csv',index=False)
    concentration=[]
    recent=events[events.ready&events.date.str.startswith('2026')&events.model.isin(['ridge_signal','ridge_account','pooled'])]
    for (profile,model),part in recent.groupby(['profile','model']):
        days=part.groupby('date').delta_return.mean();loss=-days.clip(upper=0)
        concentration.append(dict(profile=profile,model=model,dates=len(days),negative_dates=int(loss.gt(0).sum()),
            largest_loss_share=float(loss.max()/loss.sum()) if loss.sum() else 0.,
            three_largest_share=float(loss.nlargest(3).sum()/loss.sum()) if loss.sum() else 0.))
    pd.DataFrame(concentration).to_csv(OUT/'loss_concentration_2026.csv',index=False)
    rows=[]
    for (profile,model),g in events.groupby(['profile','model']):
        for scope,part in [('all',g),('ready',g[g.ready])]:
            for year,s in [('all',part),*list(part.groupby(part.date.str[:4]))]:
                if not len(s):continue
                days=s.groupby('date').mean(numeric_only=True)
                rows.append(dict(profile=profile,model=model,scope=scope,year=year,dates=len(days),events=len(s),
                    **{c:float(days[c].mean()) for c in ['delta_return','delta_dd','delta_utility','exit_chosen','positive_delta','negative_delta','ready']}))
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False)
    errors=[]
    p=pred[pred.ready].copy();p['abs_return_error']=abs(p.pred_return-p.delta_return);p['abs_dd_error']=abs(p.pred_dd-p.delta_dd)
    for (profile,model,action),g in p.groupby(['profile','model','action']):
        for year,s in [('all',g),*list(g.groupby(g.date.str[:4]))]:
            days=s.groupby(['date','product','side','original_entry'])[['abs_return_error','abs_dd_error']].mean().groupby(level=0).mean()
            errors.append(dict(profile=profile,model=model,action=action,year=year,dates=len(days),**days.mean().to_dict()))
    pd.DataFrame(errors).to_csv(OUT/'prediction_errors.csv',index=False)
    checks=dict(training_rows=len(aud),future_append_checks=prefix_checks,unique_dates=d.date.nunique(),
        prediction_rows=len(pred),decision_rows=len(out),strict_maturity=bool((aud.last_maturity.eq('')|aud.last_maturity.lt(aud.cutoff)).all()),
        no_new_continuous_strategy=True)
    assert checks['strict_maturity']
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    inputs=[ROOT/'action_branches/paired_branches.parquet',ROOT/'action_branches/selection_outcomes.csv',*[ROOT/'mechanism_diagnostics'/f'held_states_{y}.parquet' for y in range(2022,2027)]]
    (OUT/'input_hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},indent=2))
    (OUT/'code_hashes.json').write_text(json.dumps({Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
    lines=['# 退出动作增量模型：季度成熟标签验证','','固定入场政策、20日完整账户分支。下表为相对持有的条件增量，非年度策略收益，不能累加或年化。回撤增量为正代表改善。','','| 情景 | 年 | 模型 | 日期 | 收益增量pp | 回撤增量pp | 效用增量pp | 退出比例 | 就绪比例 |','|---|---|---|---:|---:|---:|---:|---:|---:|']
    s=summary[summary.scope.eq('all')]
    for r in s.itertuples():lines.append(f'| {r.profile} | {r.year} | {r.model} | {r.dates} | {100*r.delta_return:.2f} | {100*r.delta_dd:.2f} | {100*r.delta_utility:.2f} | {r.exit_chosen:.1%} | {r.ready:.1%} |')
    lines.extend(['','样本按事件再按日期平衡；就绪子样本另存summary.csv。训练每个日期总权重相同后施加12个月半衰期，预处理只拟合历史。未来标签严格成熟于季度切点之前。','','Ridge正则强度20固定，40日期/4季度就绪；无调参、无品种/年份例外。增量收益与回撤分别预测，以收益+0.5回撤选动作；持有增量0。复杂度与历史均值对照。','','这是重复研究历史上的条件动作验证，不是全新OOT、循环策略或新季度重选结果。预测误差降低不保证动作收益提高；不能将各时点动作收益拼接成净值。','','```json',json.dumps(checks,indent=2),'```',''])
    (OUT/'report.md').write_text('\n'.join(lines))
    print(summary[summary.profile.eq('quote_slip1_m15')&summary.scope.eq('all')].to_string(index=False));print(checks)


if __name__=='__main__':main()
