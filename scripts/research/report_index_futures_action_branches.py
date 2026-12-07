"""Quantify feasible action dispersion versus a past-only selector."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate_index_futures_action_branches import OUT


def main() -> None:
    d=pd.concat([pd.read_parquet(OUT/f'branches_{y}.parquet') for y in range(2022,2027)],ignore_index=True)
    keys=['start','profile','date','product','side','original_entry','horizon','end','context']
    baseline=d[d.action.eq('hold')][keys+['return_value','drawdown']]
    d=d.merge(baseline,on=keys,validate='many_to_one',suffixes=('','_hold'))
    d['delta_return']=d.return_value-d.return_value_hold
    d['delta_dd']=d.drawdown-d.drawdown_hold
    d['utility']=d.return_value+.5*d.drawdown
    d.to_parquet(OUT/'paired_branches.parquet',index=False)
    # Starting accounts are not independent market observations.
    events=d.groupby(['profile','date','product','side','original_entry','horizon','end','context','action'])[
        ['return_value','drawdown','delta_return','delta_dd','utility','flat_days','entries','fees']].mean().reset_index()
    events.to_csv(OUT/'event_outcomes.csv',index=False)
    common_keys=['profile','date','product','side','original_entry','context','action']
    coverage=events.groupby(common_keys).horizon.nunique()
    complete=coverage[coverage.eq(3)].reset_index()[common_keys]
    common=events.merge(complete,on=common_keys,validate='many_to_one')
    common_rows=[]
    for key,g in common.groupby(['profile','horizon','action']):
        day=g.groupby('date')[['delta_return','delta_dd']].mean()
        common_rows.append(dict(zip(['profile','horizon','action'],key),dates=len(day),
            mean_delta_return=day.delta_return.mean(),mean_delta_dd=day.delta_dd.mean()))
    pd.DataFrame(common_rows).to_csv(OUT/'common_horizon_summary.csv',index=False)
    records=[];decisions=[]
    for profile,g in events[events.horizon.eq(20)].groupby('profile'):
        for quarter,sample in g.groupby(pd.to_datetime(g.date).dt.to_period('Q')):
            cutoff=quarter.start_time-pd.Timedelta(days=1)
            lower=cutoff-pd.DateOffset(months=36)
            hist=g[g.end.lt(cutoff.strftime('%Y%m%d'))&g.date.ge(lower.strftime('%Y%m%d'))]
            for context,part in sample.groupby('context'):
                past=hist[hist.context.eq(context)]
                days=past.date.nunique();quarters=pd.to_datetime(past.date).dt.to_period('Q').nunique()
                selected='hold';means={}
                if days>=20 and quarters>=2:
                    means=past.groupby(['date','action']).utility.mean().groupby('action').mean().to_dict()
                    selected=max(['hold','exit_normal','exit_cold'],key=lambda x:means[x])
                decisions.append(dict(profile=profile,quarter=str(quarter),context=context,cutoff=cutoff.strftime('%Y%m%d'),
                    history_dates=days,history_quarters=quarters,history_last_maturity=past.end.max() if len(past) else '',
                    selected=selected,fallback=not bool(means),scores=json.dumps(means)))
                for key,ev in part.groupby(['date','product','side','original_entry','end']):
                    x=ev.set_index('action');best=x.return_value.idxmax();bestu=x.utility.idxmax()
                    records.append(dict(profile=profile,**dict(zip(['date','product','side','original_entry','end'],key)),context=context,
                        selected=selected,fallback=not bool(means),oracle_return_action=best,oracle_utility_action=bestu,
                        normal_delta=x.loc['exit_normal','delta_return'],cold_delta=x.loc['exit_cold','delta_return'],
                        selected_delta=x.loc[selected,'delta_return'],selected_dd_delta=x.loc[selected,'delta_dd'],
                        oracle_return_delta=x.loc[best,'delta_return'],
                        oracle_utility_delta=x.loc[bestu,'utility']-x.loc['hold','utility'],
                        selected_utility_delta=x.loc[selected,'utility']-x.loc['hold','utility'],
                        selected_worse_than_hold=x.loc[selected,'delta_return'] < -1e-10))
    selections=pd.DataFrame(decisions)
    valid=selections.history_last_maturity.ne('')
    assert selections.loc[valid,'history_last_maturity'].lt(selections.loc[valid,'cutoff']).all()
    selections.to_csv(OUT/'selection_audit.csv',index=False)
    choices=pd.DataFrame(records);choices.to_csv(OUT/'selection_outcomes.csv',index=False)
    summaries=[]
    for profile,g in choices.groupby('profile'):
        for year,s in [('all',g),*list(g.groupby(g.date.str[:4]))]:
            day=s.groupby('date').mean(numeric_only=True)
            summaries.append(dict(profile=profile,year=year,dates=len(day),events=len(s),
                **{c:day[c].mean() for c in ['normal_delta','cold_delta','selected_delta','oracle_return_delta','selected_dd_delta',
                                            'selected_utility_delta','oracle_utility_delta','fallback','selected_worse_than_hold']}))
    summary=pd.DataFrame(summaries);summary.to_csv(OUT/'selection_summary.csv',index=False)
    horizon=[]
    for key,g in events.groupby(['profile','horizon','action']):
        for year,s in [('all',g),*list(g.groupby(g.date.str[:4]))]:
            day=s.groupby('date').mean(numeric_only=True)
            horizon.append(dict(zip(['profile','horizon','action'],key),year=year,dates=len(day),
                mean_delta_return=day.delta_return.mean(),mean_delta_dd=day.delta_dd.mean(),
                positive_delta_fraction=day.delta_return.gt(1e-10).mean(),negative_delta_fraction=day.delta_return.lt(-1e-10).mean()))
    pd.DataFrame(horizon).to_csv(OUT/'horizon_summary.csv',index=False)
    checks=json.loads((OUT/'checks.json').read_text());checks.update(outcome_rows=len(d),
        unique_anchor_dates=d.date.nunique(),selection_rows=len(choices),selector_audits=len(selections),strict_label_maturity=True,
        no_joint_policy_backtest=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    lines=['# 同状态动作分支：选择上限与实际选择能力','',
        '历史截至2026-11-06。先固定base入场政策，50万元、不补资、一手；保留最多两手框架但本轮不加第二手。每个分支仅在同一状态干预一次，后续按原规则交易。','',
        '这是完整账户条件分支的标签研究，不是每逢信号都执行的新策略回测。不同起点及窗口重叠，下面的平均增量不能相加、年化或拼接为年度收益。季度重选增量尚未测试。','',
        '## 20日条件分支：按市场日期平衡的收益增量','',
        '相对继续原规则持有，单位百分点。事后最优使用未来结果，不可执行。历史选择器仅使用过去36个月且在季度切点前已成熟的20日标签，按weak_only/shock_only/both三种预定状态取平均效用最高动作；至少20个日期、2个季度，否则回退持有。效用=收益+0.5×回撤（回撤为负）。它只是简单可预测性基线，未用结果调参。','',
        '| 情景 | 年份 | 日期数 | 退出正常恢复 | 退出冷却恢复 | 历史选择器 | 事后最高收益 | 历史不足回退比例 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary.itertuples():
        lines.append(f'| {r.profile} | {r.year} | {r.dates} | {100*r.normal_delta:.2f} | {100*r.cold_delta:.2f} | {100*r.selected_delta:.2f} | {100*r.oracle_return_delta:.2f} | {r.fallback:.1%} |')
    lines.extend(['','## 解释边界','',
        '- 动作集合增加只能保证已知未来时的最大可选收益不下降；不知道未来的选择器没有这个保证。最优收益动作可能比持有回撤更大，另存oracle_utility_delta供同目标比较。',
        '- 所有原生退出优先。分支发生于原规则仍持仓、续持首次转弱或原EWMA冲击出现的状态。只在有意义的已知状态比较，不按未来损失筛选。',
        '- 退出后允许其他指数和原标的重新入场；冷却仅阻止退出品种，恢复连续两个有效平静收盘。后续不自动重复新增冲击退出，因此不能与上一轮持续EWMA覆盖策略混同。',
        '- 各分支使用同一账户前缀、实际权益和费用、原每5日入场日历、原预测/原生退出/资金储备；5/20/60日结束统一扣假设平仓成本。末端不足窗口不补零。',
        '- 历史选择器复用已研究历史，只是过去标签约束的诊断，不是新OOT。早期缺训练样本回退持有，不将零增量解释成学到有效策略。',
        '- 下一步若构建循环动作策略，必须按该策略自身产生的状态重新评估，再在分支实际权益下做季度重选。不能将这些条件分支的事后最佳动作直接拼接为真实账户。','',
        '## 核对','', '```json',json.dumps(checks,indent=2),'```',''])
    (OUT/'report.md').write_text('\n'.join(lines))
    paths=[Path(__file__),Path(__file__).with_name('evaluate_index_futures_action_branches.py'),Path(__file__).with_name('index_futures_portfolio_fast.cpp')]
    (OUT/'code_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))
    print(summary.to_string(index=False));print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
