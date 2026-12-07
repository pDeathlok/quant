"""First fixed-policy batch with unlimited external funding and integer lots."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from index_futures_open_funding import (OpenFundingReplay, checkpoints, fund_account, profit_metrics)
from index_futures_volatility import VolatilityReplay
from evaluate_index_futures_two_lots import PROFILES
from evaluate_index_futures_risk_budget_starts import specs, audit_training
from backtest_index_futures import ROOT

OUT = ROOT/'open_funding_fixed_15'
ACTIVE_PROFILES = ('quote_slip1_m15',)
STRATEGIES = {'one':('base','control'), 'one_cooldown':('base','shock_cooldown'),
              'two':('diversified','control'), 'hedge':('hedged','control'),
              'relative_carry':('relative_carry','control')}


def main() -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(end='20261106',base=500000,max_lots=2,max_per_product=1,strategies=STRATEGIES,
        profiles=ACTIVE_PROFILES, funding='Unlimited timely external transfers; never added to trading PnL. Existing margin/reserve and equity-scaled volatility gates removed. Relative variance reduction in hedge/carry retained. No auxiliary learned selector. No new rolling selection in this batch.',
        costs='Current quote0.00002536+slippage0.0001 per side. No new intraday roundtrip/delivery. Borrowing and opportunity cost not assumed.',
        accounting='Open-before-order,open-after-order,settlement and terminal-liquidation checkpoints. Sum-margin. Transfers required at each checkpoint. Withdrawals limited by previous settlement release and current available funds. Terminal newly free funds reported, not retrospectively withdrawn. No-withdraw sensitivity for annual accounts.',
        evaluation='290same monthly+4neighbor starts;single-year reset,to_latest,122/244complete windows;continuous annual PnL;new drawdown in yuan and fraction of500k, NOT old peak-equity percentage. Preserve old fixed/quarterly controls. Full margin variation is funding-only, positions/PnL identical.',
        limits='Daily checkpoints are not exact intraday funding,bank transfer or limit-lock simulation. Previously reused history, not untouchedOOT. No live default upgrade. Final unmatched withdrawal interval censored.')
    encoded=json.dumps(protocol,ensure_ascii=False,indent=2)
    if (OUT/'protocol.json').exists() and (OUT/'protocol.json').read_text()!=encoded:
        raise RuntimeError('Frozen protocol differs')
    (OUT/'protocol.json').write_text(encoded)
    base=VolatilityReplay()
    shared=(base.vol,base.vol_features,base.coverage)
    engines={o:OpenFundingReplay(o,base,shared) for o in ('control','shock_cooldown')}
    old_engines={o:VolatilityReplay(o,base,shared) for o in ('control','shock_cooldown')}
    checks=dict(training=audit_training(base),max_cash_error=0.,old_parity_paths=0,
                capital_invariance_paths=0,prefix_checks=0)
    # Legacy native ABI must reproduce saved paths. Funding rates cannot change
    # funded strategy decisions. Short prefixes remove terminal liquidation only.
    for year in range(2022,2027):
        start=f'{year}0101';i=next(j for j,d in enumerate(base.dates) if d>=start)
        for overlay in old_engines:
            p=PROFILES['quote_slip1_m15']
            _,d=old_engines[overlay].run(i,len(base.dates)-i,'base',p,trace=True)
            prior=ROOT/f'volatility_exits/{year}/ledgers/{start}_fixed_one__{overlay}_quote_slip1_m15.parquet'
            saved=pd.read_parquet(prior)
            np.testing.assert_allclose(d[:,[0,1,2,3]],saved[['pnl','equity','gross_lots','fees']],atol=1e-6,rtol=0)
            checks['old_parity_paths']+=1
        for family,overlay in STRATEGIES.values():
            e=engines[overlay]
            _,a=e.run(i,len(base.dates)-i,family,PROFILES['quote_slip1_m15'],trace=True)
            _,b=e.run(i,len(base.dates)-i,family,PROFILES['quote_slip1_m15'],capital=100.,trace=True)
            np.testing.assert_array_equal(a[:,np.r_[0,2:8,9:34]],b[:,np.r_[0,2:8,9:34]])
            checks['capital_invariance_paths']+=1
            count=min(122,len(a))
            _,short=e.run(i,count,family,PROFILES['quote_slip1_m15'],trace=True)
            np.testing.assert_allclose(short,e.prefix(i,a,count,PROFILES['quote_slip1_m15'].friction),atol=1e-6,rtol=0)
            checks['prefix_checks']+=1
    summary=[];annual=[];flow_summary=[];old=[]
    for year in range(2022,2027):
        (OUT/str(year)).mkdir(exist_ok=True)
        for spec in specs(base.replay.panel,year):
            start=spec['start'];i=next(j for j,d in enumerate(base.dates) if d>=start)
            for name,(family,overlay) in STRATEGIES.items():
                e=engines[overlay];p=PROFILES['quote_slip1_m15']
                _,d=e.run(i,len(base.dates)-i,family,p,trace=True)
                checks['max_cash_error']=max(checks['max_cash_error'],e.audit(i,d,p))
                assert not d[:,4:6].any() and abs(d[:,14:18]).sum(axis=1).max()<=2
                ledger=e.ledger(i,d)
                ledger.to_parquet(OUT/str(year)/f'{start}_{name}.parquet',index=False)
                windows=[('to_latest',len(d))]
                if spec['annual']:
                    windows.append(('single_year',int(ledger.exit_date.str[:4].eq(str(year)).sum())))
                    for y,g in ledger.groupby(ledger.exit_date.str[:4]):
                        # Annual marks of continuous account, not reset returns.
                        profits=np.r_[0.,g.pnl.cumsum().to_numpy()]
                        annual.append(dict(start=start,strategy=name,year=y,net_profit=g.pnl.sum(),
                            base_return=g.pnl.sum()/500000,
                            base_drawdown=float((np.maximum.accumulate(profits)-profits).max()/500000)))
                windows.extend((f'sessions_{h}',h) for h in (122,244) if len(d)>=h)
                for window,count in windows:
                    part=e.prefix(i,d,count,p.friction)
                    stats=profit_metrics(part)
                    for profile in ACTIVE_PROFILES:
                        cfg=PROFILES[profile]
                        points=checkpoints(e,i,part,cfg.friction,cfg.margin)
                        flows,funding=fund_account(points)
                        meta=dict(**spec,strategy=name,profile=profile,window=window,end=e.ends[i+count-1])
                        summary.append(dict(**meta,**stats,**funding))
                        if spec['annual'] and window=='to_latest':
                            flows.to_parquet(OUT/str(year)/f'{start}_{name}_{profile}_funds.parquet',index=False)
                            _,hold=fund_account(points,withdraw=False)
                            flow_summary.append(dict(**meta,**hold))
            # Old fixed and quarterly paths: identical normalized PnL/DD units.
            for strategy in ('fixed_one__control','rolling_one__control','fixed_one__shock_cooldown'):
                for profile in ACTIVE_PROFILES:
                    path=ROOT/f'volatility_exits/{year}/ledgers/{start}_{strategy}_{profile}.parquet'
                    l=pd.read_parquet(path);p=PROFILES[profile]
                    for window,count in [('to_latest',len(l))]+([('single_year',int(l.exit_date.str[:4].eq(str(year)).sum()))] if spec['annual'] else [])+[(f'sessions_{h}',h) for h in (122,244) if len(l)>=h]:
                        pnl=l.pnl.iloc[:count].to_numpy().copy();fee=l.fees.iloc[:count].sum()
                        if count<len(l):
                            last=l.iloc[count-1];extra=0.
                            for position in last.positions.split(';'):
                                if not position:continue
                                code,q=position.split(':');ci=e.codes.index(code)
                                mult=200 if code[:2] in ('IC','IM') else 300
                                extra+=abs(int(q))*e.audit_prices['ending'][i+count-1,ci]*mult*p.friction
                            pnl[-1]-=extra;fee+=extra
                        cum=np.r_[0.,pnl.cumsum()]
                        old.append(dict(**spec,strategy=strategy,profile=profile,window=window,
                            end=l.exit_date.iloc[count-1],net_profit=pnl.sum(),base_return=pnl.sum()/500000,
                            base_drawdown=(np.maximum.accumulate(cum)-cum).max()/500000,fees=fee))
        print('funding completed',year,'summaries',len(summary),flush=True)
        pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(annual).to_csv(OUT/'continuous_annual.csv',index=False)
    pd.DataFrame(old).to_csv(OUT/'old_controls.csv',index=False)
    pd.DataFrame(flow_summary).to_csv(OUT/'no_withdraw_sensitivity.csv',index=False)
    checks['trade_paths']=290*len(STRATEGIES)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    inputs=[ROOT/f'{p}_{suffix}.parquet' for p in base.products for suffix in ('daily','spot')]
    inputs.extend(Path(r['path']) for r in json.loads((ROOT/'volatility_exits/input_hashes.json').read_text()))
    inputs.extend(Path(__file__).with_name(f) for f in ('index_futures_open_funding.py','index_futures_portfolio_fast.cpp'))
    inputs.append(Path(__file__))
    (OUT/'input_hashes.json').write_text(json.dumps([dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(set(inputs))],indent=2))
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__':
    main()
