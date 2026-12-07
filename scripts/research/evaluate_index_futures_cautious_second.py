"""Paired fixed-core experiment. One auxiliary opportunity per core entry."""
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

from index_futures_open_funding import OpenFundingReplay, checkpoints, fund_account, profit_metrics
from evaluate_index_futures_two_lots import PROFILES
from backtest_index_futures import ROOT

OUT = ROOT / "cautious_second_15"
PRIOR = ROOT / "open_funding_fixed_15"
PROFILE = PROFILES["quote_slip1_m15"]
RULES = ("ordinary", "strong", "lower_variance", "both")


def eligible_candidates(engine, day, core, core_side, rule):
    """All scores and contract notionals come from the signal close."""
    options = []
    data = engine.data[day]
    for product, row in enumerate(data):
        if product == core or not row[0] or not np.isfinite(row[6:9]).all():
            continue
        side = 1 if row[7] > row[8] else -1
        confidence = max(row[7:9])
        prob, expected, risk = engine.old.evidence[day, product, int(side > 0), 0, 0, 3]
        if not np.isfinite([prob, expected, risk]).all():
            continue
        if confidence <= .45 or abs(row[7]-row[8]) < .10 or prob < .55 or expected-.5*risk <= 0:
            continue
        if rule in ("strong", "both") and (confidence < .60 or prob < .60):
            continue
        if rule in ("lower_variance", "both"):
            indices = [core, product]
            cov = engine.cov[day][np.ix_(indices, indices)]
            nominal = engine.vol[day, indices, 1, 5] * data[indices, 4] * [core_side, side]
            if not np.isfinite(cov).all() or not np.isfinite(nominal).all():
                continue
            if nominal @ cov @ nominal >= nominal[0]**2*cov[0,0]:
                continue
        options.append((confidence, -product, side))
    return options


def candidate(engine, day, core, core_side, rule):
    options = eligible_candidates(engine, day, core, core_side, rule)
    if options:
        _, index, side = max(options)
        return -index, side
    return None


def replay(engine, start, core, rule, cache, *, max_sessions=5, first_close_exit=None):
    trace = core.copy()
    n = len(trace)
    active_rows = np.where(core[:,2] > 0)[0]
    events = []
    for k in active_rows:
        c = int(np.flatnonzero(core[k,14:18])[0])
        if k and core[k-1,14+c] == core[k,14+c]:
            continue
        d = start+k
        assert engine.old.calendar[d]
        key = (d,c,int(core[k,14+c]),rule)
        if key not in cache:
            cache[key] = candidate(engine,*key)
        choice = cache[key]
        if choice is None:
            continue
        p, side = choice
        code = int(engine.data[d,p,13])
        mult = engine.data[d,p,4]
        t = k
        while (t < min(k+max_sessions,n) and core[t,14+c] == core[k,14+c]
               and engine.data[start+t,p,0] and int(engine.data[start+t,p,13]) == code):
            trace[t,10+p] = code
            trace[t,14+p] = side
            t += 1
            if t == k+1 and first_close_exit is not None and first_close_exit(d,c,p,side):
                break
        assert t > k
        opens = engine.audit_prices["opening"][d:start+t,code]
        ends = engine.audit_prices["ending"][d:start+t,code]
        gross = side*(ends-opens)*mult
        entry_cost = opens[0]*mult*PROFILE.friction
        exit_cost = ends[-1]*mult*PROFILE.friction
        trace[k:t,0] += gross
        trace[k:t,22+p] += gross
        for index,cost in ((k,entry_cost),(min(t,n-1),exit_cost)):
            trace[index,[0,22+p]] -= cost
            trace[index,[3,26+p]] += cost
        events.append(dict(entry=engine.dates[d],exit=engine.ends[start+t-1],core=engine.products[c],
            product=engine.products[p],side=side,days=t-k,net=gross.sum()-entry_cost-exit_cost))
    trace[:,1] = 500000+trace[:,0].cumsum()
    trace[:,2] = abs(trace[:,14:18]).sum(axis=1)
    assert (trace[:,2]<=2).all()
    np.testing.assert_allclose(trace[:,0].sum()-core[:,0].sum(),sum(x['net'] for x in events),atol=1e-6)
    return trace, events


def main():
    OUT.mkdir(exist_ok=True)
    protocol = dict(rules=RULES, hard_limits="15%, open funding, max two distinct products",
        opportunities="Once at each fixed core entry, never backfill a rejected candidate later in the episode.",
        thresholds="ordinary: finite 5d model, p>=.55, expected-.5*risk>0, 60d confidence>.45 and directional spread>=.10. strong adds existing .60 floors on 60d confidence and 5d p. lower_variance adds strictly lower prior-close 60d spot covariance variance in yuan. both requires both. Rank passing candidates by core model confidence.",
        exits="Exit at next open when core exits, at five open-to-open sessions, or before auxiliary contract roll, whichever first. Resume only at next independent core entry. No threshold search.",
        performance="Original 290 starts, frozen end 20261106, same per-side friction, original funding rules. Prior ordinary dual-product strategy included as distinct comparator.")
    target=OUT/'protocol.json'
    encoded=json.dumps(protocol,indent=2)
    if target.exists() and target.read_text()!=encoded:
        raise ValueError("Protocol differs")
    target.write_text(encoded)
    engine=OpenFundingReplay()
    prior=pd.read_csv(PRIOR/'summary.csv',dtype={'start':str})
    prior=prior[prior.strategy.isin(['one','two'])]
    rows=prior.to_dict('records')
    events=[]; cache={}; errors=[]
    for start,windows in prior[prior.strategy.eq('one')].groupby('start',sort=True):
        i=next(j for j,d in enumerate(engine.dates) if d>=start)
        _,core=engine.run(i,len(engine.dates)-i,'base',PROFILE,trace=True)
        original=pd.read_parquet(PRIOR/start[:4]/f'{start}_one.parquet')
        np.testing.assert_allclose(core[:,[0,1,2,3]],original[['pnl','equity','gross_lots','fees']],atol=1e-6,rtol=0)
        for rule in RULES:
            daily,trades=replay(engine,i,core,rule,cache)
            events.extend(dict(start=start,strategy=rule,**trade) for trade in trades)
            # Independently reconcile gross, charges, quantity and both margin marks.
            all_points=checkpoints(engine,i,daily,PROFILE.friction,PROFILE.margin)
            post=all_points[all_points.phase.isin(['open_post','settle'])]
            daily[:,8]=(500000+post.pnl-post.margin).to_numpy().reshape(-1,2).min(axis=1)
            errors.append(engine.audit(i,daily,PROFILE))
            for w in windows.itertuples():
                count=int(w.days)
                part=engine.prefix(i,daily,count,PROFILE.friction)
                metrics=profit_metrics(part)
                points=all_points if count==len(daily) else checkpoints(engine,i,part,PROFILE.friction,PROFILE.margin)
                _,fund=fund_account(points)
                rows.append(dict(start=start,strategy=rule,profile=w.profile,window=w.window,end=w.end,
                    **metrics,**fund,aux_net=metrics['net_profit']-w.net_profit))
        if start.endswith('0101'): print(start,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(events).to_csv(OUT/'aux_trades.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(starts=prior.start.nunique(),paths=len(errors),
        max_reconciliation_error=max(errors),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))


if __name__=='__main__':
    main()
