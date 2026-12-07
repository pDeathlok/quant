"""Paired execution overlays on frozen quarterly positions and three-day auxiliary signals."""
from functools import lru_cache

import numpy as np
import pandas as pd

from evaluate_index_futures_quarterly_second import OUT as SOURCE, POLICIES, PROFILE
from evaluate_index_futures_cautious_second import replay
from index_futures_open_funding import BASE, OpenFundingReplay

OUT = SOURCE.parent / 'execution_timing_15'
FEE = PROFILE.friction
TICK = 0.2
RULES = ('open', 'retest', 'gap_band', 'no_chase', 'avoid_adverse', 'pullback_10bp',
         'close_proxy', 'confirm_next_open', 'exit_close_proxy', 'hold_one', 'hold_favorable')


def experiment(*, rules=RULES, output=OUT, limit_overlay=None, combo_rules=('open','hold_favorable'),
               aux_only=()):
    engine = OpenFundingReplay()
    n = len(engine.dates)
    decisions = pd.read_csv(SOURCE/'decisions.csv', dtype={'start':str,'execution':str})
    bars = {}
    for product in engine.products:
        frame = pd.read_parquet(SOURCE.parent/f'{product}_daily.parquet')
        for r in frame.itertuples():
            bars[r.ts_code,r.trade_date] = r
    price = engine.audit_prices
    stats, annual, events = [], [], {}
    selected = {}
    year_marks = np.array([int(z[:4]) for z in engine.ends])
    windows = []

    @lru_cache(None)
    def paths(a, codes, p, side, can_extend):
        b = a+len(codes)
        idx = np.arange(a,b)
        mult = engine.data[a,p,4]
        opens = price['opening'][idx,codes]
        ends = price['ending'][idx,codes]
        assert np.isfinite(opens+ends).all()
        # One extra interval for a delayed exit, and one row for its closing fee.
        original = np.zeros(min(n-a,len(codes)+2))
        original[:b-a] = (ends-opens)*side*mult
        original[0] -= opens[0]*mult*FEE
        for j in range(1,len(codes)):
            if codes[j]!=codes[j-1]:
                original[j] -= (opens[j]+ends[j-1])*mult*FEE
        fee_day = min(b,n-1)-a
        original[fee_day] -= ends[-1]*mult*FEE
        result = np.tile(original,(len(rules),1))
        first = bars[engine.codes[codes[0]],engine.dates[a]]
        signal_close = engine.replay.closes[engine.replay.groups[a][0].trade_date,engine.codes[codes[0]]]
        assert first.open==opens[0] and signal_close>0 and first.vol>0
        gap = side*(first.open/signal_close-1)
        if limit_overlay is not None:
            notes = limit_overlay(engine, bars, a, codes, side, mult, can_extend, result)
            return result, notes, gap
        status = []
        for k,rule in enumerate(rules):
            fill = first.open
            note = 'baseline'
            if rule in ('retest','gap_band','no_chase','avoid_adverse','pullback_10bp'):
                allowed = {'gap_band':abs(gap)<=.005, 'no_chase':gap<=.005,
                           'avoid_adverse':gap>=-.005}.get(rule,True)
                raw = first.open*(1-side*.001) if rule=='pullback_10bp' else first.open
                ticks = np.floor(raw/TICK+1e-9) if side==1 else np.ceil(raw/TICK-1e-9)
                target = round(ticks*TICK,1)
                through = first.low<=round(target-TICK,1) if side==1 else first.high>=round(target+TICK,1)
                fill = target if allowed and through else None
                note = 'filled' if fill is not None else ('gap_skip' if not allowed else 'untouched')
            elif rule=='close_proxy':
                fill, note = first.close, 'close_proxy'
            elif rule=='confirm_next_open':
                if len(codes)>1 and codes[0]==codes[1] and side*(first.close-first.open)>0:
                    fill, note = opens[1], 'confirmed'
                    result[k,0] = 0.
                    result[k,1] -= fill*mult*FEE
                else:
                    fill, note = None, 'skipped'
            elif rule in ('hold_one','hold_favorable','exit_close_proxy') and can_extend:
                last = bars[engine.codes[codes[-1]],engine.dates[b-1]]
                if rule!='hold_favorable' or side*(last.close-last.open)>0:
                    next_bar = bars[engine.codes[codes[-1]],engine.dates[b]]
                    assert next_bar.open==ends[-1]
                    close = next_bar.close if rule=='exit_close_proxy' else price['ending'][b,codes[-1]]
                    assert np.isfinite(close) and close>0
                    result[k,fee_day] += ends[-1]*mult*FEE+(close-ends[-1])*side*mult
                    new_fee_day = b if rule=='exit_close_proxy' else min(b+1,n-1)
                    result[k,new_fee_day-a] -= close*mult*FEE
                    note = 'extended'
            if fill is None:
                result[k] = 0.
            elif rule!='confirm_next_open':
                result[k,0] += mult*(first.open-fill)*(side+FEE)
            status.append(note)
        return result,status,gap

    for start,g in decisions.groupby('start'):
        g=g.sort_values('execution')
        i=engine.index[g.execution.iloc[0]]
        schedule=np.zeros(n,np.int32)
        for r in g.itertuples():
            schedule[engine.index[r.execution]:]=POLICIES.index(r.selected)
        _,core=engine.run(i,n-i,'base',PROFILE,trace=True,schedule=schedule)
        combo,_=replay(engine,i,core,'strong',selected,max_sessions=3)
        for leg in ('core','aux','combo_core_exit'):
            source=combo if leg=='aux' else core
            q=combo[:,14:18]-core[:,14:18] if leg=='aux' else core[:,14:18]
            assert (abs(q).sum(axis=1)<=1).all()
            ledger = np.zeros((len(rules),n-i))
            changes = np.flatnonzero(np.any(q!=np.vstack([np.zeros(4),q[:-1]]),axis=1))
            for k,z in zip(changes,np.r_[changes[1:],len(q)]):
                active = np.flatnonzero(q[k])
                if not len(active):
                    continue
                p=int(active[0]); side=int(q[k,p]); a,b=i+k,i+z
                codes=tuple(source[k:z,10+p].astype(int))
                # Exit extensions yield immediately to a new signal, route switch or core exit.
                can=b<n and not q[z].any() and engine.data[b,p,0] and engine.data[b,p,13]==codes[-1]
                if leg=='aux' and can:
                    can=np.array_equal(core[z,14:18],core[k,14:18]) and len(codes)==3
                sub,notes,gap=paths(a,codes,p,side,bool(can))
                ledger[:,k:k+sub.shape[1]]+=sub
                key=(leg,a,b,p,side,codes,bool(can))
                if leg!='combo_core_exit' and key not in events:
                    events[key]=[dict(leg=leg,continuous_2022=start=='20220101',entry=engine.dates[a],exit=engine.ends[b-1],
                        product=engine.products[p],side=side,rule=rule,status=notes[j],
                        signed_gap=gap,net=sub[j].sum(),base=sub[0].sum(),extendable=bool(can))
                        for j,rule in enumerate(rules) if leg=='aux' or rule not in aux_only]
            base_leg=combo[:,0]-core[:,0] if leg=='aux' else core[:,0]
            np.testing.assert_allclose(ledger[0],base_leg,atol=1e-6,rtol=0)
            if leg=='aux':
                ledger+=core[:,0]
            if leg=='combo_core_exit':
                ledger+=combo[:,0]-core[:,0]
            def summary(vec):
                path=np.r_[0.,vec.cumsum()]
                return vec.sum(),(np.maximum.accumulate(path)-path).max()
            for j,rule in enumerate(rules):
                if rule in aux_only and leg!='aux':
                    continue
                if leg=='combo_core_exit' and rule not in combo_rules:
                    continue
                profit,dd=summary(ledger[j])
                stats.append(dict(start=start,leg=leg,rule=rule,net=profit,dd=dd))
                for days in (122,244):
                    if ledger.shape[1]>=days:
                        net,wdd=summary(ledger[j,:days])
                        windows.append(dict(start=start,leg=leg,rule=rule,days=days,net=net,dd=wdd))
                if start=='20220101':
                    for y in np.unique(year_marks[i:]):
                        net,ydd=summary(ledger[j,year_marks[i:]==y])
                        annual.append(dict(year=y,leg=leg,rule=rule,net=net,dd=ydd))
    for name,rows in [('accounts',stats),('annual',annual),('windows',windows),
                      ('events',[r for case in events.values() for r in case])]:
        pd.DataFrame(rows).to_csv(output/f'{name}.csv',index=False)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    experiment()
