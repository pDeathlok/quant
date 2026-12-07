"""Execution-only paired limits, with fixed distances and one-session fallback."""
from math import ceil, floor

import numpy as np

from evaluate_index_futures_execution_timing import FEE, SOURCE, TICK, experiment

OUT = SOURCE.parent / 'limit_order_followup_15'
# Three tick penetration is a conservative fill sensitivity at the same order price.
RULES = ('open','entry_cancel','entry_next','exit_next',
         'entry_cancel_strict','entry_next_strict','exit_next_strict',
         'both_next','both_next_strict','exit_fallback_only','third_session_exit')


def passive_fill(bar, order_side, penetration):
    raw_ticks = bar.open * (1 - order_side * .001) / TICK
    ticks = floor(raw_ticks + 1e-9) if order_side == 1 else ceil(raw_ticks - 1e-9)
    extreme = bar.low if order_side == 1 else bar.high
    through = order_side*(round(ticks*TICK, 1)-extreme) >= penetration*TICK - 1e-8
    assert 0 < bar.low <= bar.open <= bar.high and bar.vol > 0
    return round(ticks*TICK, 1) if through else None


def limit_overlay(engine, bars, a, codes, side, mult, can_extend, result):
    n = len(engine.dates)
    b = a + len(codes)
    first_code = engine.codes[codes[0]]
    first = bars[first_code,engine.dates[a]]
    notes = ['open']
    for j, rule in enumerate(RULES[1:],1):
        penetration = 3 if rule.endswith('_strict') else 1
        path = result[j]
        if rule=='third_session_exit':
            note = 'original_exit'
            if len(codes)==3 and len(set(codes))==1:
                # On the third morning the auxiliary is live and the deadline is known.
                bar = bars[first_code,engine.dates[a+2]]
                fill = passive_fill(bar,-side,penetration)
                if fill is not None:
                    end = engine.audit_prices['ending'][b-1,codes[-1]]
                    path[2] += mult*((fill-end)*side-fill*FEE)
                    path[min(b,n-1)-a] += mult*end*FEE
                    note = 'limit_fill'
            notes.append(note)
            continue
        if rule.startswith('both_next'):
            suffix = '_strict' if rule.endswith('_strict') else ''
            entry = RULES.index('entry_next'+suffix)
            exit_ = RULES.index('exit_next'+suffix)
            result[j] = result[entry]
            if notes[entry]!='no_entry':
                # The entry date changes while the planned exit date stays fixed.
                result[j] += result[exit_] - result[0]
            notes.append(notes[entry]+'/'+(notes[exit_] if notes[entry]!='no_entry' else 'no_position'))
            continue
        if rule.startswith('entry'):
            fill = passive_fill(first, side, penetration)
            if fill is not None:
                path[0] += (first.open-fill)*mult*(side+FEE)
                note = 'limit_fill'
            elif rule.startswith('entry_next') and len(codes)>1 and codes[1]==codes[0]:
                # On the following morning the original position must still be wanted.
                next_open = bars[first_code,engine.dates[a+1]].open
                path[0] = 0.
                path[1] -= next_open*mult*FEE
                note = 'next_open'
            else:
                path[:] = 0.
                note = 'no_entry'
        elif can_extend:
            exit_bar = bars[engine.codes[codes[-1]],engine.dates[b]]
            fill = None if rule=='exit_fallback_only' else passive_fill(exit_bar, -side, penetration)
            note = 'limit_fill' if fill is not None else 'next_open'
            if fill is None:
                fill = engine.audit_prices['ending'][b,codes[-1]]
            assert np.isfinite(fill) and fill>0
            # Remove original opening liquidation fee, book incremental interval,
            # then pay the new exit fee at the actual execution.
            day = b-a
            path[day] += mult*((fill-exit_bar.open)*side + exit_bar.open*FEE)
            fee_row = day if note=='limit_fill' else min(b+1,n-1)-a
            path[fee_row] -= mult*fill*FEE
        else:
            note = 'priority_exit'
        notes.append(note)
    return notes


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    experiment(rules=RULES,output=OUT,limit_overlay=limit_overlay,
               combo_rules=('open','exit_next','exit_next_strict'),aux_only=('third_session_exit',))
