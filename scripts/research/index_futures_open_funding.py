"""Separate trading PnL from external funding; no transfer enters returns."""
from __future__ import annotations

import numpy as np
import pandas as pd

from index_futures_volatility import VolatilityReplay

BASE = 500_000.


class OpenFundingReplay(VolatilityReplay):
    def __init__(self, overlay: str = 'control', base=None, inputs=None):
        super().__init__(overlay, base, inputs)
        fn = self.lib.open_funding_replay
        fn.argtypes = self.native_volfn.argtypes
        fn.restype = self.native_volfn.restype
        self.native_volfn = fn


def checkpoints(engine: VolatilityReplay, start: int, daily: np.ndarray,
                fee: float, margin: float) -> pd.DataFrame:
    """Open before orders, after orders, settlement, final liquidation.

    A ledger row ends at NEXT open. Remove the synthetic final fee before
    computing that row's actual opening/settlement balance.
    """
    n = len(daily)
    if n == 0 or not np.isfinite(daily[:, :4]).all():
        raise ValueError('Empty or invalid trading ledger')
    q = daily[:, 14:18]
    codes = daily[:, 10:14].astype(int)
    mult = np.array([200. if p in ('IC', 'IM') else 300. for p in engine.products])
    ix = np.arange(start, start+n)[:, None]
    opening = engine.audit_prices['opening'][ix, np.maximum(codes, 0)]*mult
    settled = engine.audit_prices['settle'][ix, np.maximum(codes, 0)]*mult
    ending = engine.audit_prices['ending'][ix, np.maximum(codes, 0)]*mult
    previous_q = np.vstack([np.zeros((1, 4)), q[:-1]])
    previous_codes = np.vstack([np.full((1, 4), -1), codes[:-1]])
    previous_open = engine.audit_prices['opening'][ix, np.maximum(previous_codes, 0)]*mult
    before_margin = np.where(previous_q != 0, abs(previous_q)*previous_open*margin, 0).sum(axis=1)
    open_margin = np.where(q != 0, abs(q)*opening*margin, 0).sum(axis=1)
    settle_margin = np.where(q != 0, abs(q)*settled*margin, 0).sum(axis=1)
    settlement_pnl = np.where(q != 0, q*(settled-opening), 0).sum(axis=1)
    terminal_fee = float(np.where(q[-1] != 0, abs(q[-1])*ending[-1]*fee, 0).sum())
    opening_cost = daily[:, 3].copy()
    opening_cost[-1] -= terminal_fee
    prior_pnl = np.r_[0., np.cumsum(daily[:, 0])[:-1]]
    values = np.column_stack([before_margin, open_margin, settle_margin, settlement_pnl])
    if not np.isfinite(values).all():
        raise ValueError('Missing held-contract prices')
    records = []
    for k in range(n):
        date = engine.dates[start+k]
        # Only after current orders are known can prior released cash be removed.
        records.extend([
            (date, 'open_pre', prior_pnl[k], before_margin[k], False, False),
            (date, 'open_post', prior_pnl[k]-opening_cost[k], open_margin[k], True, False),
            (date, 'settle', prior_pnl[k]-opening_cost[k]+settlement_pnl[k], settle_margin[k], False, True),
        ])
    final_margin=float(np.where(q[-1]!=0, abs(q[-1])*ending[-1]*margin, 0).sum())
    records.append((engine.ends[start+n-1], 'terminal_pre', float(daily[:,0].sum()+terminal_fee), final_margin, False, False))
    records.append((engine.ends[start+n-1], 'terminal', float(daily[:, 0].sum()), 0., True, False))
    return pd.DataFrame(records, columns=['date', 'phase', 'pnl', 'margin', 'release', 'schedule_release'])


def fund_account(points: pd.DataFrame, *, withdraw: bool = True,
                 initial: float = BASE) -> tuple[pd.DataFrame, dict]:
    """Just-in-time deposits, release limited by the PREVIOUS settlement.

    The terminal checkpoint only releases previously authorized cash. Newly
    releasable terminal cash is reported separately; no invented future date.
    """
    if initial <= 0 or points.empty or not points.date.is_monotonic_increasing:
        raise ValueError('Invalid initial funding or checkpoint order')
    if not np.isfinite(points[['pnl', 'margin']]).all().all() or points.margin.lt(0).any():
        raise ValueError('Invalid cash or margin')
    incoming = outgoing = pending = 0.
    records = []
    for row in points.itertuples(index=False):
        extra = incoming-outgoing
        withdrawal = 0.
        if row.release:
            if withdraw:
                withdrawal = max(0., min(pending, extra, initial+row.pnl+extra-row.margin))
            pending = 0.
        outgoing += withdrawal
        deposit = max(0., row.margin-(initial+row.pnl+incoming-outgoing))
        incoming += deposit
        extra = max(0., incoming-outgoing)
        equity = initial+row.pnl+incoming-outgoing
        assert equity >= row.margin-1e-6
        if row.schedule_release:
            pending = max(0., min(extra, equity-row.margin))
        records.append(dict(date=row.date, phase=row.phase, pnl=row.pnl, margin=row.margin,
                            deposit=deposit, withdrawal=withdrawal, cumulative_in=incoming,
                            cumulative_out=outgoing, extra=extra, equity=equity))
    flows = pd.DataFrame(records)
    np.testing.assert_allclose(flows.equity, initial+flows.pnl+flows.cumulative_in-flows.cumulative_out, atol=1e-7)
    end_daily = flows.groupby('date', sort=False).last()
    daily_peak = flows.groupby('date', sort=False).extra.max()
    deposit_dates = flows.loc[flows.deposit.gt(1e-6), 'date']
    dates = pd.to_datetime(end_daily.index, format='%Y%m%d')
    gaps = np.r_[np.diff(dates.values).astype('timedelta64[D]').astype(float), 0.]
    capital_days = float(end_daily.extra.to_numpy() @ gaps)
    duration = max(1, (dates[-1]-dates[0]).days)
    # Episodes from actual checkpoint transitions, not simply end-of-day marks.
    episodes = []
    active = None
    for row in flows.itertuples(index=False):
        if row.extra > 1e-6 and active is None:
            active = row.date
        if row.extra <= 1e-6 and active is not None:
            episodes.append((active, row.date, False)); active = None
    if active is not None:
        episodes.append((active, flows.date.iloc[-1], True))
    calendar_spans = [(pd.Timestamp(e)-pd.Timestamp(s)).days for s,e,_ in episodes]
    trading_spans = [int(((end_daily.index >= s)&(end_daily.index <= e)).sum()) for s,e,_ in episodes]
    first_date = deposit_dates.iloc[0] if len(deposit_dates) else ''
    summary = dict(peak_extra=float(flows.extra.max()), peak_net_contributed=initial+float(flows.extra.max()),
        cumulative_in=incoming, cumulative_out=outgoing, final_unreturned=max(0., incoming-outgoing),
        final_releasable=min(max(0., incoming-outgoing), max(0., flows.equity.iloc[-1]-flows.margin.iloc[-1])),
        first_deposit_date=first_date,
        first_deposit_amount=float(flows.loc[flows.date.eq(first_date), 'deposit'].sum()) if first_date else 0.,
        deposit_days=int(deposit_dates.nunique()), occupied_days=int(daily_peak.gt(1e-6).sum()),
        occupied_ratio=float(daily_peak.gt(1e-6).mean()),
        longest_calendar_span=max(calendar_spans, default=0), longest_trading_span=max(trading_spans, default=0),
        open_episodes=sum(c for _,_,c in episodes), capital_days=capital_days,
        time_weighted_extra=capital_days/duration)
    return flows, summary


def profit_metrics(daily: np.ndarray) -> dict:
    pnl = daily[:, 0]
    cumulative = np.r_[0., np.cumsum(pnl)]
    drawdown = float(np.max(np.maximum.accumulate(cumulative)-cumulative))
    return dict(net_profit=float(pnl.sum()), base_return=float(pnl.sum()/BASE),
                drawdown_yuan=drawdown, base_drawdown=drawdown/BASE,
                fees=float(daily[:, 3].sum()), two_lot_days=int((daily[:, 2]==2).sum()),
                flat_ratio=float((daily[:, 2]==0).mean()), days=len(daily))
