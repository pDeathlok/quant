"""R0: accounting attribution and prior-close feasible sets, no policy search."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / 'data/research/index_futures'
OUT = ROOT / 'economics_audit'
PRODUCTS = ('IF', 'IH', 'IC', 'IM')
MULT = np.array([300., 300., 200., 200.])
PROFILES = {'quote_slip1_m15': (.15, .00012536),
            'quote_slip1_m25': (.25, .00012536), 'legacy6_m25': (.25, .0006)}
STRATEGIES = ('fixed_one__control', 'rolling_one__control',
              'rolling_one__shock_cooldown', 'rolling_risk__control')
CONFIGS = np.array([x for x in itertools.product((-1, 0, 1), repeat=4)
                    if sum(abs(i) for i in x) <= 2])


def positions(value: str) -> dict[str, int]:
    return {s.split(':')[0]: int(s.split(':')[1]) for s in value.split(';') if s}


def requirement(n: np.ndarray, q: np.ndarray, stress: np.ndarray,
                margin: float, friction: float) -> tuple[float, float]:
    """Existing sum-margin, adverse-leg stress and 20% reserve; from flat."""
    use = q != 0
    if not np.isfinite(np.r_[n[use], stress[use]]).all():
        return np.nan, np.nan
    nominal = n[use]
    fee = nominal.sum()*friction
    initial = nominal.sum()*margin
    loss = float(nominal @ stress[use])
    stressed = float((nominal*(1-q[use]*stress[use])).sum()*margin)
    return fee+initial, fee+max(initial, (loss+stressed)/.8)


def load_market():
    bars = pd.concat([pd.read_parquet(ROOT/f'{p}_daily.parquet') for p in PRODUCTS])
    bars = bars[bars.trade_date.le('20261106')].copy()
    assert not bars.duplicated(['trade_date', 'ts_code']).any()
    lookup = bars.set_index(['trade_date', 'ts_code'])
    spot = {p: pd.read_parquet(ROOT/f'{p}_spot.parquet').set_index('trade_date')
            for p in PRODUCTS}
    closes = pd.concat({p: d.close for p, d in spot.items()}, axis=1).sort_index()
    returns = closes.pct_change(fill_method=None)
    sigma = returns.rolling(20, min_periods=20).std()
    covariance = returns.rolling(60, min_periods=60).cov()
    contracts = pd.concat([pd.read_parquet(ROOT/f'{p}_contracts.parquet') for p in PRODUCTS])
    expiry = contracts.set_index('ts_code').delist_date.to_dict()
    days = sorted(bars.trade_date.unique())
    previous = dict(zip(days[1:], days[:-1]))
    return bars, lookup, spot, sigma, covariance, expiry, previous


def feasible_sets(bars, sigma, covariance, expiry, previous):
    """Previous-session volume selects contracts; never next-day volume/price."""
    groups = {d: g for d, g in bars.groupby('trade_date')}
    records = []
    for date, signal in previous.items():
        if date < '20220101':
            continue
        n = np.full(4, np.nan)
        codes = ['']*4
        for j, p in enumerate(PRODUCTS):
            b = groups[signal]
            candidates = b[b.ts_code.str.startswith(p) & b.vol.gt(0) & b.close.gt(0)]
            candidates = candidates[candidates.ts_code.map(expiry).fillna('').gt(date)]
            if len(candidates):
                chosen = candidates.sort_values(['vol', 'ts_code'], ascending=[False, True]).iloc[0]
                codes[j] = chosen.ts_code
                n[j] = chosen.close*MULT[j]
        stress = np.maximum(.05, 3*sigma.loc[signal, list(PRODUCTS)].to_numpy())
        cov = covariance.loc[signal].reindex(index=PRODUCTS, columns=PRODUCTS).to_numpy()
        for config_id, q in enumerate(CONFIGS):
            used = q != 0
            exposure = n[used]*q[used]
            sub = cov[np.ix_(used, used)]
            valid = np.isfinite(np.r_[exposure, sub.ravel()]).all()
            two_sigma = 2*np.sqrt(max(0., float(exposure @ sub @ exposure))) if valid else np.nan
            beta = cov[used, 0]/cov[0, 0]
            beta_yuan = float(exposure @ beta) if np.isfinite(beta).all() else np.nan
            for profile, (margin, fee) in PROFILES.items():
                bare, reserve = requirement(n, q, stress, margin, fee)
                records.append(dict(date=date, signal=signal, year=int(date[:4]), profile=profile,
                    config=config_id, lots=int(abs(q).sum()), kind='cash' if not used.any() else
                    'single' if used.sum()==1 else 'opposite' if q.min()<0<q.max() else 'same',
                    positions=';'.join(f'{codes[j]}:{q[j]:+d}' for j in np.flatnonzero(used)),
                    bare_required=bare, reserve_required=reserve, two_sigma=two_sigma,
                    if_beta_yuan=beta_yuan, gross_nominal=float(n[used].sum()),
                    historical_joint_required=max(reserve, two_sigma/.05)
                    if np.isfinite([reserve, two_sigma]).all() else np.nan))
    result = pd.DataFrame(records)
    assert result.signal.lt(result.date).all()
    assert len(CONFIGS)==33
    result.to_parquet(OUT/'feasible_sets.parquet', index=False)
    return result


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(end='20261106', capital=500000, strategies=STRATEGIES, profiles=PROFILES,
        action='Read frozen saved paths only. No new strategy/model/threshold selection.',
        attribution='Contract open-to-next-open PnL = contemporaneous spot-open change + basis residual - ledger costs; actual contracts at rolls. Residual includes opening asynchrony, dividend effects, risk premia and noise, not pure carry.',
        feasibility='33 integer configurations; previous-session highest-volume non-expiring contract. Previous-close prices, spot20d sigma, spot60d covariance, existing max(5%,3sigma) leg stress and20%reserve. Original2sigma<=5%equity shown separately, not a newly fitted risk limit. Diagnostic contract route may differ from baseline; no signal/calendar gating.',
        equity='Each baseline path actual prior-close equity reconstructed by removing next-open gap from prior row ending equity; initial new account500000. Hypothetical liquidation friction deducted before testing from-flat configurations. No changed account paths.',
        caveats='Sum margin; adverse legs simultaneous stress is conservative scenario, not joint probability. Spot covariance omits basis risk. No intraday fill/limit-lock assurance. Daily rows and overlapping starts not independent. Historical research only, no freshOOT.')
    encoded = json.dumps(protocol, ensure_ascii=False, indent=2)
    target = OUT/'protocol.json'
    if target.exists() and target.read_text()!=encoded:
        raise RuntimeError('Frozen R0 protocol changed')
    target.write_text(encoded)
    bars, market, spot, sigma, cov, expiry, previous = load_market()
    feasible = feasible_sets(bars, sigma, cov, expiry, previous)
    kinds = ('single', 'same', 'opposite')
    gates = ('bare', 'reserve', 'joint')
    sets = {(d, p): {kind: g.loc[g.kind.eq(kind),
            ['bare_required','reserve_required','historical_joint_required']].to_numpy()
            for kind in kinds} for (d,p),g in feasible.groupby(['date','profile'])}
    opens = market.open.to_dict()
    closes = market.close.to_dict()
    spot_opens = {p: s.open.to_dict() for p,s in spot.items()}
    # Cache the immutable attribution for a contract and open-to-open interval.
    interval_cache = {}
    def interval(date, end, code):
        key = (date, end, code)
        if key not in interval_cache:
            j = PRODUCTS.index(code[:2]); mult = MULT[j]
            f0 = opens[date,code]; f1 = opens[end,code]
            s0 = spot_opens[code[:2]][date]; s1 = spot_opens[code[:2]][end]
            assert np.isfinite([f0, f1, s0, s1]).all()
            interval_cache[key] = (mult*(f1-f0), mult*(s1-s0), mult*f0, mult*f1)
        return interval_cache[key]
    paths=[]; annual=[]; resets=[]; account_states=[]; legs=[]; hashes=[]
    max_error=0.; fee_error=0.
    for year in range(2022, 2027):
        for path in sorted((ROOT/f'volatility_exits/{year}/ledgers').glob('*.parquet')):
            start, rest = path.stem.split('_', 1)
            match = [(s, p) for s in STRATEGIES for p in PROFILES if rest==f'{s}_{p}']
            if not match: continue
            strategy, profile = match[0]; _, friction = PROFILES[profile]
            frame = pd.read_parquet(path)
            meta = dict(start=start, strategy=strategy, profile=profile)
            hashes.append(dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            prior={}; prior_equity=500000.; daily=[]
            for k, row in enumerate(frame.itertuples(index=False)):
                current = positions(row.positions)
                gross=direction=0.; cost=0.
                for code, q in prior.items():
                    if current.get(code)!=q:
                        cost += abs(q)*opens[row.entry_date,code]*MULT[PRODUCTS.index(code[:2])]*friction
                for code, q in current.items():
                    g, s, n0, n1 = interval(row.entry_date,row.exit_date,code)
                    gross+=q*g; direction+=q*s
                    if prior.get(code)!=q: cost+=abs(q)*n0*friction
                    if k==len(frame)-1: cost+=abs(q)*n1*friction
                    if start.endswith('0101'):
                        legs.append(dict(**meta,date=row.exit_date,product=code[:2],side=q,
                            gross=q*g,direction=q*s,basis=q*(g-s)))
                err=abs(gross-row.fees-row.pnl); fe=abs(cost-row.fees)
                max_error=max(max_error,err); fee_error=max(fee_error,fe)
                assert err<1e-6 and fe<1e-6, (path,row.entry_date,err,fe)
                daily.append(dict(date=row.exit_date, year=int(row.exit_date[:4]), direction=direction,
                                  basis=gross-direction, fees=row.fees, net=row.pnl))
                if strategy=='rolling_one__control':
                    signal=previous[row.entry_date]
                    equity=prior_equity; liquidation=0.
                    for code,q in prior.items():
                        mult=MULT[PRODUCTS.index(code[:2])]
                        close=closes[signal,code]
                        equity-=q*mult*(opens[row.entry_date,code]-close)
                        liquidation+=abs(q)*close*mult*friction
                    available=equity-liquidation
                    f=sets[row.entry_date,profile]
                    state=dict(**meta,date=row.entry_date,year=int(row.entry_date[:4]),
                               signal_equity=equity,liquidation_equity=available)
                    for kind in kinds:
                        counts=(f[kind]<=available).sum(axis=0)
                        for gate,count in zip(gates,counts):
                            state[f'{kind}_{gate}']=int(count)
                    account_states.append(state)
                prior=current; prior_equity=row.equity
            d=pd.DataFrame(daily)
            paths.append(dict(**meta,**d[['direction','basis','fees','net']].sum().to_dict(),
                              end_equity=frame.equity.iloc[-1]))
            if start.endswith('0101'):
                for y,g in d.groupby('year'):
                    annual.append(dict(**meta,year=y,**g[['direction','basis','fees','net']].sum().to_dict()))
                count=int(d.year.eq(year).sum())
                totals=d.iloc[:count][['direction','basis','fees','net']].sum().to_dict()
                if count<len(frame):
                    last=frame.iloc[count-1]
                    terminal=sum(abs(q)*opens[last.exit_date,code]*MULT[PRODUCTS.index(code[:2])]*friction
                                 for code,q in positions(last.positions).items())
                    totals['fees']+=terminal;totals['net']-=terminal
                resets.append(dict(**meta,year=year,**totals))
        print('audited',year,'paths',len(paths),flush=True)
    pd.DataFrame(paths).to_csv(OUT/'path_attribution.csv',index=False)
    pd.DataFrame(annual).to_csv(OUT/'continuous_annual_attribution.csv',index=False)
    pd.DataFrame(resets).to_csv(OUT/'reset_annual_attribution.csv',index=False)
    pd.DataFrame(legs).to_parquet(OUT/'annual_account_leg_attribution.parquet',index=False)
    states=pd.DataFrame(account_states)
    states.to_parquet(OUT/'baseline_feasible_states.parquet',index=False)
    # Date-balanced across overlapping account starts, then summarize by year.
    flags=states.copy()
    cols=[c for c in flags if c.endswith(('_bare','_reserve','_joint'))]
    flags[cols]=flags[cols].gt(0)
    balanced=flags.groupby(['profile','year','date'])[cols].mean()
    balanced.groupby(['profile','year']).mean().to_csv(OUT/'actual_equity_feasible_rates.csv')
    f=feasible[feasible.lots.gt(0)].copy()
    for gate,column in [('bare','bare_required'),('reserve','reserve_required'),('joint','historical_joint_required')]:
        f[gate]=f[column].le(500000)
    f.groupby(['profile','year','kind'])[['bare','reserve','joint']].mean().to_csv(OUT/'flat_500k_configuration_rates.csv')
    single=feasible[feasible.kind.eq('single')&feasible.gross_nominal.notna()].copy()
    single['product']=single.positions.str[:2]
    single.groupby(['profile','year','product']).agg(median_nominal=('gross_nominal','median'),
        median_reserve=('reserve_required','median'),median_2sigma=('two_sigma','median'),
        p90_reserve=('reserve_required',lambda x:x.quantile(.9))).to_csv(OUT/'single_lot_scale.csv')
    checks=dict(paths=len(paths),daily_decomposition_max_error=max_error,fee_reconstruction_max_error=fee_error,
                states=len(states),configurations=len(CONFIGS),feasible_rows=len(feasible),
                no_new_backtest=True,signal_before_execution=bool(feasible.signal.lt(feasible.date).all()))
    original=pd.read_csv(ROOT/'volatility_exits/summary.csv',dtype={'start':str})
    parity={}
    for name,records,window in [('reset',resets,'single_year'),('continuous',paths,'to_latest')]:
        source=pd.DataFrame(records)
        merged=source.merge(original[original.window.eq(window)],
                            on=['start','strategy','profile'],validate='one_to_one')
        error=float((merged.net-merged.total_return*500000).abs().max())
        assert len(merged)==len(source) and error<1e-6
        parity[f'{name}_summary_matches']=len(merged)
        parity[f'{name}_summary_max_error']=error
    (OUT/'summary_parity.json').write_text(json.dumps(parity,indent=2))
    dividend=ROOT.parents[1]/'raw/dividend.parquet'
    div=pd.read_parquet(dividend)
    (OUT/'dividend_coverage.json').write_text(json.dumps(dict(rows=len(div),columns=list(div.columns),
        cash_amount_available=False,announcement_time_available=False,
        usable_for_point_in_time_index_dividend=False,
        sha256=hashlib.sha256(dividend.read_bytes()).hexdigest()),indent=2))
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    hashes.extend(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                  for product in PRODUCTS for p in (ROOT/f'{product}_daily.parquet',ROOT/f'{product}_spot.parquet',ROOT/f'{product}_contracts.parquet'))
    hashes.append(dict(path=__file__,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    (OUT/'input_hashes.json').write_text(json.dumps(hashes,indent=2))
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    run()
