"""Predeclared distinct-product, hedge and relative-carry strategy comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
from index_futures_portfolio import PortfolioReplay,FAMILIES
from evaluate_index_futures_two_lots import PROFILES,OUT as BASELINE
from evaluate_index_futures_regime import REFERENCE,DATE_TYPES,past_windows,equity_scores,gated_select,start_specs,annual_stats
from backtest_index_futures import metrics
from compare_index_futures_adaptation import stability
from evaluate_index_futures_trade_wins import trade_stats

OUT=BASELINE.parent/"distinct_product_portfolio"
MAIN=("quote_slip1_m15","quote_slip1_m25","legacy6_m25")
NEW=FAMILIES[4:]+("rolling_portfolio",)


def register():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(capital=500000,total_lots=2,per_product_lots=1,products=["IF","IH","IC","IM"],
        controls="Original fixed/rolling QVIX max1; same-quote controls from two_lot_capacity, also original6bps/25%. No change to live preview.",
        families={
            "diversified":"Original top qualified candidate per available slot. May fill second distinct-product slot on global entry day while first is held, never add same product. Independent original mean5 and20/10/5 exits.",
            "risk_budget":"Same as diversified; a second position requires2*past60day portfolio daily cash sigma<=5%current equity. Failure leaves single original position.",
            "hedged":"Original highest qualified one-lot core; optional one-lot opposite side in another product with lowest past60day portfolio cash variance, strictly lower than core variance and2sigma<=5%equity. Pair exits with core mean5/state rule. No feasible hedge means original one-lot core.",
            "relative_carry":"Atomic two different products, long vs short. Long20day spot momentum>=short. Annualized basis-implied20-session carry cash minus two-way execution friction>0; rank by expected carry/cash sigma. Combined past60day variance<=larger single-leg variance;2sigma<=5%equity. Exit whole pair at20sessions or current annualized carry<=0. No forecast of guaranteed basis convergence or dividend adjustment.",
            "rolling_portfolio":"Quarterly choose among original4 one-lot policies and4 new complete families using only matured historical windows, exact current equity; no hindsight best family."},
        portfolio_risk="Sum stressed adverse losses across legs, plus15/25%stressed margin and20%equity reserve. No correlation discount in solvency buffer. All surviving positions close if buffer fails. No new entry on any exit day. Independent strategy can add another product only while no exit is due. No same-product calendar spreads, ETFs, loans or topups.",
        execution="Actual contracts, daily next-open fills, both roll legs charged; independent leg PnL+account cash audit. Both directions permitted. Limits/leg fill delay not modeled; next-open simultaneous hedge fill is an assumption.",
        fees="Latest IF quote .00002536 extended to other3 products as unconfirmed assumption;1bp per-side slippage main,2bp annual sensitivity. Original6bps all-in retained. Constant fees applied counterfactually to old history. No intraday roundtrips, no expiry, no guaranteed fees from history.",
        margin="Main: sum both legs' margins. Annual-only additional max(long margin,short margin) conditional scenario; not confirmed for user's account. Stress25% is constant not sudden change.",
        causality="Covariance from60past spot daily returns through prior signal close; missing pair covariance blocks pair. Reuse frozen3/6bp quarterly direction/entry/exit models. Fixed global5-session calendar. No parameter grid search.",
        selection="Previous36months completed monthly-start122/244session windows,12m recency. Existing positive median/coverage/funding/drawdown eligibility and score advantage>=.005. Additional switch estimate covers closing all current legs+two largest currently listed product notionals; require edge>=max(.005equity,3cost). Full path replays each decision prefix, terminal hypothetical close fee removed before sizing next quarter.",
        evaluation="2022-2026 same58monthly+20Januaryshift starts; annual reset, each annual start to20261106,continuous yearly,122/244equal windows. Compare paired with original rolling baseline and fixed baseline. Report drawdown,Sharpe,P10,worst start,flat time,trade leg PnL,actual two-product/hedge days.",
        acceptance="To recommend upgrade: both2025/2026 independent-year return>=rolling max1 and drawdown<=baseline under primary15% and25%;122/244monthly median return andP10>=baseline, worst drawdown<=baseline. Report every failure; no guarantee any candidate qualifies.2bp sensitivity can veto fragile improvement.",
        caveats="Exploratory reused historical sample, not freshOOT. Overlapping windows not independent. Cross-index relative carry is style/basis speculation with dividends and financing, not risk-free arbitrage. Equal lots not beta neutrality.")
    content=json.dumps(protocol,ensure_ascii=False,indent=2)
    path=OUT/"protocol.json"
    if path.exists() and path.read_text()!=content:raise RuntimeError("Protocol already frozen")
    path.write_text(content)
    hashes=json.loads((BASELINE/"input_hashes.json").read_text())
    for product in ("IF","IH","IC","IM"):
        path=OUT.parent/f"{product}_spot.parquet"
        hashes.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (OUT/"input_hashes.json").write_text(json.dumps(hashes,indent=2))


class Selector:
    def __init__(self,replay):
        self.replay=replay;self.audit=[]
        ref=pd.read_csv(REFERENCE,dtype=DATE_TYPES)
        self.reference=ref[ref.fee.eq(.0003)&ref.margin.eq(.15)&ref.variant.eq("mean5")&ref.policy.eq("base")]

    @lru_cache(maxsize=None)
    def template(self,cutoff):return past_windows(self.reference,cutoff)

    @lru_cache(maxsize=4096)
    def score(self,cutoff,profile_name,capital,margin_mode):
        profile=PROFILES[profile_name]
        template=self.template(cutoff)
        windows=pd.DataFrame([self.replay.run(r.start,r.horizon,family,profile,capital,margin_mode=margin_mode)[0]
            for family in FAMILIES for r in template.itertuples(index=False)])
        assert windows.end.max()<=cutoff
        vid=hashlib.sha256(json.dumps([cutoff,profile_name,float(capital).hex(),margin_mode]).encode()).hexdigest()[:20]
        scores={family:equity_scores(windows[windows.policy.eq(family)],cutoff,capital) for family in FAMILIES}
        for family,value in scores.items():
            self.audit.append(dict(validation_id=vid,cutoff=cutoff,profile=profile_name,margin_mode=margin_mode,
                validation_capital=capital,policy=family,**value))
        return scores,vid

    def choose(self,cutoff,name,equity,current,*,initial=False,rows=None,positions=None,margin_mode=0):
        scores,vid=self.score(cutoff,name,float(equity),margin_mode)
        p=PROFILES[name]
        chosen,reason,detail=gated_select(scores,current,False,initial=initial,rows=rows,positions=positions,
            equity=equity,fee=p.friction,margin=p.margin,max_lots=2)
        if not initial and chosen!=current:
            conservative=(sum(abs(q)*n for q,n in positions.values())
                +sum(sorted((r.entry_open*r.multiplier for r in rows),reverse=True)[:2]))*p.friction
            required=max(.005*equity,3*conservative)
            detail.update(estimated_switch_cost=conservative,required_edge=required)
            if detail["historical_quarter_edge"]<required:
                chosen,reason=current,"insufficient_portfolio_switch_edge"
        return chosen,dict(validation_id=vid,reason=reason,**detail)


def adaptive(replay,selector,index,profile_name,margin_mode=0):
    groups=replay.replay.groups;p=PROFILES[profile_name]
    current,detail=selector.choose(groups[index][0].trade_date,profile_name,500000.,"base",initial=True,
        rows=groups[index],positions={},margin_mode=margin_mode)
    schedule=np.full(len(replay.dates),FAMILIES.index(current),dtype=np.int32)
    decisions=[dict(date=replay.dates[index],cutoff=groups[index][0].trade_date,equity=500000.,stage="startup",selected=current,**detail)]
    quarter=groups[index][0].quarter
    for j in range(index+1,len(groups)):
        if groups[j][0].quarter==quarter:continue
        quarter=groups[j][0].quarter
        _,prefix=replay.run(index,j-index,"base",p,trace=True,schedule=schedule,margin_mode=margin_mode)
        positions=replay.positions(index,prefix)
        # Prefix replay hypothetically closed its last positions. Reverse that
        # evaluation-only fee to recover actual current opening marked equity.
        equity=prefix[-1,1]+sum(abs(q)*n*p.friction for q,n in positions.values())
        cutoff=groups[j][0].trade_date
        assert cutoff<replay.dates[j]
        chosen,detail=selector.choose(cutoff,profile_name,equity,current,rows=groups[j],positions=positions,margin_mode=margin_mode)
        decisions.append(dict(date=replay.dates[j],cutoff=cutoff,equity=equity,stage="quarter",incumbent=current,selected=chosen,**detail))
        schedule[j:]=FAMILIES.index(chosen)
        current=chosen
    _,daily=replay.run(index,len(groups)-index,"base",p,trace=True,schedule=schedule,margin_mode=margin_mode)
    return daily,decisions,schedule


def validate():
    r=PortfolioReplay();cases=old_cases=pair_days=0;error=0.
    for start in ("20230103","20240902","20260105"):
        i=r.index[start]
        for capital in (350000.,500000.,850000.):
            for name in MAIN:
                p=PROFILES[name]
                for family in FAMILIES:
                    _,d=r.run(i,122,family,p,capital,trace=True)
                    error=max(error,r.audit(i,d,p,capital))
                    r.trades(i,d,p.friction)
                    pair_days+=int((d[:,2]==2).sum());cases+=1
                    if FAMILIES.index(family)<4:
                        _,old=r.old.run(i,122,family,"mean5",p.friction,p.margin,capital,trace=True,
                            evidence_model=4,soft_exit=4,model_fee=p.model_fee)
                        np.testing.assert_allclose(d[:,:6],old[:,:6],rtol=0,atol=1e-6)
                        old_cases+=1
    assert pair_days>0
    # Future input mutations cannot change earlier trading decisions/PnL.
    i=r.index["20250102"];p=PROFILES[MAIN[0]]
    original=r.data.copy()
    for family in FAMILIES[4:]:
        _,a=r.run(i,244,family,p,trace=True)
        r.data[i+122:,:,1:4]*=1.5
        _,b=r.run(i,244,family,p,trace=True)
        np.testing.assert_allclose(a[:122],b[:122],rtol=0,atol=0)
        r.data[:]=original
    (OUT/"engine_checks.json").write_text(json.dumps(dict(audited_cases=cases,one_lot_parity_cases=old_cases,
        paired_days=pair_days,max_cash_error=error,future_mutation_checks=4),indent=2))
    print("validated",cases,old_cases,pair_days,error,flush=True)


def run_year(year):
    r=PortfolioReplay();selector=Selector(r)
    out=OUT/str(year)
    (out/"ledgers").mkdir(parents=True,exist_ok=True)
    summary=[];annual=[];trades=[];decisions=[];max_error=0.
    for spec in start_specs(r.replay.panel,year):
        start=spec["start"];i=next(j for j,date in enumerate(r.dates) if date>=start)
        scenarios=[(n,0) for n in MAIN]
        if spec["annual"]:scenarios.extend([("quote_slip2_m15",0),("quote_slip1_m15",1)])
        for name,margin_mode in scenarios:
            p=PROFILES[name]
            for family in NEW:
                fields=dict(**spec,profile=name,margin_mode=margin_mode,strategy=family,fee=p.friction,margin=p.margin)
                if family=="rolling_portfolio":
                    daily,choices,schedule=adaptive(r,selector,i,name,margin_mode)
                    decisions.extend(dict(**fields,**c) for c in choices)
                else:
                    _,daily=r.run(i,len(r.dates)-i,family,p,trace=True,margin_mode=margin_mode)
                max_error=max(max_error,r.audit(i,daily,p,margin_mode=margin_mode))
                legs=r.trades(i,daily,p.friction)
                trades.append(legs.assign(**fields))
                ledger=r.ledger(i,daily)
                if spec["annual"]:annual.extend(dict(**fields,**a) for a in annual_stats(ledger,legs))
                windows=[("to_latest",len(daily))]
                if spec["annual"]:windows.append(("single_year",int(ledger.exit_date.str[:4].eq(str(year)).sum())))
                windows.extend((f"sessions_{h}",h) for h in (122,244) if len(daily)>=h)
                for window,count in windows:
                    d=r.prefix(i,daily,count,p.friction);l=r.ledger(i,d)
                    t=r.trades(i,d,p.friction)
                    sides=d[:,14:18];hedge=(sides>0).any(axis=1)&(sides<0).any(axis=1)
                    demand=d[:,6]>0;blocked=demand&(d[:,7]==0)
                    summary.append(dict(**fields,window=window,end=l.exit_date.iloc[-1],**metrics(l,500000),
                        **stability(l),**trade_stats(t),two_product_days=int((d[:,2]==2).sum()),hedged_days=int(hedge.sum()),
                        flat_ratio=float((d[:,2]==0).mean()),signal_opportunities=int(demand.sum()),
                        blocked_opportunities=int(blocked.sum()),blocked_ratio=float(blocked.sum()/demand.sum()) if demand.any() else np.nan))
                filename=f"{start}_{family}_{name}_{margin_mode}"
                ledger.to_parquet(out/"ledgers"/f"{filename}.parquet",index=False)
                np.savez_compressed(out/"ledgers"/f"{filename}_audit.npz",daily=daily)
        print("portfolio completed",year,start,"validations",selector.score.cache_info().misses,flush=True)
    for name,rows in (("summary",summary),("annual_marked",annual),("selection",decisions),("selection_audit",selector.audit)):
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False)
    pd.concat(trades,ignore_index=True).to_csv(out/"trades.csv",index=False)
    (out/"checks.json").write_text(json.dumps(dict(audited_accounts=len([v for v in summary if v["window"]=="to_latest"]),max_cash_error=max_error)))


def main():
    p=argparse.ArgumentParser();p.add_argument("--year",type=int);p.add_argument("--validate-only",action="store_true");p.add_argument("--skip-validation",action="store_true")
    args=p.parse_args()
    if args.year:run_year(args.year);return
    register()
    if not args.skip_validation:validate()
    if args.validate_only:return
    def worker(y):subprocess.run([sys.executable,__file__,"--year",str(y)],check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(worker,range(2022,2027)))
    for name in ("summary","annual_marked","selection","selection_audit","trades"):
        pd.concat([pd.read_csv(OUT/str(y)/f"{name}.csv",dtype=DATE_TYPES,low_memory=False) for y in range(2022,2027)],ignore_index=True).to_csv(OUT/f"{name}.csv",index=False)


if __name__=="__main__":main()
