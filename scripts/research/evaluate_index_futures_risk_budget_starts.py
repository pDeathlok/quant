"""Separate risk-budget policy iteration and preregistered startup ablations."""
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
from index_futures_portfolio import PortfolioReplay,FAMILIES,RISK_FAMILIES,EXECUTION_FAMILIES
from evaluate_index_futures_two_lots import PROFILES,OUT as ONE
from evaluate_index_futures_portfolio import OUT as PREVIOUS
from evaluate_index_futures_regime import REFERENCE,DATE_TYPES,past_windows,equity_scores,gated_select,annual_stats
from backtest_index_futures import metrics
from compare_index_futures_adaptation import stability
from evaluate_index_futures_trade_wins import trade_stats

OUT=PREVIOUS.parent/"risk_budget_startup"
POLICIES=FAMILIES[:4]
# style, risk-budget engine, second-position budget ceiling, startup cutoff anchor
CONFIGS={
    "fixed_one":("fixed",False,0.,False),
    "rolling_one":("rolling",False,0.,False),
    "fixed_risk":("fixed",True,0.,False),
    "fixed_risk_capped":("fixed",True,500000.,False),
    "rolling_risk":("rolling",True,0.,False),
    "rolling_risk_capped":("rolling",True,500000.,False),
    "rolling_risk_anchor":("rolling",True,500000.,True),
}
MAIN=("quote_slip1_m15","quote_slip1_m25","legacy6_m25")


def specs(panel,year):
    """Monthly starts and the next four sessions of EVERY month, not Jan only."""
    rows=[]
    for month in range(1,11 if year==2026 else 13):
        prefix=f"{year}{month:02}"
        days=sorted(panel.loc[panel.entry_date.str.startswith(prefix),"entry_date"].unique())
        if len(days)<5:continue
        rows.append(dict(start=prefix+"01",start_kind="monthly",phase=0,annual=month==1,cohort=prefix))
        rows.extend(dict(start=day,start_kind="phase",phase=i,annual=False,cohort=prefix) for i,day in enumerate(days[:5]) if i)
    return rows


def register():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(capital=500000,configs=CONFIGS,profiles=MAIN,annual_sensitivity="quote_slip2_m15",
        frozen="Keep old quarterly max1 benchmark and four prior portfolio hypotheses. Reuse frozen quarterly LR/QVIX and mean5 forecasts. This round changes policy selection/second-position budgeting/startup only, not model factors/labels/coefficients.",
        policy_iteration="Risk strategy selects among its OWN four policies (base/aux55/confidence60/opposing_exit), not forced to compete against max1 family. Each historical window starts at precise current actual equity and uses matching second-position ceiling. Past36months monthly mature122/244-session windows,12m recency and original gates; original1 uses original switching cost. Risk variants retain conservative full two-product switching cost.",
        capped_budget="For a proposed second position only, use min(actual equity,500000) for2sigma<=5%budget AND combined stressed margin/loss/reserve checks. Actual account equity remains unchanged and carries profits/losses. First position and holding maintenance continue using actual equity. Never cap balances, reset PnL, inject funds or split into hypothetical partial lots.",
        anchor="Only new-account startup policy selection moves to shared current-quarter first-session prior-close cutoff; still starts actual account flat with500000. Forecasts and entry global calendar unchanged. Later quarterly selection uses actual equity and then-available history. No backfilled positions and no waiting for future profit evidence.",
        evaluation="2022-2026 same58monthly starts plus next4sessions of EVERY month,290starts total. Original monthly/Jan phase results matched. Single-year independent50w,each annual start to common20261106,continuous marked annual,122/244equal windows,within-month5start dispersion. Late2026 incomplete windows omitted,never zero padded.2bp annual sensitivity.",
        attribution="Fixed-risk minus fixed-one isolates second-position effect; fixed-one minus rolling-one isolates policy. Compare rolling-risk separately. Reconcile initial startup choices,first entries,actual2productdays,leg trades,forced exits,flat time and equal-horizonP10/IQR/worst-start spread.",
        leakage="All model training last_maturity<cutoff; quarter cutoffs no later than quarter first signal; all selection windows end<=cutoff<execution. Causal-prefix schedule/price mutation tests. Covariance uses prior-close60days. Current quote/slippage counterfactually applied to historical sample; data vendor revisions not point-in-time archive.",
        acceptance="No optimization over budget ceilings,volatility horizons,start offsets or sample years. Compare full2022+ and recent2025/2026. Lower start dispersion achieved by fewer positions or less exposure is not automatically alpha. Do not claim startup dependence eliminated or promote new live strategy on recent reset-year success alone.")
    content=json.dumps(protocol,ensure_ascii=False,indent=2)
    path=OUT/"protocol.json"
    if path.exists() and path.read_text()!=content:raise RuntimeError("Frozen protocol changed")
    path.write_text(content)
    (OUT/"input_hashes.json").write_bytes((PREVIOUS/"input_hashes.json").read_bytes())


class Selector:
    def __init__(self,replay):
        self.replay=replay;self.audit=[]
        ref=pd.read_csv(REFERENCE,dtype=DATE_TYPES)
        self.reference=ref[ref.fee.eq(.0003)&ref.margin.eq(.15)&ref.variant.eq("mean5")&ref.policy.eq("base")]

    @lru_cache(maxsize=None)
    def template(self,cutoff):return past_windows(self.reference,cutoff)

    @lru_cache(maxsize=8192)
    def score(self,cutoff,name,capital,risk,cap):
        p=PROFILES[name];template=self.template(cutoff)
        families=RISK_FAMILIES if risk else POLICIES
        records=[]
        for policy,family in zip(POLICIES,families):
            for r in template.itertuples(index=False):
                stats,_=self.replay.run(r.start,r.horizon,family,p,capital,second_budget_cap=cap)
                records.append(dict(stats,policy=policy))
        windows=pd.DataFrame(records)
        assert windows.end.max()<=cutoff
        scores={policy:equity_scores(windows[windows.policy.eq(policy)],cutoff,capital) for policy in POLICIES}
        vid=hashlib.sha256(json.dumps([cutoff,name,float(capital).hex(),risk,cap]).encode()).hexdigest()[:20]
        for policy,value in scores.items():
            self.audit.append(dict(validation_id=vid,cutoff=cutoff,profile=name,validation_capital=capital,
                risk_family=risk,budget_cap=cap,policy=policy,**value))
        return scores,vid

    def choose(self,cutoff,name,equity,current,risk,cap,*,initial=False,rows=None,positions=None):
        scores,vid=self.score(cutoff,name,float(equity),risk,cap);p=PROFILES[name]
        chosen,reason,detail=gated_select(scores,current,False,initial=initial,rows=rows,positions=positions,
            equity=equity,fee=p.friction,margin=p.margin,max_lots=2 if risk else 1)
        if risk and not initial and chosen!=current:
            costs=(sum(abs(q)*n for q,n in positions.values())+
                   sum(sorted((r.entry_open*r.multiplier for r in rows),reverse=True)[:2]))*p.friction
            required=max(.005*equity,3*costs)
            detail.update(estimated_switch_cost=costs,required_edge=required)
            if detail["historical_quarter_edge"]<required:chosen,reason=current,"insufficient_portfolio_switch_edge"
        return chosen,dict(validation_id=vid,reason=reason,**detail)


def run_strategy(replay,selector,index,profile_name,strategy,end_index=None):
    style,risk,cap,anchor=CONFIGS[strategy];p=PROFILES[profile_name]
    groups=replay.replay.groups
    end_index=len(groups) if end_index is None else end_index
    families=RISK_FAMILIES if risk else POLICIES
    def family_code(policy):return EXECUTION_FAMILIES.index(families[POLICIES.index(policy)])
    schedule=np.full(len(groups),family_code("base"),dtype=np.int32);choices=[]
    if style=="rolling":
        first=index
        if anchor:
            first=next(j for j,g in enumerate(groups) if g[0].quarter==groups[index][0].quarter)
        cutoff=groups[first][0].trade_date
        current,detail=selector.choose(cutoff,profile_name,500000.,"base",risk,cap,
            initial=True,rows=groups[index],positions={})
        schedule[index:]=family_code(current)
        choices.append(dict(date=replay.dates[index],cutoff=cutoff,equity=500000.,stage="startup",selected=current,**detail))
        quarter=groups[index][0].quarter
        for j in range(index+1,end_index):
            if groups[j][0].quarter==quarter:continue
            quarter=groups[j][0].quarter
            _,prefix=replay.run(index,j-index,"base",p,trace=True,schedule=schedule,second_budget_cap=cap)
            positions=replay.positions(index,prefix)
            equity=prefix[-1,1]+sum(abs(q)*n*p.friction for q,n in positions.values())
            cutoff=groups[j][0].trade_date
            assert cutoff<replay.dates[j]
            chosen,detail=selector.choose(cutoff,profile_name,equity,current,risk,cap,rows=groups[j],positions=positions)
            choices.append(dict(date=replay.dates[j],cutoff=cutoff,equity=equity,stage="quarter",incumbent=current,selected=chosen,**detail))
            schedule[j:]=family_code(chosen);current=chosen
    _,daily=replay.run(index,end_index-index,"base",p,trace=True,schedule=schedule,second_budget_cap=cap)
    return daily,choices,schedule


def audit_training(replay):
    root=OUT.parent
    files=["adaptation_comparison/training_audit.csv","panic_factors/training_audit.csv","exit_value/training_audit.csv"]
    first={}
    for group in replay.replay.groups:first.setdefault(group[0].quarter,group[0].trade_date)
    records=[]
    for file in files:
        d=pd.read_csv(root/file,dtype={"cutoff":str,"quarter":str})
        maturity=pd.to_numeric(d.last_maturity,errors="coerce")
        valid=maturity.notna()
        assert (maturity[valid]<pd.to_numeric(d.loc[valid,"cutoff"])).all()
        assert d.cutoff.le(d.quarter.map(first)).all()
        records.append(dict(source=file,rows=len(d),mature_rows=int(valid.sum()),strict_maturity_passed=True,global_quarter_cutoff_passed=True))
    return records


def validate():
    r=PortfolioReplay();selector=Selector(r);checks={"training":audit_training(r)}
    parity=0;error=0.
    # All original policy/family behaviors remain frozen when cap=0.
    for year in range(2022,2027):
        start=f"{year}0101";i=next(j for j,date in enumerate(r.dates) if date>=start)
        for name in MAIN:
            p=PROFILES[name]
            for strategy in ("fixed_one","rolling_one","fixed_risk"):
                d,_,_=run_strategy(r,selector,i,name,strategy)
                error=max(error,r.audit(i,d,p))
                actual=r.ledger(i,d)
                if strategy=="fixed_risk":
                    old=pd.read_parquet(PREVIOUS/str(year)/"ledgers"/f"{start}_risk_budget_{name}_0.parquet")
                else:
                    style="fixed" if strategy=="fixed_one" else "rolling"
                    old=pd.read_parquet(ONE/str(year)/"ledgers"/f"{start}_{style}_{name}_1.parquet")
                for col in ("pnl","equity","fees","gross_lots","forced_exit","settlement_breach"):
                    np.testing.assert_allclose(actual[col],old[col],rtol=0,atol=1e-6)
                parity+=1
    checks.update(frozen_account_parity=parity,max_cash_error=error)
    # Re-solving a shorter prefix must not use future quarterly decisions.
    i=r.index["20250102"];end=i+150;p=PROFILES[MAIN[0]]
    prefixes=0
    for strategy in ("rolling_risk","rolling_risk_capped","rolling_risk_anchor"):
        full,choices,_=run_strategy(r,selector,i,MAIN[0],strategy)
        short,short_choices,_=run_strategy(r,selector,i,MAIN[0],strategy,end_index=end)
        expected=r.prefix(i,full,150,p.friction)
        np.testing.assert_allclose(short,expected,rtol=0,atol=1e-6)
        assert [c["selected"] for c in choices if c["date"]<r.dates[end]]==[c["selected"] for c in short_choices]
        prefixes+=1
    checks["causal_prefix_checks"]=prefixes
    (OUT/"engine_checks.json").write_text(json.dumps(checks,indent=2))
    print("startup checks",checks,flush=True)


def run_year(year):
    r=PortfolioReplay();selector=Selector(r);out=OUT/str(year)
    (out/"ledgers").mkdir(parents=True,exist_ok=True)
    summary=[];annual=[];trades=[];choices=[];max_error=0.
    for spec in specs(r.replay.panel,year):
        i=next(j for j,date in enumerate(r.dates) if date>=spec["start"])
        for name in (*MAIN,"quote_slip2_m15") if spec["annual"] else MAIN:
            p=PROFILES[name]
            for strategy in CONFIGS:
                fields=dict(**spec,profile=name,strategy=strategy)
                d,decisions,schedule=run_strategy(r,selector,i,name,strategy)
                choices.extend(dict(**fields,**c) for c in decisions)
                max_error=max(max_error,r.audit(i,d,p))
                legs=r.trades(i,d,p.friction);trades.append(legs.assign(**fields))
                l=r.ledger(i,d)
                if spec["annual"]:annual.extend(dict(**fields,**a) for a in annual_stats(l,legs))
                active=np.flatnonzero(d[:,2]>0)
                first_entry=r.dates[i+active[0]] if len(active) else ""
                wait=int(active[0]) if len(active) else len(d)
                windows=[("to_latest",len(d))]
                if spec["annual"]:windows.append(("single_year",int(l.exit_date.str[:4].eq(str(year)).sum())))
                windows.extend((f"sessions_{h}",h) for h in (122,244) if len(d)>=h)
                for window,count in windows:
                    sample=r.prefix(i,d,count,p.friction);ledger=r.ledger(i,sample);episodes=r.trades(i,sample,p.friction)
                    demand=sample[:,6]>0;blocked=demand&(sample[:,7]==0)
                    summary.append(dict(**fields,window=window,end=ledger.exit_date.iloc[-1],
                        **metrics(ledger,500000),**stability(ledger),**trade_stats(episodes),
                        two_product_days=int((sample[:,2]==2).sum()),flat_ratio=float((sample[:,2]==0).mean()),
                        signal_opportunities=int(demand.sum()),blocked_opportunities=int(blocked.sum()),
                        blocked_ratio=float(blocked.sum()/demand.sum()) if demand.any() else np.nan,
                        first_entry=first_entry if wait<count else "",startup_wait=min(wait,count),
                        startup_policy=decisions[0]["selected"] if decisions else "base",
                        startup_cutoff=decisions[0]["cutoff"] if decisions else r.replay.groups[i][0].trade_date))
                filename=f"{spec['start']}_{strategy}_{name}"
                l.to_parquet(out/"ledgers"/f"{filename}.parquet",index=False)
                # Detailed leg arrays only annual accounts; all paths are cash-audited.
                if spec["annual"]:np.savez_compressed(out/"ledgers"/f"{filename}_audit.npz",daily=d,schedule=schedule)
        print("risk startup",year,spec["start"],selector.score.cache_info().misses,flush=True)
    for name,rows in (("summary",summary),("annual_marked",annual),("selection",choices),("selection_audit",selector.audit)):
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False)
    pd.concat(trades,ignore_index=True).to_csv(out/"trades.csv",index=False)
    (out/"checks.json").write_text(json.dumps(dict(max_cash_error=max_error,accounts=sum(row["window"]=="to_latest" for row in summary))))


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--year",type=int);parser.add_argument("--validate-only",action="store_true");parser.add_argument("--skip-validation",action="store_true")
    args=parser.parse_args()
    if args.year:run_year(args.year);return
    register()
    if not args.skip_validation:validate()
    if args.validate_only:return
    def worker(year):subprocess.run([sys.executable,__file__,"--year",str(year)],check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(worker,range(2022,2027)))
    for name in ("summary","annual_marked","selection","selection_audit","trades"):
        pd.concat([pd.read_csv(OUT/str(y)/f"{name}.csv",dtype=DATE_TYPES,low_memory=False) for y in range(2022,2027)],ignore_index=True).to_csv(OUT/f"{name}.csv",index=False)


if __name__=="__main__":main()
