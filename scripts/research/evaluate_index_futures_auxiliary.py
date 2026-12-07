"""Preregistered first-lot controls and independently managed auxiliary roles."""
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
from index_futures_auxiliary import AuxiliaryReplay,ROLES
from index_futures_portfolio import PortfolioReplay
from evaluate_index_futures_risk_budget_starts import (Selector as OldSelector,run_strategy,
    specs,audit_training,MAIN,PROFILES,OUT as PREVIOUS)
from evaluate_index_futures_regime import DATE_TYPES,annual_stats,gated_select
from backtest_index_futures import ROOT,metrics
from compare_index_futures_adaptation import stability
from evaluate_index_futures_trade_wins import trade_stats

OUT=ROOT/"auxiliary_roles"
CONFIGS={f"{style}_{role}":(style,role,False) for style in ("fixed","rolling") for role in ROLES}
CONFIGS.update({f"{style}_legacy_risk":(style,"hold",True) for style in ("fixed","rolling")})


def register() -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(capital=500000,end="20261106",configs=CONFIGS,
        frozen="Retain all original primary direction/ranking/entry/continuation forecasts. Primary single lot chosen first, no cheaper substitution for auxiliary capacity. Only auxiliary may add one distinct product, one lot. Full margin sum, no topups, actual-equity reserve and settlement checks. Old risk_budget family separate comparison.",
        phase="This iteration tests decision/execution mechanisms with existing quarterly5-day forecasts, NOT a newly trained auxiliary confidence model. New local action outcomes and full-account incremental outcomes are saved retrospectively, never fed to decisions. Model outputs are estimates, not certainty or calibrated guarantees.",
        primary="Original base policy fixed first; then quarterly core policy selection among4previous policies using matching complete strategy, past36month mature122/244 windows,12month recency,actual equity and original advantage/cost gates. No hindsight selection across new roles. Raw5day continuation value<=0 once or EWMA/GK2of3 adverse vote is defense flag; original two-negative exit still takes precedence.",
        risk="Past20/60 known daily returns and overlapping5-day spot returns, same timestamps across products. HistoricalES95=max(worst5%average for20,60); tail sum uses signed contract notionals at previous close. Two daily standard deviations also max20/60. Missing60history blocks new risk action, not core. ES is historical scenario estimate not calibrated loss bound; no backfilled data.",
        hold="Original single-lot behavior exactly unchanged.",
        cash_guard="On defense flag, close primary next open; no same-open reentry. No second lot. Original global entry calendar afterwards; intentionally isolated from prior EWMA cooldown arm, which remains external comparison.",
        alpha="Only on original global entry dates after primary already held, no defense flag or same-open exit. Candidate meets original natural-direction/policy thresholds, QVIX5day profit probability>=.60,net-.5risk>0. PairES<=1.25coreES and2sigma<=5%equity. Auxiliary expected net minus.5positive incrementalES must exceed max(.1%equity,3estimatedroundtripcost). Choose highest surviving edge. Forecast mean adjusted for actual fee vs frozen model friction; probability not recalibrated for that fee change.",
        hedge="Only on global entry date after primary held and defense flag, opposite primary direction/different product. PairES<=.90coreES,2sigma<=5%equity. Uhold=core expected5day incrementalnet-.5coreES; Upair=coremu+auxmu-.5pairES. Require Upair-max(Uhold,0)>max(.1%equity,3auxroundtripcost), so insurance must beat holding and immediate cash. Hedge itself may have negative expected profit. Integer one-lot mismatch can correctly result in no hedge.",
        adaptive="Same alpha when healthy; same hedge when defensive. If no qualifying hedge and Uhold<-.1%equity, close primary; otherwise hold. On nonentry dates cash defense may still act. No parameter search.",
        auxiliary_exit="Auxiliary max5sessions or primary exit, whichever earlier. Alpha exits if updatedprofitprob<.55 or expectednet<=0/missing. Hedge exits if defense clears or pairES no longer below coreES/missing. Core exit closes auxiliary; never leave orphan hedge. Combined reserve failure removes auxiliary first, retaining core only if core remains feasible. Auxiliary exit does not force ordinary primary exit. No same-open reentry after any exit.",
        timing="Forecasts,OHLC,tail scenarios use signal close or earlier. Execute next open; actual opening prices/equity used only for execution affordability and actual cash gates. Costs include all entries/exits/rolls and window terminal marks. Five-day forecast horizon may exceed realized auxiliary life if primary/role exits earlier; disclosed mismatch, not claimed newly matched training label.",
        evaluation="290monthly+following4session starts since2022; annualreset,eachannualstarttocurrentend,continuousmarkedyears,complete122/244windows. MAIN3profiles plus annual2bpslip. Original one and oldrisk accounts exact parity. Include prior EWMAcooldown as external benchmark. Accountdelta=change in core PnL+auxiliary PnL; do not credit standalone hedge winrate as portfolio improvement.",
        acceptance="Retain previous22conditions versus originalrollingone:2025/26 return andDD at15/25margin;monthly122/244median,P10,worstDD;2bpsliprecent;strictrecentreturnimprovement. Also show all-start tails and matchedfixed/rolling/legacyrisk differences. Previously reusedhistory,notnewOOT;do not promote based only on one start or recent year.")
    content=json.dumps(protocol,ensure_ascii=False,indent=2)
    path=OUT/"protocol.json"
    if path.exists() and path.read_text()!=content:raise RuntimeError("Frozen protocol changed")
    path.write_text(content)
    prior=ROOT/"volatility_exits/input_hashes.json"
    (OUT/"input_hashes.json").write_bytes(prior.read_bytes())


class Selector(OldSelector):
    @lru_cache(maxsize=8192)
    def score(self,cutoff,name,capital,risk,cap):
        count=len(self.audit);scores,vid=super().score(cutoff,name,capital,risk,cap)
        vid=f"{ROLES[self.replay.role]}_{vid}"
        for row in self.audit[count:]:row.update(validation_id=vid,role=ROLES[self.replay.role])
        return scores,vid

    def choose(self,cutoff,name,equity,current,risk,cap,*,initial=False,rows=None,positions=None):
        if self.replay.role==0:return super().choose(cutoff,name,equity,current,risk,cap,initial=initial,rows=rows,positions=positions)
        scores,vid=self.score(cutoff,name,float(equity),risk,cap);p=PROFILES[name]
        chosen,reason,detail=gated_select(scores,current,False,initial=initial,rows=rows,positions=positions,
            equity=equity,fee=p.friction,margin=p.margin,max_lots=2 if self.replay.role>=2 else 1)
        if self.replay.role>=2 and not initial and chosen!=current:
            cost=(sum(abs(q)*n for q,n in positions.values())+
                  sum(sorted((r.entry_open*r.multiplier for r in rows),reverse=True)[:2]))*p.friction
            required=max(.005*equity,3*cost)
            detail.update(estimated_switch_cost=cost,required_edge=required)
            if detail["historical_quarter_edge"]<required:chosen,reason=current,"insufficient_auxiliary_switch_edge"
        return chosen,dict(validation_id=vid,reason=reason,**detail)


def validate() -> None:
    base=AuxiliaryReplay();tail=(base.tail,base.tail_audit)
    checks=dict(training=audit_training(base),tail=base.tail_audit);error=0.;prefixes=0
    np.save(OUT/"tail_scenarios.npy",base.tail)
    for role in ROLES:
        r=AuxiliaryReplay(role,base,tail);selector=Selector(r);i=r.index["20250102"]
        d,choices,_=run_strategy(r,selector,i,MAIN[0],"rolling_one")
        error=max(error,r.audit(i,d,PROFILES[MAIN[0]]),PortfolioReplay.audit(r,i,d,PROFILES[MAIN[0]]))
        short,decisions,_=run_strategy(r,selector,i,MAIN[0],"rolling_one",end_index=i+150)
        np.testing.assert_allclose(short,r.prefix(i,d,150,PROFILES[MAIN[0]].friction),rtol=0,atol=1e-6)
        assert [c["selected"] for c in choices if c["date"]<r.dates[i+150]]==[c["selected"] for c in decisions]
        prefixes+=1
    checks.update(prefix_checks=prefixes,independent_cash_checks=prefixes,max_cash_error=error)
    (OUT/"engine_checks.json").write_text(json.dumps(checks,indent=2))
    print("auxiliary checks",checks,flush=True)


def run_year(year: int) -> None:
    base=AuxiliaryReplay();tail=(base.tail,base.tail_audit)
    engines={role:AuxiliaryReplay(role,base,tail) for role in ROLES}
    selectors={role:Selector(engines[role]) for role in ROLES}
    out=OUT/str(year);(out/"ledgers").mkdir(parents=True,exist_ok=True)
    summary=[];annual=[];trades=[];choices=[];actions=[];error=0.;parity=0
    for spec in specs(base.replay.panel,year):
        i=next(j for j,date in enumerate(base.dates) if date>=spec["start"])
        for name in (*MAIN,"quote_slip2_m15") if spec["annual"] else MAIN:
            p=PROFILES[name]
            for strategy,(style,role,legacy) in CONFIGS.items():
                engine,selector=engines[role],selectors[role]
                original=f"{style}_{'risk' if legacy else 'one'}"
                fields=dict(**spec,profile=name,strategy=strategy,style=style,role=role,legacy=legacy)
                d,decisions,schedule=run_strategy(engine,selector,i,name,original)
                a=engine.last_actions.copy();error=max(error,engine.audit(i,d,p))
                choices.extend(dict(**fields,**c) for c in decisions)
                if role!="hold":
                    af=engine.action_frame(i,a)
                    actions.append(af[af.prior_core.ge(0)].assign(**fields))
                legs=engine.annotated_trades(i,d,a,p.friction)
                if legacy:legs["leg_role"]="legacy"
                trades.append(legs.assign(**fields));l=engine.ledger(i,d)
                if role=="hold":
                    old=pd.read_parquet(PREVIOUS/str(year)/"ledgers"/f"{spec['start']}_{original}_{name}.parquet")
                    for col in ("pnl","equity","fees","gross_lots","forced_exit","settlement_breach"):
                        np.testing.assert_allclose(l[col],old[col],rtol=0,atol=1e-6)
                    parity+=1
                if spec["annual"]:annual.extend(dict(**fields,**z) for z in annual_stats(l,legs))
                windows=[("to_latest",len(d))]
                if spec["annual"]:windows.append(("single_year",int(l.exit_date.str[:4].eq(str(year)).sum())))
                windows.extend((f"sessions_{h}",h) for h in (122,244) if len(d)>=h)
                for window,count in windows:
                    sample=engine.prefix(i,d,count,p.friction);ledger=engine.ledger(i,sample)
                    episodes=engine.annotated_trades(i,sample,a[:count],p.friction)
                    role_pnl=episodes.groupby("leg_role").pnl.sum() if len(episodes) else {}
                    demand=sample[:,6]>0;blocked=demand&(sample[:,7]==0)
                    summary.append(dict(**fields,window=window,end=ledger.exit_date.iloc[-1],**metrics(ledger,500000),
                        **stability(ledger),**trade_stats(episodes),two_product_days=int((sample[:,2]==2).sum()),
                        flat_ratio=float((sample[:,2]==0).mean()),blocked_ratio=float(blocked.sum()/demand.sum()) if demand.any() else np.nan,
                        core_pnl=float(role_pnl.get("core",0)),alpha_pnl=float(role_pnl.get("alpha",0)),hedge_pnl=float(role_pnl.get("hedge",0)),
                        alpha_entries=int((a[:count,4]==2).sum()),hedge_entries=int((a[:count,4]==3).sum()),
                        cash_exits=int((a[:count,4]==1).sum()),defensive_days=int(a[:count,3].sum()),
                        signal_aux_candidates=int(a[:count,10].sum()),funded_aux_candidates=int(a[:count,11].sum()),
                        tail_pass_candidates=int(a[:count,12].sum()),funding_aux_rejections=int(a[:count,14].sum())))
                filename=f"{spec['start']}_{strategy}_{name}"
                l.to_parquet(out/"ledgers"/f"{filename}.parquet",index=False)
                if spec["annual"]:np.savez_compressed(out/"ledgers"/f"{filename}_audit.npz",daily=d,actions=a,schedule=schedule)
        print("auxiliary",year,spec["start"],flush=True)
    for name,rows in (("summary",summary),("annual_marked",annual),("selection",choices),
                      ("selection_audit",[r for s in selectors.values() for r in s.audit])):
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False)
    pd.concat(trades,ignore_index=True).to_csv(out/"trades.csv",index=False)
    pd.concat(actions,ignore_index=True).to_csv(out/"actions.csv",index=False)
    (out/"checks.json").write_text(json.dumps(dict(max_cash_error=error,control_parity=parity,
        accounts=sum(r["window"]=="to_latest" for r in summary))))


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument("--year",type=int);parser.add_argument("--validate-only",action="store_true")
    parser.add_argument("--skip-validation",action="store_true");args=parser.parse_args()
    if args.year:run_year(args.year);return
    register()
    if not args.skip_validation:validate()
    if args.validate_only:return
    def worker(year):subprocess.run([sys.executable,__file__,"--year",str(year)],check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(worker,range(2022,2027)))
    for name in ("summary","annual_marked","selection","selection_audit","trades","actions"):
        pd.concat([pd.read_csv(OUT/str(y)/f"{name}.csv",dtype=DATE_TYPES,low_memory=False) for y in range(2022,2027)],ignore_index=True).to_csv(OUT/f"{name}.csv",index=False)


if __name__=="__main__":main()
