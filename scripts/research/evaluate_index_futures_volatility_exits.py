"""Frozen EWMA/GK exit ablation, first fixed policies then quarterly selection."""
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
from index_futures_portfolio import PortfolioReplay
from index_futures_volatility import VolatilityReplay,OVERLAYS
from evaluate_index_futures_risk_budget_starts import (Selector as BaseSelector,run_strategy,
    specs,audit_training,MAIN,PROFILES,OUT as PREVIOUS)
from evaluate_index_futures_regime import DATE_TYPES,annual_stats
from backtest_index_futures import ROOT,metrics
from compare_index_futures_adaptation import stability
from evaluate_index_futures_trade_wins import trade_stats

OUT=ROOT/"volatility_exits"
BASES=("fixed_one","fixed_risk","rolling_one","rolling_risk")


def register() -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(capital=500000,end="20261106",bases=BASES,overlays=OVERLAYS,
        parameters=dict(ewma_alpha=2/21,seed_contiguous_returns=20,abnormal_multiple=1.5,
            location_fraction=1/3,votes_required=2,recovery_multiple=1.,recovery_closes=2),
        data="Actual contract OHLC, same-contract close-to-close log returns. Use yesterday EWMA variance before updating with signal-day return. OHLC all observed at signal close; execute NEXT session open. Held-contract signals use previous held contract even on roll day. Missing bars reset EWMA warmup; flat range/insufficient history cannot trigger overlay or release cooldown. No backfill, no cross-contract return splice.",
        exits="A: long ln(H/C)/sigma>1.5 or short ln(C/L)/sigma>1.5. B: sqrt(.5ln(H/L)^2-(2ln2-1)ln(C/O)^2)/sigma>1.5. C: long close location<1/3 or short>2/3. Two of3 trigger. Profit-only requires episode net PnL at signal close, including paid costs and hypothetical exit cost, >0. Shock-exit applies regardless of PnL. Existing exits remain; no same-open reentry.",
        recovery="After an overlay exit, only that product is blocked, both directions. Need2consecutive valid closes with GK/sigma<1 AND abs(log(open/priorclose))/sigma<1. Missing/flat bars reset recovery count; no fixed timeout. Original global5day entry calendar and entry model still required. No extra cold-start filter; recovery state starts clear, no invented pre-account holding. GK lacks overnight jump protection, gap used for recovery/diagnostics only, not silently added as4th exit vote.",
        models="Keep all original quarterly matured-history LR/QVIX/mean5 forecasts and entry thresholds frozen. Each overlay is separate, no selecting winning overlay by hindsight. Fixed vs independently quarterly selected policies; rolling validations replay the SAME overlay on past36months mature122/244 windows at actual equity with original12month recency and cost/advantage gates. Risk-budget2products,each1lot,unchanged cap0.",
        samples="290starts:58months+4following sessions permonth,2022-2026. Eachannual50w reset,annualstarttocurrentend,continuousmarkedyears,complete122/244windows. MAIN3profiles and annual2bpslippage. Full both-leg margin,no topups. Monthly starts and phases reported separately and together. Frozen prior results retained.",
        attribution="Per-leg exits and cooldown days; matched same-entry/product/direction baseline episodes quantify later forgone net gains vs avoided net losses, ONLY diagnostic, never fed to decisions. Report match rate and unmatched paths. More flat time is not automatically improvement.",
        acceptance="Reuse prior22conditions: recent2025/26 independent annual return>=originalrolling1 and DD<= for15/25margin; monthly122/244 median,P10,worstDD not worse;2bpsrecent sensitivity;strict recent improvement. Also report matched strategy effects and worst-start tails, not select only the winning year. No threshold search after seeing results.",
        limitations="Previously reused history, not new untouchedOOT. Daily OHLC/open fills do not simulate intraday fills, limit locks or dynamic margin hikes. Warmup absence is disclosed. Current quoted fee counterfactually used throughout historical data. No live default change.")
    content=json.dumps(protocol,ensure_ascii=False,indent=2)
    path=OUT/"protocol.json"
    if path.exists() and path.read_text()!=content:raise RuntimeError("Frozen protocol changed")
    path.write_text(content)
    paths=[ROOT/f"{p}_daily.parquet" for p in ("IF","IH","IC","IM")]
    paths.extend(Path(r["path"]) for r in json.loads((PREVIOUS/"input_hashes.json").read_text()))
    (OUT/"input_hashes.json").write_text(json.dumps([dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],indent=2))


class Selector(BaseSelector):
    @lru_cache(maxsize=8192)
    def score(self,cutoff,name,capital,risk,cap):
        count=len(self.audit)
        scores,vid=super().score(cutoff,name,capital,risk,cap)
        vid=f"{OVERLAYS[self.replay.overlay]}_{vid}"
        for row in self.audit[count:]:row.update(validation_id=vid,overlay=OVERLAYS[self.replay.overlay])
        return scores,vid


def validate() -> None:
    r=VolatilityReplay();shared=(r.vol,r.vol_features,r.coverage)
    checks=dict(training=audit_training(r),coverage=r.coverage)
    r.vol_features.to_parquet(OUT/"features.parquet",index=False)
    error=0.;prefixes=0;cash=0
    for overlay in OVERLAYS:
        engine=VolatilityReplay(overlay,r,shared);selector=Selector(engine)
        i=engine.index["20250102"]
        for base in ("rolling_one","rolling_risk"):
            d,choices,_=run_strategy(engine,selector,i,MAIN[0],base)
            error=max(error,engine.audit(i,d,PROFILES[MAIN[0]]),PortfolioReplay.audit(engine,i,d,PROFILES[MAIN[0]]));cash+=1
            short,decisions,_=run_strategy(engine,selector,i,MAIN[0],base,end_index=i+150)
            np.testing.assert_allclose(short,engine.prefix(i,d,150,PROFILES[MAIN[0]].friction),rtol=0,atol=1e-6)
            assert [c["selected"] for c in choices if c["date"]<engine.dates[i+150]]==[c["selected"] for c in decisions]
            prefixes+=1
    checks.update(prefix_checks=prefixes,independent_cash_checks=cash,max_cash_error=error)
    (OUT/"engine_checks.json").write_text(json.dumps(checks,indent=2))
    print("volatility checks",checks,flush=True)


def run_year(year: int) -> None:
    base_engine=VolatilityReplay();shared=(base_engine.vol,base_engine.vol_features,base_engine.coverage)
    engines={o:VolatilityReplay(o,base_engine,shared) for o in OVERLAYS}
    selectors={o:Selector(engines[o]) for o in OVERLAYS}
    out=OUT/str(year);(out/"ledgers").mkdir(parents=True,exist_ok=True)
    summary=[];annual=[];trades=[];choices=[];exit_events=[];error=0.;parity=0
    for spec in specs(base_engine.replay.panel,year):
        i=next(j for j,date in enumerate(base_engine.dates) if date>=spec["start"])
        for profile in (*MAIN,"quote_slip2_m15") if spec["annual"] else MAIN:
            p=PROFILES[profile]
            for base in BASES:
                for overlay in OVERLAYS:
                    engine,selector=engines[overlay],selectors[overlay]
                    strategy=f"{base}__{overlay}"
                    fields=dict(**spec,profile=profile,strategy=strategy,base=base,overlay=overlay)
                    d,decisions,schedule=run_strategy(engine,selector,i,profile,base)
                    ev=engine.last_events.copy()
                    error=max(error,engine.audit(i,d,p))
                    choices.extend(dict(**fields,**c) for c in decisions)
                    exits=engine.exit_events(i,d,ev)
                    if len(exits):exit_events.append(exits.assign(**fields))
                    legs=engine.trades(i,d,p.friction);trades.append(legs.assign(**fields))
                    ledger=engine.ledger(i,d)
                    if overlay=="control":
                        old=pd.read_parquet(PREVIOUS/str(year)/"ledgers"/f"{spec['start']}_{base}_{profile}.parquet")
                        for col in ("pnl","equity","fees","gross_lots","forced_exit","settlement_breach"):
                            np.testing.assert_allclose(ledger[col],old[col],rtol=0,atol=1e-6)
                        parity+=1
                    if spec["annual"]:annual.extend(dict(**fields,**a) for a in annual_stats(ledger,legs))
                    active=np.flatnonzero(d[:,2]>0)
                    windows=[("to_latest",len(d))]
                    if spec["annual"]:windows.append(("single_year",int(ledger.exit_date.str[:4].eq(str(year)).sum())))
                    windows.extend((f"sessions_{h}",h) for h in (122,244) if len(d)>=h)
                    for window,count in windows:
                        sample=engine.prefix(i,d,count,p.friction);l=engine.ledger(i,sample);episodes=engine.trades(i,sample,p.friction)
                        demand=sample[:,6]>0;blocked=demand&(sample[:,7]==0)
                        held=np.vstack([np.zeros((1,4),dtype=bool),sample[:-1,14:18]!=0])
                        valid=engine.vol[i:i+count,:,0,0]>0
                        summary.append(dict(**fields,window=window,end=l.exit_date.iloc[-1],**metrics(l,500000),
                            **stability(l),**trade_stats(episodes),two_product_days=int((sample[:,2]==2).sum()),
                            flat_ratio=float((sample[:,2]==0).mean()),signal_opportunities=int(demand.sum()),
                            blocked_ratio=float(blocked.sum()/demand.sum()) if demand.any() else np.nan,
                            overlay_exits=int(ev[:count,:,0].sum()),cooldown_product_days=int(ev[:count,:,3].sum()),
                            cooldown_signal_blocks=int(ev[:count,:,4].sum()),
                            unavailable_held_days=int((held&~valid).sum()),held_observations=int(held.sum()),
                            first_entry=engine.dates[i+active[0]] if len(active) and active[0]<count else "",
                            startup_policy=decisions[0]["selected"] if decisions else "base"))
                    filename=f"{spec['start']}_{strategy}_{profile}"
                    ledger.to_parquet(out/"ledgers"/f"{filename}.parquet",index=False)
                    if spec["annual"]:np.savez_compressed(out/"ledgers"/f"{filename}_audit.npz",daily=d,events=ev,schedule=schedule)
        print("volatility",year,spec["start"],flush=True)
    for name,rows in (("summary",summary),("annual_marked",annual),("selection",choices),
                      ("selection_audit",[r for s in selectors.values() for r in s.audit])):
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False)
    pd.concat(trades,ignore_index=True).to_csv(out/"trades.csv",index=False)
    pd.concat(exit_events,ignore_index=True).to_csv(out/"exit_events.csv",index=False)
    (out/"checks.json").write_text(json.dumps(dict(max_cash_error=error,control_parity=parity,
        accounts=sum(row["window"]=="to_latest" for row in summary))))


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument("--year",type=int)
    parser.add_argument("--validate-only",action="store_true");parser.add_argument("--skip-validation",action="store_true")
    args=parser.parse_args()
    if args.year:run_year(args.year);return
    register()
    if not args.skip_validation:validate()
    if args.validate_only:return
    def worker(year):subprocess.run([sys.executable,__file__,"--year",str(year)],check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(worker,range(2022,2027)))
    for name in ("summary","annual_marked","selection","selection_audit","trades","exit_events"):
        pd.concat([pd.read_csv(OUT/str(y)/f"{name}.csv",dtype=DATE_TYPES,low_memory=False) for y in range(2022,2027)],ignore_index=True).to_csv(OUT/f"{name}.csv",index=False)


if __name__=="__main__":main()
