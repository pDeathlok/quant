"""Frozen one/two-lot ablation with exact-equity, causal policy selection.

This is a counterfactual execution-cost study on the existing frozen sample,
not a new model search or a reconstruction of historical broker fee schedules.
"""
import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from evaluate_index_futures_panic import PanicReplay, OUT as PREVIOUS
from evaluate_index_futures_regime import (
    FastInner, POLICIES, CAPITAL, DATE_TYPES, REFERENCE, past_windows,
    equity_scores, gated_select, start_specs, window_stats, annual_stats,
    risk_replay, exit_callback, trade_episodes,
)
from evaluate_index_futures_calibration import liquidated_prefix

OUT = PREVIOUS.parent/"two_lot_capacity"


@dataclass(frozen=True)
class Profile:
    commission: float
    slippage: float
    margin: float
    model_fee: float

    @property
    def friction(self) -> float:
        return self.commission+self.slippage


PROFILES = {
    "quote_slip1_m15": Profile(.00002536, .0001, .15, .0003),
    "quote_slip1_m25": Profile(.00002536, .0001, .25, .0003),
    "legacy3_m15": Profile(0., .0003, .15, .0003),
    "legacy6_m25": Profile(0., .0006, .25, .0006),
    # Annual-account-only execution sensitivity, not a search for best slippage.
    "quote_slip0_m15": Profile(.00002536, 0., .15, .0003),
    "quote_slip2_m15": Profile(.00002536, .0002, .15, .0003),
}
MAIN = tuple(PROFILES)[:4]


def register() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        initial_capital=CAPITAL, caps=[1, 2], strategies=["fixed_qvix", "rolling_qvix"],
        sizing="Choose same top admitted product/side. At entry choose largest integer <=cap satisfying original fee+margin+max(5%,3sigma) loss stress and20%equity reserve. Never add while holding. Original reserve failure closes whole episode; no new stop/size thresholds.",
        profiles={k:asdict(v) for k,v in PROFILES.items()},
        commission="Latest IF quote inferred .00002536 per side; assume same negotiated rate for all4 products for this study (not confirmed broker fact). .00023236 close-today is not used: all fills in original daily engine are distinct next-open sessions, never same-day roundtrips. No expiry deliveries; rolls charge both legs.",
        costs="Quote scenario uses constant current rates retrospectively, not historical bill reconstruction. Slippage1bp per filled side primary;0/2bps annual sensitivity. Legacy3/6bps retained as all-in friction, not added to quote. No cash interest, tax or paid software modeled.",
        models="Frozen quarterly3bps signal/exit model for quote scenarios;6bps for legacy6. No refit/label/threshold changes. Quantity is not a model direction. Historical policy windows replay exact current capital and matching cap/friction/margin, not equity buckets.",
        selection="Same past36m monthly matured122/244-session references and12m recency weights. Startup and quarterly decisions use only past-completed windows. Same coverage, drawdown/funding and advantage/cash gates. Switch estimate includes current actual lots and maximum affordable new lots.",
        samples="Same2022-2026 monthly and January4shift start grid; five annual starts. Single-year reset, each start to common end,122/244 equal windows, continuous-account yearly mark. Historical end20261106, not20261117.",
        evidence="Exploratory reused history, not untouched OOT. No tuning against losses. Overlapping starts are not independent samples. Daily open/settlement checks do not certify intraday solvency or fills at limit locks. No topups.",
        publication="Keep live workspace at max1 unless separate evidence supports changing it. Save research comparison only.",
    )
    encoded = json.dumps(protocol, ensure_ascii=False, indent=2)
    path = OUT/"protocol.json"
    if path.exists() and path.read_text()!=encoded:
        raise RuntimeError("Frozen protocol differs")
    path.write_text(encoded)
    paths=[PREVIOUS/"forecasts.parquet", PREVIOUS.parent/"adaptation_comparison/quarterly_predictions.parquet",
           PREVIOUS.parent/"exit_calibration_starts/calibrated_forecasts.parquet", Path(REFERENCE)]
    (OUT/"input_hashes.json").write_text(json.dumps([
        dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],indent=2))


def run_path(replay, groups, profile: Profile, cap: int, *, policy="base", decision=None, capital=CAPITAL):
    return risk_replay(groups,replay.opens,replay.closes,profile.friction,profile.margin,
        capital=capital,policy=policy,decision=decision,trace=True,variant="mean5",
        exit_decider=exit_callback(replay.lookup,"mean5",profile.model_fee),
        entry_calendar=replay.calendar,market_regime=replay.market_regime,
        continuation_lookup=replay.lookup,evidence_model=4,evidence_lookup=replay.evidence_lookup,
        soft_exit=4,soft_lookup=replay.soft_lookup,evidence_names=replay.evidence_names,
        max_lots=cap,model_fee=profile.model_fee)


class Selector:
    def __init__(self,replay,out: Path):
        self.fast=FastInner(replay)
        self.out=out
        self.audit=[]
        ref=pd.read_csv(REFERENCE,dtype=DATE_TYPES)
        self.reference=ref[ref.fee.eq(.0003)&ref.margin.eq(.15)&ref.variant.eq("mean5")]

    @lru_cache(maxsize=None)
    def template(self,cutoff: str):
        return past_windows(self.reference,cutoff)

    @lru_cache(maxsize=4096)
    def score(self,cutoff: str,profile_name: str,capital: float,cap: int):
        p=PROFILES[profile_name]
        key=[cutoff,profile_name,float(capital).hex(),cap]
        vid=hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
        template=self.template(cutoff)
        windows=pd.DataFrame([self.fast.run(r.start,r.horizon,r.policy,"mean5",p.friction,
            p.margin,capital,evidence_model=4,soft_exit=4,max_lots=cap,model_fee=p.model_fee)[0]
            for r in template.itertuples(index=False)])
        assert windows.end.max()<=cutoff
        scores={policy:equity_scores(windows[windows.policy.eq(policy)],cutoff,capital) for policy in POLICIES}
        for policy,stats in scores.items():
            self.audit.append(dict(validation_id=vid,cutoff=cutoff,profile=profile_name,
                validation_capital=capital,cap=cap,policy=policy,**stats))
        return scores,vid

    def choose(self,cutoff,profile_name,capital,cap,current,*,initial=False,rows=None,positions=None):
        p=PROFILES[profile_name]
        scores,vid=self.score(cutoff,profile_name,float(capital),cap)
        chosen,reason,detail=gated_select(scores,current,False,initial=initial,rows=rows,
            positions=positions,equity=capital,fee=p.friction,margin=p.margin,max_lots=cap)
        return chosen,dict(validation_id=vid,validation_capital=capital,reason=reason,**detail)


def validate() -> None:
    replay=PanicReplay()
    fast=FastInner(replay)
    max_error=0.
    count=two_lot_days=controls=0
    for capital in (350000.,500000.,850000.):
        for start in ("20230103","20240902","20260105"):
            i=fast.index[start]
            for name in MAIN:
                p=PROFILES[name]
                for cap in (1,2):
                    for policy in ("base","opposing_exit"):
                        result,daily=fast.run(i,122,policy,"mean5",p.friction,p.margin,capital,
                            trace=True,evidence_model=4,soft_exit=4,max_lots=cap,model_fee=p.model_fee)
                        ledger,_,trace=run_path(replay,replay.groups[i:i+122],p,cap,policy=policy,capital=capital)
                        expected=np.column_stack([ledger.pnl,ledger.equity,ledger.gross_lots,ledger.fees,
                            ledger.forced_exit,ledger.settlement_breach,trace.raw_candidates,trace.affordable_candidates])
                        max_error=max(max_error,float(abs(daily[:,:8]-expected).max()))
                        np.testing.assert_allclose(daily[:,:8],expected,rtol=0,atol=1e-6)
                        positions=["" if c<0 else f"{fast.codes[int(c)]}:{int(s):+d}" for c,s in daily[:,8:10]]
                        assert positions==ledger.positions.tolist()
                        assert result["trades"]==len(trade_episodes(ledger,replay.opens,p.friction))
                        two_lot_days+=int(ledger.gross_lots.eq(2).sum())
                        count+=1
    for year in range(2022,2027):
        start=f"{year}0101"
        groups=[g for g in replay.groups if g[0].entry_date>=start]
        for name in ("legacy3_m15","legacy6_m25"):
            p=PROFILES[name]
            ledger,_,_=run_path(replay,groups,p,1)
            old=pd.read_parquet(PREVIOUS/str(year)/"ledgers"/f"{start}_mean5_fixed_qvix_{p.friction}_{p.margin}.parquet")
            pd.testing.assert_frame_equal(ledger,old,check_dtype=False,rtol=1e-12,atol=1e-6)
            controls+=1
    assert two_lot_days>0
    (OUT/"engine_checks.json").write_text(json.dumps(dict(daily_cases=count,
        two_lot_days=two_lot_days,max_cash_error=max_error,frozen_fixed_controls=controls),indent=2))
    print("validated",count,controls,max_error,flush=True)


def run_year(year: int) -> None:
    replay=PanicReplay()
    out=OUT/str(year)
    for folder in ("ledgers","traces"):(out/folder).mkdir(parents=True,exist_ok=True)
    selector=Selector(replay,out)
    summaries,annual,trades_all,decisions=[],[],[],[]
    controls=0
    for spec in start_specs(replay.panel,year):
        start=spec["start"]
        groups=[g for g in replay.groups if g[0].entry_date>=start]
        for name in (tuple(PROFILES) if spec["annual"] else MAIN):
            p=PROFILES[name]
            for cap in (1,2):
                for style in ("fixed","rolling"):
                    fields=dict(**spec,profile=name,cap=cap,style=style,fee=p.friction,margin=p.margin)
                    initial="base"
                    if style=="rolling":
                        initial,detail=selector.choose(groups[0][0].trade_date,name,CAPITAL,cap,"base",
                            initial=True,rows=groups[0],positions={})
                        decisions.append(dict(**fields,stage="startup",date=groups[0][0].entry_date,
                            cutoff=groups[0][0].trade_date,equity=CAPITAL,selected=initial,**detail))
                    def decision(day,cutoff,incumbent,equity,positions,rows):
                        assert cutoff<day
                        selected,detail=selector.choose(cutoff,name,equity,cap,incumbent,rows=rows,positions=positions)
                        decisions.append(dict(**fields,stage="quarter",date=day,cutoff=cutoff,
                            equity=equity,incumbent=incumbent,selected=selected,**detail))
                        return selected
                    ledger,events,trace=run_path(replay,groups,p,cap,policy=initial,
                        decision=decision if style=="rolling" else None)
                    assert trace.loc[trace.action.eq("enter"),"date"].isin(replay.calendar).all()
                    assert ledger.gross_lots.le(cap).all()
                    assert not (ledger.gross_lots.diff().gt(0)&ledger.gross_lots.shift().gt(0)).any()
                    if cap==1 and name.startswith("legacy"):
                        old=pd.read_parquet(PREVIOUS/str(year)/"ledgers"/f"{start}_mean5_{style}_qvix_{p.friction}_{p.margin}.parquet")
                        pd.testing.assert_frame_equal(ledger,old,check_dtype=False,rtol=1e-12,atol=1e-6)
                        controls+=1
                    trades=trade_episodes(ledger,replay.opens,p.friction)
                    trades_all.append(trades.assign(**fields))
                    if spec["annual"]:
                        annual.extend(dict(**fields,**r) for r in annual_stats(ledger,trades))
                    for stats in window_stats(ledger,trace,events,start,p.friction,replay):
                        sample=ledger[ledger.exit_date.le(stats["end"])]
                        active=sample.gross_lots.gt(0)
                        summaries.append(dict(**fields,**stats,two_lot_days=int(sample.gross_lots.eq(2).sum()),
                            mean_active_lots=float(sample.loc[active,"gross_lots"].mean()) if active.any() else 0.))
                    filename=f"{start}_{style}_{name}_{cap}.parquet"
                    ledger.to_parquet(out/"ledgers"/filename,index=False)
                    trace.to_parquet(out/"traces"/filename,index=False)
        print("completed",year,start,"validations",selector.score.cache_info().misses,flush=True)
    for name,rows in (("summary",summaries),("annual_marked",annual),("selection",decisions),("selection_audit",selector.audit)):
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False)
    pd.concat(trades_all,ignore_index=True).to_csv(out/"trades.csv",index=False)
    (out/"checks.json").write_text(json.dumps(dict(frozen_controls=controls)))


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--year",type=int)
    parser.add_argument("--validate-only",action="store_true")
    parser.add_argument("--skip-validation",action="store_true")
    args=parser.parse_args()
    if args.year:
        run_year(args.year)
        return
    register()
    if not args.skip_validation:validate()
    if args.validate_only:return
    def worker(year):
        subprocess.run([sys.executable,__file__,"--year",str(year)],check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(worker,range(2022,2027)))
    for name in ("summary","annual_marked","selection","selection_audit","trades"):
        pd.concat([pd.read_csv(OUT/str(y)/f"{name}.csv",dtype=DATE_TYPES,low_memory=False)
                   for y in range(2022,2027)],ignore_index=True).to_csv(OUT/f"{name}.csv",index=False)


if __name__=="__main__":
    main()
