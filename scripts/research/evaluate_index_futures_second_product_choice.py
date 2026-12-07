"""Compare the selected second lot with all rejected eligible same-side products."""
import numpy as np
import pandas as pd

from analyze_index_futures_second_cases import FEE, OUT as CASES
from evaluate_index_futures_cautious_second import eligible_candidates
from index_futures_open_funding import OpenFundingReplay

OUT = CASES.parent / "second_product_choice_15"


def drawdown(path):
    marks = np.asarray(path)
    return (np.maximum.accumulate(marks)-marks).max()


def drawdowns(engine, bars, d, core, core_side, aux_code, side, multiplier):
    """Core gross marks plus incremental auxiliary costs, at daily opens and closes."""
    aux = bars[aux_code]
    opening = aux.at[engine.dates[d],"open"]
    core_path = [0., 0.]
    aux_path = [0., -FEE*multiplier*opening]
    for i in range(d,d+3):
        row = engine.data[i,core]
        core_bar = bars[engine.codes[int(row[13])]]
        start, end = engine.dates[i], engine.ends[i]
        previous = core_path[-1]
        for core_price, aux_price in [(core_bar.at[start,"close"],aux.at[start,"close"]),
                                      (row[2],aux.at[end,"open"])]:
            core_path.append(previous + core_side*row[4]*(core_price-row[1]))
            aux_path.append(multiplier*(side*(aux_price-opening)-FEE*opening))
    core_path.append(core_path[-1])
    aux_path.append(aux_path[-1]-FEE*multiplier*aux.at[end,"open"])
    return drawdown(core_path), drawdown(np.add(core_path,aux_path))


def compare_candidates():
    engine = OpenFundingReplay()
    events = pd.read_csv(CASES / "events.csv", dtype={"entry":str, "signal":str})
    bars = {}
    for product in engine.products:
        frame = pd.read_parquet(CASES.parent / f"{product}_daily.parquet")
        for code, group in frame.groupby("ts_code"):
            bars[code] = group.set_index("trade_date")
    rows = []
    for event in events.itertuples():
        d = engine.index[event.entry]
        core = engine.products.index(event.core)
        assert engine.replay.groups[d][0].trade_date == event.signal < event.entry
        candidates = eligible_candidates(engine, d, core, event.core_side, event.rule)
        winner = max(candidates)
        assert engine.products[-winner[1]] == event.product and winner[2] == event.side
        for score, neg_index, side in candidates:
            if side != event.side:
                continue
            p = -neg_index
            code = engine.codes[int(engine.data[d,p,13])]
            frame = bars[code]
            multiplier = engine.data[d,p,4]
            opening = frame.at[event.entry,"open"]
            def pnl(length):
                if d + length > len(engine.dates):
                    return np.nan
                end = engine.ends[d+length-1]
                if end not in frame.index or frame.at[end,"vol"] <= 0:
                    return np.nan
                price = frame.at[end,"open"]
                if min(price, opening) <= 0:
                    return np.nan
                return multiplier * (side*(price-opening) - FEE*(opening+price))
            h = min(event.days,3)
            net = pnl(3)
            capped = pnl(h)
            ids = [core,p]
            cov = engine.cov[d][np.ix_(ids,ids)]
            exposure = engine.vol[d,ids,1,5]*engine.data[d,ids,4]*[event.core_side,side]
            sigma = np.sqrt(exposure @ cov @ exposure)
            core_sigma = abs(exposure[0])*np.sqrt(cov[0,0])
            selected = engine.products[p] == event.product
            if selected:
                np.testing.assert_allclose([capped,sigma/core_sigma],[event.cap3,event.vol_ratio],atol=1e-6,rtol=0)
            route = engine.data[d:d+3,p]
            stable = len(route)==3 and (route[:,0]>0).all() and (route[:,13]==engine.data[d,p,13]).all()
            core_dd, combo_dd = (np.nan, np.nan)
            if h == 3 and stable and np.isfinite(net):
                core_dd, combo_dd = drawdowns(engine,bars,d,core,event.core_side,code,side,multiplier)
            rows.append(dict(rule=event.rule,entry=event.entry,signal=event.signal,
                core=event.core,core_side=int(event.core_side),side=side,pick=event.product,
                candidate=engine.products[p],code=code,selected=selected,score=score,
                end3=engine.ends[d+2] if d+3<=len(engine.dates) else None,
                original_sessions=h,same_route3=stable,net3=net,net_common=capped,
                core_sigma=core_sigma,portfolio_sigma=sigma,added_sigma=sigma-core_sigma,
                core_dd=core_dd,combo_dd=combo_dd))
    return pd.DataFrame(rows)


def comparisons(frame):
    rows = []
    for (rule,entry,core), group in frame.groupby(["rule","entry","core"]):
        pick = group[group.selected].iloc[0]
        others = group[~group.selected]
        assert group.selected.sum()==1 and group.candidate.is_unique
        if others.empty:
            continue
        row = dict(rule=rule,entry=entry,year=int(entry[:4]),core=core,pick=pick.pick,
            side=pick.side,others="/".join(others.candidate),n=len(group),h=pick.original_sessions,
            same_route3=group.same_route3.all(), core_sigma=pick.core_sigma,
            pick_add=pick.added_sigma,alt_add=others.added_sigma.mean(),
            risk_diff=pick.portfolio_sigma-others.portfolio_sigma.mean())
        if group.combo_dd.notna().all():
            row.update(pick_dd_add=pick.combo_dd-pick.core_dd,alt_dd_add=others.combo_dd.mean()-pick.core_dd,
                       dd_diff=pick.combo_dd-others.combo_dd.mean())
        for col, tag in [("net3","3"),("net_common","cap")]:
            complete=group[col].notna().all()
            row["pick_"+tag]=pick[col] if complete else np.nan
            row["alt_"+tag]=others[col].mean() if complete else np.nan
            row["edge_"+tag]=row["pick_"+tag]-row["alt_"+tag]
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    f = compare_candidates()
    pairs = comparisons(f)
    counts = f.assign(year=f.entry.str[:4].astype(int)).groupby(["rule","year"]).entry.nunique()
    fields = ["pick_3","alt_3","edge_3","core_sigma","pick_add","alt_add","risk_diff"]
    annual = []
    for (rule,year), count in counts.items():
        group = pairs[(pairs.rule==rule)&(pairs.year==year)]
        full = group.dropna(subset=["edge_3"]).groupby("entry")[fields].mean()
        dd = group.dropna(subset=["dd_diff"]).groupby("entry")[["pick_dd_add","alt_dd_add","dd_diff"]].mean()
        annual.append(dict(rule=rule, year=year,entries=count,multi=group.entry.nunique(),
            full3=len(full),win=int((full.edge_3>0).sum()),**full.mean().to_dict(),
            observed_dd_dates=len(dd),**dd.mean().to_dict()))
    f.to_csv(OUT/"candidates.csv",index=False)
    pairs.to_csv(OUT/"comparisons.csv",index=False)
    pd.DataFrame(annual).to_csv(OUT/"annual.csv",index=False)
    print(pd.DataFrame(annual).round().to_string(index=False))
    print(pairs.round().to_string(index=False))


if __name__ == "__main__":
    main()
