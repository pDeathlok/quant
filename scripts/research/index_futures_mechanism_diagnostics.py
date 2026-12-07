"""Read-only diagnostics of frozen one-lot paths and feasible auxiliary actions.

No trading rule, learned threshold, policy schedule or live default is changed.
Future outcomes are retrospective labels only, never inputs to action gates.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from backtest_index_futures import ROOT
from index_futures_volatility import VolatilityReplay
from evaluate_index_futures_risk_budget_starts import MAIN, PROFILES, POLICIES

OUT = ROOT / "mechanism_diagnostics"
SOURCE = ROOT / "volatility_exits"
OVERLAYS = ("control", "shock_exit", "shock_cooldown")
DATE_TYPES = {k: str for k in ("start", "date", "cutoff", "entry", "exit", "end")}


def required_equity(notionals: np.ndarray, sides: np.ndarray,
                    stress: np.ndarray, margin: float, costs: float) -> float:
    """Exact existing sum-margin and 20% reserve constraints, including costs."""
    if not np.isfinite(np.r_[notionals, sides, stress, costs]).all():
        return np.nan
    stressed_margin = float(np.sum(notionals * (1 - sides * stress)) * margin)
    loss = float(notionals @ stress)
    return costs + max(float(notionals.sum()) * margin, (loss + stressed_margin) / .8)


def shock_flags(v: np.ndarray, side: int) -> tuple[bool, bool, bool]:
    if not v[0]:
        return False, False, False
    return bool(v[1 if side > 0 else 2] > 1.5), bool(v[3] > 1.5), bool(v[4] < 1/3 if side > 0 else v[4] > 2/3)


def pattern(flags: tuple[bool, bool, bool]) -> str:
    return "".join(letter for letter, flag in zip("ABC", flags) if flag) or "none"


def local_hold_outcome(engine: VolatilityReplay, daily: np.ndarray, start: int,
                       k: int, product: int, fee: float, horizon: int = 5) -> dict:
    """Original leg to native exit or horizon vs liquidation NOW, no re-entry.

    Native exit fee is included; a surviving horizon leg is hypothetically
    liquidated. Incomplete right-censored holding outcomes are left missing.
    This is not a full-account cash/re-entry-policy counterfactual.
    """
    prior_code = int(daily[k-1, 10+product])
    mult = engine.data[start+k, product, 4]
    immediate = -engine.audit_prices["opening"][start+k, prior_code] * mult * fee
    cumulative = 0.
    worst = 0.
    for t in range(k, min(k+horizon, len(daily))):
        held = bool(daily[t, 14+product])
        cumulative += daily[t, 22+product]
        if not held:
            return dict(hold_minus_exit=cumulative-immediate, adverse_increment=max(0., -worst),
                        maturity=engine.dates[start+t], label_sessions=t-k,
                        ended_native=True, censored=False)
        code = int(daily[t, 10+product])
        # A daily low/high path is not simulated. Audit open and settlement only.
        end_value = engine.audit_prices["ending"][start+t, code] * mult
        settlement = engine.audit_prices["settle"][start+t, code] * mult
        side = daily[t, 14+product]
        terminal_paid = t == len(daily)-1
        marked = cumulative + (end_value*fee if terminal_paid else 0.)
        settle_value = marked + side*(settlement-end_value) - settlement*fee - immediate
        liquidation_value = marked - end_value*fee - immediate
        worst = min(worst, settle_value, liquidation_value)
        if t == k+horizon-1:
            return dict(hold_minus_exit=liquidation_value, adverse_increment=max(0., -worst),
                        maturity=engine.ends[start+t], label_sessions=horizon,
                        ended_native=False, censored=False)
    return dict(hold_minus_exit=np.nan, adverse_increment=np.nan, maturity="",
                label_sessions=np.nan, ended_native=False, censored=True)


def shadow_candidates(engine: VolatilityReplay, tail: np.ndarray, d: int, c: int,
                      side: int, policy: int, equity_open: float, core_open: float,
                      core_code: int, core_mu: float, defense: bool, profile: str) -> list[dict]:
    """All other products, regardless of calendar/native exit; individual gates."""
    config = PROFILES[profile]
    bps = int(config.model_fee == .0006)
    core = engine.data[d, c]
    core_n = core[1] * core[4]
    core_stress = max(.05, 3*core[5])
    roll_cost = (core_open + core_n) * config.friction if core_code != int(core[13]) else 0.
    records = []
    for p in range(4):
        if p == c:
            continue
        r = engine.data[d, p]
        s = -side if defense else (1 if r[7] > r[8] else -1)
        pred = engine.old.evidence[d, p, int(s > 0), bps, int(policy == 3), 3]
        tr = tail[d, c, int(side > 0), p, int(s > 0)]
        n = engine.vol[d, p, 1, 5] * r[4]
        mu = (pred[1] + 2*(config.model_fee-config.friction)) * n
        data_ok = bool(r[0] and np.isfinite([core_mu, mu, n, *tr, pred[2]]).all())
        signal_ok = bool(data_ok and (defense or (
            max(r[7], r[8]) > .45 and abs(r[7]-r[8]) >= .10
            and np.isfinite(pred[0]) and pred[0] >= .60 and pred[1]-.5*pred[2] > 0
            and (policy != 2 or max(r[7], r[8]) >= .60)
            and (policy != 1 or r[11 if s > 0 else 12] >= .55))))
        costs = roll_cost + r[1]*r[4]*config.friction
        required = required_equity(np.array([core_n, r[1]*r[4]]), np.array([side, s]),
                                   np.array([core_stress, max(.05, 3*r[5])]), config.margin, costs)
        funds = bool(r[0] and np.isfinite(required) and equity_open >= required)
        sigma_ok = bool(np.isfinite(tr[2]) and tr[2] <= .05*equity_open)
        es_ok = bool(np.isfinite(tr[:2]).all() and tr[1] <= (.90 if defense else 1.25)*tr[0])
        hold_utility = core_mu-.5*tr[0]
        edge = core_mu+mu-.5*tr[1]-max(0., hold_utility) if defense else mu-.5*max(0., tr[1]-tr[0])
        hurdle = max(.001*equity_open, 6*config.friction*n)
        utility_ok = bool(np.isfinite([edge, hurdle]).all() and edge > hurdle)
        records.append(dict(aux_product=engine.products[p], aux_side=s, role="hedge" if defense else "alpha",
            data_ok=data_ok, signal_ok=signal_ok, funds_ok=funds, sigma_ok=sigma_ok, es_ok=es_ok,
            utility_ok=utility_ok, required_equity=required, equity_open=equity_open,
            funding_gap=max(0., required-equity_open), core_es=tr[0], pair_es=tr[1], pair_2sigma=tr[2],
            predicted_aux_net=mu, utility_edge=edge, probability=pred[0]))
    return records


def register() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(end="20261106", capital=500000, no_strategy_changes=True,
        phase="Mechanism diagnosis only; no new model, threshold search, action-policy backtest or live publication.",
        paths="All290starts, fixed/quarterly one-lot, control/shock_exit/shock_cooldown, three main profiles plus annual2bp sensitivity. Replay original saved causal schedules, reconcile every daily ledger. No retuned historical policy selection.",
        features="Signal-close nominal/equity, stress-reserve surplus/equity, daily sigma, drawdown from observed episode net peak, age, original continuation forecast and A/B/C flags. Actual next-open affordability separately marked as execution diagnostic, not a prior-close predictor.",
        labels="Original leg to native exit or5sessions, including roll/exit fees, relative to immediate liquidation. Open/settlement marked adverse increment, not intraday worst loss. No future re-entry in either local branch. Terminal incomplete labels missing; future labels not fed to rules. Actual full-account outcomes remain existing paired results.",
        gates="On every prior-held baseline state, all other products, alpha when healthy/hedge when defensive, independent signal/funding/2sigma/ES/utility flags. Calendar and native-exit priority separate. Removing a gate is static feasibility diagnostic, NOT backtested profit under the altered rule.",
        events="Deduplicate by market date,product,direction,original entry,policy within style/profile; same-date states averaged before risk grouping. Account counts separate from unique date and month counts; no iid significance claims. Observed episodes with differing exits remain distinct but share market events.",
        bins="Prespecified physical nominal/equity bins <=2,2-3,3-4,>4 and reserve surplus/equity <=0,0-.1,.1-.2,>.2. No optimized split points. Diagnose entire2022+ and each year, long/short and profile. No model fit using these retrospective groups.",
        recovery="Identify actual cooldown intervals, release date, first subsequent same-product/any-product trades; blocked pre-evidence candidates kept distinct from fully qualified signals. Compare same-start shock-only trades that occur during cooldown as descriptive different-path exposure, not matched-state causal labels.",
        controls="Preserve original annual,continuous,122/244window comparisons from today review. Reused history, not freshOOT; daily model no intraday margin or lock-limit simulation.")
    content = json.dumps(protocol, ensure_ascii=False, indent=2)
    path = OUT / "protocol.json"
    if path.exists() and path.read_text() != content:
        raise RuntimeError("Diagnostic protocol already frozen")
    path.write_text(content)
    (OUT / "input_hashes.json").write_bytes((SOURCE / "input_hashes.json").read_bytes())


def schedule_for(engine: VolatilityReplay, choices: pd.DataFrame) -> np.ndarray:
    schedule = np.zeros(len(engine.dates), dtype=np.int32)
    for r in choices.sort_values("date").itertuples():
        assert r.cutoff < r.date
        schedule[engine.index[r.date]:] = POLICIES.index(r.selected)
    return schedule


def analyze_control(engine: VolatilityReplay, tail: np.ndarray, daily: np.ndarray,
                    index: int, schedule: np.ndarray, fields: dict) -> tuple[list, list, list]:
    held, candidates, entries = [], [], []
    profile = fields["profile"]; config = PROFILES[profile]
    bps = int(config.model_fee == .0006)
    # Episode cumulative PnL is marked to each upcoming open in the existing engine.
    episode_pnl = np.zeros(4); episode_peak = np.zeros(4)
    for k, row in enumerate(daily):
        d = index+k
        signal_date = engine.replay.groups[d][0].trade_date
        equity = 500000. if k == 0 else daily[k-1, 1]
        prior = np.zeros(4) if k == 0 else daily[k-1, 14:18]
        for c in np.flatnonzero(prior):
            side = int(prior[c]); code = int(daily[k-1, 10+c]); opened = int(daily[k-1, 30+c])
            mult = engine.data[d, c, 4]
            current_open = engine.audit_prices["opening"][d, code]*mult
            v = engine.vol[d, c, 0]
            nominal = engine.old.close[d, code]*mult
            equity_signal = equity-side*(current_open-nominal)
            assert np.isfinite(equity_signal) and equity_signal > 0
            state = engine.old.forecast[opened, d-opened, c, bps]
            mu = state[0]*state[3]
            flags = shock_flags(v, side)
            weak = bool(np.isfinite(state[0]) and state[0] <= 0)
            defense = weak or sum(flags) >= 2
            sigma = engine.data[d, c, 5]
            stress = max(.05, 3*sigma)
            required = required_equity(np.array([nominal]), np.array([side]), np.array([stress]), config.margin, 0.)
            signal_pnl = episode_pnl[c]-side*(current_open-nominal)-nominal*config.friction
            episode_peak[c] = max(episode_peak[c], signal_pnl)
            native_exit = not bool(row[14+c])
            rec = dict(**fields, date=engine.dates[d], signal_date=signal_date,
                product=engine.products[c], side=side, original_entry=engine.dates[opened],
                policy=POLICIES[int(schedule[d])], equity_signal=equity_signal,
                nominal_equity=nominal/equity_signal, reserve_surplus_ratio=.8*(equity_signal-required)/equity_signal,
                sigma=sigma, age=d-opened, signal_net_pnl=signal_pnl,
                giveback_ratio=(episode_peak[c]-signal_pnl)/equity_signal,
                forecast_net=mu, weak=weak, defense=defense, shock=sum(flags)>=2,
                pattern=pattern(flags), gk_ratio=v[3], gap_ratio=v[6],
                calendar=bool(engine.old.calendar[d]), native_exit=native_exit, exit_reason=int(row[18+c]) if native_exit else 0)
            outcome = local_hold_outcome(engine, daily, index, k, c, config.friction)
            rec.update(outcome)
            rec["hold_increment_equity"] = outcome["hold_minus_exit"]/equity_signal
            rec["adverse_increment_equity"] = outcome["adverse_increment"]/equity_signal
            held.append(rec)
            # Shadow all three other products even when calendar/native exit blocks them.
            for candidate in shadow_candidates(engine, tail, d, c, side, int(schedule[d]), equity,
                    current_open, code, mu, defense, profile):
                candidates.append({key: rec[key] for key in ("start", "style", "profile", "date", "signal_date", "product", "side", "original_entry", "policy", "calendar", "native_exit", "defense")}|candidate)
        for p in range(4):
            if row[18+p] == 1:
                episode_pnl[p] = 0.; episode_peak[p] = 0.
                s = row[14+p]; r = engine.data[d, p]
                n = engine.vol[d, p, 1, 5]*r[4]
                needed = required_equity(np.array([n]), np.array([s]), np.array([max(.05, 3*r[5])]), config.margin, n*config.friction)
                entries.append(dict(**fields, entry=engine.dates[d], signal_date=signal_date, product=engine.products[p], direction=s,
                    equity_open=equity, nominal_equity=n/equity, reserve_surplus_ratio=.8*(equity-needed)/equity,
                    sigma=r[5], policy=POLICIES[int(schedule[d])]))
            if row[14+p] or prior[p]:
                episode_pnl[p] += row[22+p]
    return held, candidates, entries


def cooldown_records(engine: VolatilityReplay, daily: np.ndarray, events: np.ndarray,
                     index: int, trades: pd.DataFrame, fields: dict) -> list[dict]:
    records = []
    for k, p in np.argwhere(events[:, :, 0] > 0):
        assert k > 0
        direction = int(daily[k-1, 14+p]); opened = int(daily[k-1, 30+p])
        ends = np.flatnonzero(events[k+1:, p, 3] == 0)
        release = k+1+int(ends[0]) if len(ends) else None
        stop = release if release is not None else len(daily)
        date = engine.dates[index+k]
        later = trades[trades.entry.gt(date)].sort_values("entry")
        same = later[later["product"].eq(engine.products[p])]
        v = engine.vol[index+k, p, 0]
        rec = dict(**fields, date=date, signal_date=engine.replay.groups[index+k][0].trade_date,
            product=engine.products[p], side=direction, original_entry=engine.dates[opened],
            pattern=pattern(shock_flags(v, direction)), gap_ratio=v[6],
            release=engine.dates[index+release] if release is not None else "",
            cold_sessions=stop-k, release_censored=release is None,
            pre_evidence_blocks=int(events[k:stop, p, 4].sum()),
            first_any_entry=later.entry.iloc[0] if len(later) else "",
            first_same_entry=same.entry.iloc[0] if len(same) else "",
            first_same_pnl=float(same.pnl.iloc[0]) if len(same) else np.nan,
            first_same_exit=same.exit.iloc[0] if len(same) else "")
        if len(same):
            rec["same_entry_wait"] = engine.index[same.entry.iloc[0]]-(index+k)
            assert release is not None and same.entry.iloc[0] >= rec["release"]
        records.append(rec)
    return records


def main() -> None:
    register()
    print("Building frozen inputs", flush=True)
    engine = VolatilityReplay()
    inputs = (engine.vol, engine.vol_features, engine.coverage)
    engines = {o: VolatilityReplay(o, engine, inputs) for o in OVERLAYS}
    tail = np.load(ROOT / "auxiliary_roles/tail_scenarios.npy")
    assert tail.shape == (len(engine.dates), 4, 2, 4, 2, 3)
    choices = pd.read_csv(SOURCE / "selection.csv", dtype=DATE_TYPES)
    choices = choices[choices.base.isin(["fixed_one", "rolling_one"]) & choices.overlay.isin(OVERLAYS)]
    choice_map = {key: g for key, g in choices.groupby(["start", "strategy", "profile"])}
    summary = pd.read_csv(SOURCE / "summary.csv", dtype=DATE_TYPES)
    accounts = summary[summary.window.eq("to_latest") & summary.base.isin(["fixed_one", "rolling_one"]) & summary.overlay.isin(OVERLAYS)]
    all_trades = pd.read_csv(SOURCE / "trades.csv", dtype=DATE_TYPES)
    trade_map = {key: g for key, g in all_trades.groupby(["start", "strategy", "profile"])}
    checks = dict(accounts=0, ledger_parity=0, max_cash_error=0., held_states=0, shadow_candidates=0,
                  causal_feature_dates=True, diagnostic_only=True, schedule_source="frozen original schedules; no new selection")
    for year, group in accounts.groupby(accounts.start.str[:4], sort=True):
        held = []; candidates = []; entries = []; recovery = []
        for number, row in enumerate(group.itertuples(), 1):
            key = (row.start, row.strategy, row.profile)
            i = next(j for j, date in enumerate(engine.dates) if date >= row.start)
            schedule = schedule_for(engine, choice_map.get(key, pd.DataFrame(columns=["date", "cutoff", "selected"])))
            e = engines[row.overlay]; config = PROFILES[row.profile]
            _, d = e.run(i, len(e.dates)-i, "base", config, trace=True, schedule=schedule)
            events = e.last_events
            old = pd.read_parquet(SOURCE / year / "ledgers" / f"{row.start}_{row.strategy}_{row.profile}.parquet")
            np.testing.assert_allclose(d[:, [0, 1, 2, 3, 8]], old[["pnl", "equity", "gross_lots", "fees", "margin_buffer"]], rtol=0, atol=1e-6)
            checks["max_cash_error"] = max(checks["max_cash_error"], e.audit(i, d, config))
            checks["accounts"] += 1; checks["ledger_parity"] += 1
            fields = dict(start=row.start, style=row.base.split("_")[0], profile=row.profile)
            if row.overlay == "control":
                h, c, en = analyze_control(e, tail, d, i, schedule, fields)
                held.extend(h); candidates.extend(c); entries.extend(en)
            elif row.overlay == "shock_cooldown":
                trades = trade_map.get(key, pd.DataFrame(columns=all_trades.columns))
                recovery.extend(cooldown_records(e, d, events, i, trades, fields))
            if number % 120 == 0:
                print(year, number, "/", len(group), "paths reconciled", flush=True)
        for name, rows in (("held_states", held), ("shadow_candidates", candidates), ("entries", entries), ("recovery", recovery)):
            frame = pd.DataFrame(rows)
            if "signal_date" in frame:
                execution = frame["entry"] if name == "entries" else frame["date"]
                assert frame.signal_date.lt(execution).all()
            frame.to_parquet(OUT / f"{name}_{year}.parquet", index=False)
        checks["held_states"] += len(held); checks["shadow_candidates"] += len(candidates)
        (OUT / "progress.json").write_text(json.dumps(checks, indent=2))
        print("finished", year, "states", len(held), "candidates", len(candidates), flush=True)
    for record in json.loads((OUT / "input_hashes.json").read_text()):
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
    checks["input_hashes_unchanged"] = True
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    main()
