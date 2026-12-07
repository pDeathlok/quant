"""Descriptive, date-balanced diagnostics; no optimization or promotion."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_futures_mechanism_diagnostics import OUT, SOURCE, ROOT, DATE_TYPES, MAIN


def load_parts(name: str) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(OUT/f"{name}_{y}.parquet") for y in range(2022, 2027)], ignore_index=True)


def percent(value: float) -> str:
    return f"{value:.2%}" if pd.notna(value) else "—"


def table(lines: list[str], headers: list[str], rows: list) -> None:
    lines.extend(["| " + " | ".join(headers) + " |", "|" + "---|"*len(headers)])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def balanced_groups(frame: pd.DataFrame, event_keys: list[str], feature: str,
                    target: str, adverse: str | None = None) -> pd.DataFrame:
    """Within each stratum average replay states per market event, then dates.

    A date can occur in multiple strata. These are associations, not independent
    samples, causal estimates or tradable historical portfolios.
    """
    records = []
    frame = frame[frame[target].notna()].copy()
    frame["loss"] = frame[target] < 0
    frame["market_year"] = frame.date.str[:4]
    for (style, profile, bucket), g in frame.groupby(["style", "profile", feature], observed=True):
        for year, part in [("all", g), *list(g.groupby("market_year"))]:
            agg = {target: "mean", "loss": "mean"}
            if adverse:
                agg[adverse] = "mean"
            events = part.groupby(event_keys, dropna=False).agg(agg).reset_index()
            days = events.groupby("date").agg(agg)
            records.append(dict(style=style, profile=profile, feature=feature, bucket=str(bucket), year=year,
                replay_rows=len(part), market_events=len(events), dates=len(days), months=part.date.str[:6].nunique(),
                mean_outcome=days[target].mean(), p10_date_mean=days[target].quantile(.1),
                loss_fraction=days.loss.mean(), mean_adverse=days[adverse].mean() if adverse else np.nan))
    return pd.DataFrame(records)


def main() -> None:
    states = load_parts("held_states")
    candidates = load_parts("shadow_candidates")
    entries = load_parts("entries")
    recovery = load_parts("recovery")
    print("loaded", len(states), len(candidates), len(entries), len(recovery), flush=True)
    assert states.signal_date.lt(states.date).all()
    assert states.loc[~states.censored, "maturity"].ge(states.loc[~states.censored, "date"]).all()
    event = ["date", "product", "side", "original_entry", "policy"]
    mature = states[~states.native_exit & ~states.censored].copy()
    mature["leverage_bin"] = pd.cut(mature.nominal_equity, [-np.inf, 2, 3, 4, np.inf], labels=["<=2", "2-3", "3-4", ">4"])
    mature["buffer_bin"] = pd.cut(mature.reserve_surplus_ratio, [-np.inf, 0, .1, .2, np.inf], labels=["<=0", "0-.1", ".1-.2", ">.2"])
    stats = pd.concat([balanced_groups(mature, event, f, "hold_increment_equity", "adverse_increment_equity")
                       for f in ("leverage_bin", "buffer_bin", "side", "weak", "pattern")], ignore_index=True)
    stats.to_csv(OUT/"state_risk_groups.csv", index=False)
    trades = pd.read_csv(SOURCE/"trades.csv", dtype=DATE_TYPES)
    trades = trades[trades.base.isin(["fixed_one", "rolling_one"])].copy()
    trades["style"] = trades.base.str.split("_").str[0]
    control = trades[trades.overlay.eq("control")]
    entry_keys = ["start", "profile", "style", "entry", "product", "direction"]
    entries = entries.merge(control[entry_keys+["exit", "pnl", "days"]], on=entry_keys, how="left", validate="one_to_one")
    assert entries.pnl.notna().all()
    entries["date"] = entries.entry
    entries["trade_return_equity"] = entries.pnl/entries.equity_open
    entries["leverage_bin"] = pd.cut(entries.nominal_equity, [-np.inf, 2, 3, 4, np.inf], labels=["<=2", "2-3", "3-4", ">4"])
    entries["buffer_bin"] = pd.cut(entries.reserve_surplus_ratio, [-np.inf, 0, .1, .2, np.inf], labels=["<=0", "0-.1", ".1-.2", ">.2"])
    entries.to_parquet(OUT/"entry_outcomes.parquet", index=False)
    entry_stats = pd.concat([balanced_groups(entries[entries.exit.ne("20261106")], ["date", "product", "direction"], f, "trade_return_equity")
                            for f in ("leverage_bin", "buffer_bin", "direction")], ignore_index=True)
    entry_stats.to_csv(OUT/"entry_risk_groups.csv", index=False)

    # At least one candidate may qualify in a particular account-state. Native
    # exits and calendar are kept separate from independent economic gates.
    candidates["funded_signal"] = candidates.signal_ok & candidates.funds_ok
    candidates["risk_signal"] = candidates.funded_signal & candidates.sigma_ok & candidates.es_ok
    candidates["economic_pass"] = candidates.risk_signal & candidates.utility_ok
    candidates["action_pass"] = candidates.economic_pass & ~candidates.native_exit & candidates.calendar
    candidates["no_calendar_pass"] = candidates.economic_pass & ~candidates.native_exit
    candidates["calendar_only_block"] = candidates.no_calendar_pass & ~candidates.calendar
    candidates["native_exit_only_block"] = candidates.economic_pass & candidates.calendar & candidates.native_exit
    columns = ["data_ok", "signal_ok", "funded_signal", "risk_signal", "economic_pass", "action_pass", "no_calendar_pass", "calendar_only_block", "native_exit_only_block"]
    id_keys = ["start", "style", "profile", "date", "product", "side", "original_entry", "policy", "role", "calendar", "native_exit"]
    days = candidates.groupby(id_keys)[columns].any().reset_index()
    days["market_year"] = days.date.str[:4]
    funnel = []
    for (style, profile, role), g in days.groupby(["style", "profile", "role"]):
        for year, part in [("all", g), *list(g.groupby("market_year"))]:
            for scope, sample in [("all_starts", part), ("same_year_annual_account", part[part.start.eq(year+"0101")])]:
                if year == "all" and scope != "all_starts":
                    continue
                row = dict(style=style, profile=profile, role=role, year=year, scope=scope,
                    prior_held_states=len(sample), market_dates=sample.date.nunique(),
                    calendar_states=int(sample.calendar.sum()), native_exit_states=int(sample.native_exit.sum()))
                for c in columns:
                    row[c+"_states"] = int(sample[c].sum())
                    row[c+"_dates"] = sample.loc[sample[c], "date"].nunique()
                eligible = sample[sample.calendar & ~sample.native_exit]
                for c in ("signal_ok", "funded_signal", "risk_signal", "economic_pass"):
                    row["eligible_"+c] = int(eligible[c].sum())
                funnel.append(row)
    funnel = pd.DataFrame(funnel); funnel.to_csv(OUT/"auxiliary_funnel.csv", index=False)
    # These rates are conditional on a defined signal and surviving native exit,
    # and include noncalendar dates. Multiple gates can fail simultaneously.
    independent = []
    economic = ["funds_ok", "sigma_ok", "es_ok", "utility_ok"]
    for key, g in candidates[candidates.signal_ok & ~candidates.native_exit].groupby(["style", "profile", "role"]):
        for year, s in [("all", g), *list(g.groupby(g.date.str[:4]))]:
            weights = s.groupby(["date", "product", "side", "original_entry", "aux_product", "aux_side"]).size()
            group_keys = ["date", "product", "side", "original_entry", "aux_product", "aux_side"]
            for gate in economic:
                other = [c for c in economic if c != gate]
                tmp = s.assign(sole=(~s[gate]) & s[other].all(axis=1))
                by_date = tmp.groupby(group_keys)[[gate, "sole"]].mean().groupby(level=0).mean()
                independent.append(dict(zip(["style", "profile", "role"], key), year=year, gate=gate,
                    candidate_replays=len(s), market_candidates=len(weights), dates=s.date.nunique(),
                    date_balanced_pass_rate=by_date[gate].mean(), sole_block_rate=by_date.sole.mean()))
    pd.DataFrame(independent).to_csv(OUT/"independent_gate_rates.csv", index=False)
    days.to_parquet(OUT/"shadow_state_funnel.parquet", index=False)

    # Recovery and changed-path opportunity diagnostics, explicitly not causal.
    shock_map = {key: g for key, g in trades[trades.overlay.eq("shock_exit")].groupby(["start", "style", "profile", "product"])}
    overlap = []
    for r in recovery.itertuples():
        g = shock_map.get((r.start, r.style, r.profile, r.product))
        if g is None:
            continue
        stop = r.release or "20261107"
        s = g[g.entry.gt(r.date) & g.entry.lt(stop)]
        overlap.extend(dict(start=r.start, style=r.style, profile=r.profile, cold_exit=r.date,
                            entry=z.entry, exit=z.exit, product=z.product, direction=z.direction, pnl=z.pnl) for z in s.itertuples())
    overlap = pd.DataFrame(overlap)
    if len(overlap):
        overlap = overlap.drop_duplicates(["start", "style", "profile", "entry", "product", "direction"])
    overlap.to_csv(OUT/"shock_trades_during_cooldown.csv", index=False)
    recovery.to_parquet(OUT/"recovery_intervals.parquet", index=False)
    recover_stats = []
    for key, g in recovery.groupby(["style", "profile"]):
        for year, s in [("all", g), *list(g.groupby(g.date.str[:4]))]:
            ev = s.groupby(["date", "product", "side", "original_entry"]).agg(
                cold_sessions=("cold_sessions", "mean"), censored=("release_censored", "mean"),
                waiting=("same_entry_wait", "mean"), block=("pre_evidence_blocks", "mean")).reset_index()
            ds = ev.groupby("date")[["cold_sessions", "censored", "waiting", "block"]].mean()
            # One restored trade can follow several prior cooldowns. Deduplicate
            # by the restored entry date/product before summarizing its outcome.
            restored = s[s.first_same_entry.ne("") & s.first_same_exit.ne("20261106")]
            restored = restored.groupby(["first_same_entry", "product"]).first_same_pnl.mean().reset_index()
            recover_stats.append(dict(zip(["style", "profile"], key), year=year, replay_intervals=len(s),
                events=len(ev), dates=len(ds), median_cold_sessions=ds.cold_sessions.median(),
                mean_unreleased=ds.censored.mean(), median_same_entry_wait=ds.waiting.median(),
                restored_trade_events=len(restored), restored_mean_pnl=restored.first_same_pnl.mean(),
                restored_loss_rate=restored.first_same_pnl.lt(0).mean() if len(restored) else np.nan))
    recover_stats = pd.DataFrame(recover_stats); recover_stats.to_csv(OUT/"recovery_summary.csv", index=False)

    # Prior matched-exit diagnostics, now by trigger pattern. Match rate is
    # included; surviving/matched examples must not stand for all exit events.
    attr = pd.read_csv(SOURCE/"exit_attribution.csv", dtype={**DATE_TYPES, "original_entry": str, "control_exit": str})
    attr = attr[attr.base.isin(["fixed_one", "rolling_one"]) & attr.overlay.isin(["shock_exit", "shock_cooldown"])].copy()
    attr["style"] = attr.base.str.split("_").str[0]
    attr["pattern_group"] = np.where(attr.gk_ratio.gt(1.5), "contains_B", "AC_without_B")
    attr["pnl_saved"] = -attr.later_net_pnl
    exit_stats = []
    for key, g in attr.groupby(["style", "profile", "overlay", "pattern_group"]):
        for year, s in [("all", g), *list(g.groupby(g.date.str[:4]))]:
            ev = s.groupby(["date", "product", "direction", "original_entry"]).agg(
                saved=("pnl_saved", "mean"), matched=("matched_later_exit", "mean")).reset_index()
            ds = ev.groupby("date")[["saved", "matched"]].mean()
            exit_stats.append(dict(zip(["style", "profile", "overlay", "pattern_group"], key), year=year,
                replay_exits=len(s), events=len(ev), dates=len(ds), date_balanced_match_rate=ds.matched.mean(),
                mean_saved_pnl=ds.saved.mean(), dates_with_matched_outcome=int(ds.saved.notna().sum())))
    exit_stats = pd.DataFrame(exit_stats); exit_stats.to_csv(OUT/"exit_pattern_attribution.csv", index=False)

    lines = ["# 第一手风险、退出恢复与第二手可行性诊断", "",
        "历史截止2026-11-06；50万元，不补资。本轮只诊断冻结规则，不训练新模型，不改变日历、阈值、退出或页面默认。", "",
        "全部固定/季度一手、原方案/异常退出/异常退出＋冷却逐日复现；年度新账户、持续账户和等长窗口的收益回撤仍以统一review表为准，本轮不产生新策略净值。", "",
        "## 原方案与风控候选的逐年对照（已有回测，未改规则）", ""]
    prior = ROOT/"review_20261117"
    annual = pd.read_csv(prior/"annual_comparison.csv", dtype={"start": str})
    continuous = pd.read_csv(prior/"continuous_comparison.csv", dtype={"start": str})
    window = pd.read_csv(prior/"common_window_comparison.csv")
    for name, frame in (("annual_reference", annual), ("continuous_reference", continuous), ("window_reference", window)):
        frame.to_csv(OUT/f"{name}.csv", index=False)
    for profile in MAIN[:2]:
        lines.extend([f"### {profile}", "", "每年独立50万元；每格为收益/最大回撤幅度。2026非完整年度。", ""])
        selected = annual[annual.profile.eq(profile) & annual.review_strategy.isin(["原季度一手", "异常退出", "异常退出＋冷却", "增强／对冲／现金选择"])]
        rows = []
        for name, g in selected.groupby("review_strategy", sort=False):
            byyear = g.set_index(g.start.str[:4])
            rows.append([name, *[f"{percent(byyear.loc[str(y), 'total_return'])} / {percent(-byyear.loc[str(y), 'max_drawdown'])}" for y in range(2022, 2027)]])
        table(lines, ["方案", "2022", "2023", "2024", "2025", "2026"], rows)
        lines.extend(["各年启动持续至共同末日，真实权益延续；不能用上表拼接。", ""])
        selected = continuous[continuous.profile.eq(profile) & continuous.start.str.endswith("0101") & continuous.review_strategy.isin(["原季度一手", "异常退出＋冷却"])]
        table(lines, ["方案", "启动年", "累计收益", "最大回撤"], [(r.review_strategy, r.start[:4], percent(r.total_return), percent(-r.max_drawdown)) for r in selected.itertuples()])
    lines.extend(["## 第二手机会漏斗", "",
        "下面是各年独立启动账户、该自然年的季度路径。数值为至少一个其他品种通过的账户持仓日，不是上一轮的候选品种数。经济通过已同时满足信号、资金、2σ、ES和效用门槛。非入场日影子计算不下单；放开日历后的静态机会数不是策略收益。", ""])
    s = funnel[funnel["style"].eq("rolling") & funnel.profile.isin(MAIN[:2]) & funnel.scope.eq("same_year_annual_account")]
    table(lines, ["保证金情景", "年", "用途", "原持仓日", "原退出日", "日历内信号", "日历内资金", "日历内风险", "全部通过", "仅日历阻断"],
        [(r.profile, r.year, r.role, r.prior_held_states, r.native_exit_states, r.eligible_signal_ok,
          r.eligible_funded_signal, r.eligible_risk_signal, r.action_pass_states, r.calendar_only_block_states) for r in s.itertuples()])
    lines.extend(["## 全起点的独立门槛诊断", "", "信号通过、原仓位没有退出的候选；包含非入场日。日期平衡通过率，各门槛独立计算，不能相加为一个顺序漏斗。", ""])
    independent = pd.DataFrame(independent)
    s = independent[independent["style"].eq("rolling") & independent.profile.isin(MAIN[:2]) & independent.year.isin(["all", "2025", "2026"])]
    table(lines, ["情景", "年", "用途", "门槛", "市场日期", "通过率", "唯一阻碍比例"],
          [(r.profile, r.year, r.role, r.gate, r.dates, percent(r.date_balanced_pass_rate), percent(r.sole_block_rate)) for r in s.itertuples()])
    lines.extend(["## 第一手风险分层", "", "局部标签是继续原持仓到原退出或5日，相对立即平仓的扣费增量，不包含之后再入场。已触发原退出的日子不进入该表；日期/事件平衡均值非独立试验结果。权益和缓冲为信号收盘时信息。", ""])
    s = stats[stats["style"].eq("rolling") & stats.profile.isin(MAIN[:2]) & stats.year.isin(["all", "2026"]) & stats.feature.isin(["leverage_bin", "buffer_bin", "weak"])]
    table(lines, ["情景", "年", "因子", "分组", "日期", "平均持有增量/权益", "增量负值比例", "平均不利变化/权益"],
          [(r.profile, r.year, r.feature, r.bucket, r.dates, percent(r.mean_outcome), percent(r.loss_fraction), percent(r.mean_adverse)) for r in s.itertuples()])
    lines.extend(["## A+C与含GK波动放大的退出", "", "只统计同入场且原策略更晚退出的局部差额，正数代表提前退出减少损失/保留收益；必须结合匹配率。未匹配交易、后续新交易和资金路径没有被这个局部差额解释。", ""])
    s = exit_stats[exit_stats["style"].eq("rolling") & exit_stats.profile.isin(MAIN[:2]) & exit_stats.overlay.eq("shock_cooldown") & exit_stats.year.isin(["all", "2025", "2026"])]
    table(lines, ["情景", "年", "触发", "日期", "匹配率", "匹配日期平均局部改善元"],
          [(r.profile, r.year, r.pattern_group, r.dates, percent(r.date_balanced_match_rate), f"{r.mean_saved_pnl:,.0f}") for r in s.itertuples()])
    lines.extend(["## 冷却与恢复", "", "首次恢复交易可以在次年发生，按触发冷却年份归组。多个冷却可能对应同一后续交易，恢复交易另按入场日/品种合并。首个同品种交易之前仍可交易其他品种；它不是全账户空仓时间。", ""])
    s = recover_stats[recover_stats["style"].eq("rolling") & recover_stats.profile.isin(MAIN[:2]) & recover_stats.year.isin(["all", "2025", "2026"])]
    table(lines, ["情景", "触发年", "冷却日期", "冷却天数中位", "同品种入场等待中位", "恢复交易事件", "恢复交易亏损比例"],
          [(r.profile, r.year, r.dates, f"{r.median_cold_sessions:.1f}", f"{r.median_same_entry_wait:.1f}", r.restored_trade_events, percent(r.restored_loss_rate)) for r in s.itertuples()])
    lines.extend(["## 边界与下一步", "",
        "信号收盘特征与下一开盘执行检查分开。独立门槛按完整候选计算，不能将当前规则未执行的动作当成已有策略收益。原始3个辅助开仓事件之外，本轮没有新增真实回测辅助成交。",
        "资金、波动和亏损相关不等于可预测或可通过过滤提高收益。当前风险分层是描述统计；同一日期可落入多个不同权益分组，重叠状态/收益不独立。不据此选择最佳阈值。",
        "持有相对退出标签只比较已有腿，是诊断标签，现金分支没有再入场。后续若训练持有/退出/恢复模型，必须补齐完整账户分支和成熟标签，不能直接把这里的局部改善当作监督目标的全部价值。",
        "shock_trades_during_cooldown.csv描述不冷却账户在冷却时段出现的交易，两条账户权益/政策/持仓不同，不是同状态可执行反事实；禁止把其盈亏直接加到冷却策略净值。",
        "继续保留原方案、EWMA退出/冷却及现金退出；先固定再滚动，逐年单年、累计、持续账户及122/244日、近两年、高保证金和最差起点都要报告。历史已反复研究，不是新的OOT。", ""])
    checks = json.loads((OUT/"checks.json").read_text())
    checks.update(mature_nonexit_states=len(mature), unique_held_market_dates=states.date.nunique(),
                  entry_rows=len(entries), cooldown_rows=len(recovery), future_labels_not_used_for_gates=True)
    audit_path = OUT/"shadow_gate_audit.json"
    if audit_path.exists():
        checks["shadow_gate_audit"] = json.loads(audit_path.read_text())
    (OUT/"checks.json").write_text(json.dumps(checks, indent=2))
    files = [Path(__file__), Path(__file__).with_name("index_futures_mechanism_diagnostics.py"), Path(__file__).with_name("audit_index_futures_mechanisms.py")]
    (OUT/"code_hashes.json").write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, indent=2))
    lines.extend(["## 核对", "", "```json", json.dumps(checks, ensure_ascii=False, indent=2), "```", ""])
    (OUT/"report.md").write_text("\n".join(lines))
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    main()
