"""Matched effects, opportunity costs and startup tails of the EWMA/GK exits."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_index_futures_volatility_exits import OUT,BASES,MAIN
from index_futures_volatility import OVERLAYS

BASE_LABELS={"fixed_one":"固定一手","fixed_risk":"固定双品种风险预算",
             "rolling_one":"季度一手","rolling_risk":"季度双品种风险预算"}
OVERLAY_LABELS={"control":"原方案","profit_only":"只止盈","shock_exit":"异常退出","shock_cooldown":"异常退出＋冷却"}


def label(strategy):
    base,overlay=strategy.split("__")
    return f"{BASE_LABELS[base]}／{OVERLAY_LABELS[overlay]}"


def pct(value):return f"{value:.2%}" if pd.notna(value) else "—"


def table(lines,headers,rows):
    lines.extend(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
    lines.append("")


def main():
    dates={k:str for k in ("start","end","entry","exit","date","cutoff","cohort","original_entry","signal_date")}
    d=pd.read_csv(OUT/"summary.csv",dtype=dates);d["start_year"]=d.start.str[:4]
    trades=pd.read_csv(OUT/"trades.csv",dtype=dates)
    events=pd.read_csv(OUT/"exit_events.csv",dtype=dates)
    decisions=pd.read_csv(OUT/"selection.csv",dtype=dates)
    audit=pd.read_csv(OUT/"selection_audit.csv",dtype={**dates,"last_history_end":str})
    assert decisions.cutoff.lt(decisions.date).all() and audit.last_history_end.le(audit.cutoff).all()
    linked=decisions.merge(audit.drop_duplicates(["validation_id","policy"]),left_on=["validation_id","selected"],
        right_on=["validation_id","policy"],suffixes=("","_audit"),how="left",validate="many_to_one")
    assert linked.validation_capital.notna().all() and linked.cutoff.eq(linked.cutoff_audit).all()
    np.testing.assert_allclose(linked.equity,linked.validation_capital,rtol=0,atol=1e-6)
    keys=["start","profile","window","end"]
    measures=["total_return","max_drawdown","sharpe","flat_ratio","fees"]
    pairs=[]
    for base in BASES:
        control=d[d.base.eq(base)&d.overlay.eq("control")][keys+measures]
        pair=d[d.base.eq(base)].merge(control,on=keys,suffixes=("","_baseline"),validate="many_to_one")
        pair["comparison"]="same_base"
        for m in measures:pair[f"delta_{m}"]=pair[m]-pair[f"{m}_baseline"]
        pairs.append(pair)
    control=d[d.strategy.eq("rolling_one__control")][keys+measures]
    pair=d.merge(control,on=keys,suffixes=("","_baseline"),validate="many_to_one");pair["comparison"]="original_rolling_one"
    for m in measures:pair[f"delta_{m}"]=pair[m]-pair[f"{m}_baseline"]
    pairs.append(pair)
    pairs=pd.concat(pairs,ignore_index=True);pairs.to_csv(OUT/"paired.csv",index=False)
    grouped=[]
    for key,g in d[d.window.isin(["sessions_122","sessions_244"])].groupby(["strategy","profile","window"]):
        for kind,part in [("all",g),*list(g.groupby("start_kind"))]:
            for year,s in [("all",part),*list(part.groupby("start_year"))]:
                grouped.append(dict(zip(["strategy","profile","window"],key),start_kind=kind,start_year=year,
                    accounts=len(s),median_return=s.total_return.median(),p10_return=s.total_return.quantile(.1),
                    worst_return=s.total_return.min(),worst_drawdown=s.max_drawdown.min(),
                    median_sharpe=s.sharpe.median(),positive_ratio=s.total_return.gt(0).mean(),
                    median_flat=s.flat_ratio.median(),median_blocked=s.blocked_ratio.median()))
    stability=pd.DataFrame(grouped);stability.to_csv(OUT/"window_stability.csv",index=False)
    within=[]
    for key,g in d[d.window.isin(["sessions_122","sessions_244"])].groupby(["strategy","profile","window","cohort"]):
        if len(g)!=5:continue
        within.append(dict(zip(["strategy","profile","window","cohort"],key),
            return_range=g.total_return.max()-g.total_return.min(),worst_return=g.total_return.min(),
            worst_drawdown=g.max_drawdown.min(),first_entries=g.first_entry.nunique(dropna=False)))
    within=pd.DataFrame(within);within.to_csv(OUT/"within_month_dispersion.csv",index=False)
    dispersion=within.groupby(["strategy","profile","window"]).agg(months=("cohort","size"),
        median_range=("return_range","median"),p90_range=("return_range",lambda x:x.quantile(.9)),
        worst_range=("return_range","max"),first_entry_disagreement=("first_entries",lambda x:x.gt(1).mean())).reset_index()
    dispersion.to_csv(OUT/"dispersion_summary.csv",index=False)
    worst=[]
    for key,g in d[d.window.isin(["sessions_122","sessions_244"])].groupby(["strategy","profile","window"]):
        for metric in ("total_return","max_drawdown"):
            row=g.loc[g[metric].idxmin()].to_dict();row["worst_by"]=metric;worst.append(row)
    worst=pd.DataFrame(worst);worst.to_csv(OUT/"worst_starts.csv",index=False)
    # Match actual overlay exits to their actual completed leg, then to a
    # control leg with identical start/product/direction. Future data is ONLY
    # used for retrospective attribution, never for an execution decision.
    event_keys=["start","profile","strategy","product","direction","original_entry","date"]
    actual=trades.rename(columns={"entry":"original_entry","exit":"date","pnl":"actual_leg_pnl"})
    ev=events.merge(actual[event_keys+["actual_leg_pnl"]],on=event_keys,how="left",validate="one_to_one")
    assert ev.actual_leg_pnl.notna().all()
    match_keys=["start","profile","base","product","direction","original_entry"]
    baseline=trades[trades.overlay.eq("control")].rename(columns={"entry":"original_entry","exit":"control_exit","pnl":"control_pnl"})
    ev=ev.merge(baseline[match_keys+["control_exit","control_pnl"]],on=match_keys,how="left",validate="many_to_one")
    ev["matched_later_exit"]=ev.control_exit.notna()&ev.control_exit.gt(ev.date)
    ev["later_net_pnl"]=np.where(ev.matched_later_exit,ev.control_pnl-ev.actual_leg_pnl,np.nan)
    ev["forgone_profit"]=ev.later_net_pnl.clip(lower=0)
    ev["avoided_loss"]=(-ev.later_net_pnl).clip(lower=0)
    ev.to_csv(OUT/"exit_attribution.csv",index=False)
    attr=ev.groupby(["start","profile","strategy"]).agg(exits=("date","size"),
        matched_exits=("matched_later_exit","sum"),forgone_profit=("forgone_profit","sum"),
        avoided_loss=("avoided_loss","sum"),realized_loss_exits=("actual_leg_pnl",lambda x:x.lt(0).sum()),
        profitable_signal_exits=("signal_net_pnl",lambda x:x.gt(0).sum())).reset_index()
    attr["net_avoided_loss"]=attr.avoided_loss-attr.forgone_profit
    attr.to_csv(OUT/"attribution_summary.csv",index=False)
    acceptance=[]
    for strategy in d.loc[d.overlay.ne("control"),"strategy"].unique():
        for profile in MAIN[:2]:
            s=pair[pair.strategy.eq(strategy)&pair.profile.eq(profile)]
            for year in ("2025","2026"):
                r=s[s.window.eq("single_year")&s.start_year.eq(year)].iloc[0]
                for m in ("total_return","max_drawdown"):
                    acceptance.append(dict(strategy=strategy,profile=profile,check=f"{year}_{m}",passed=bool(r[f"delta_{m}"]>=-1e-10)))
            for window in ("sessions_122","sessions_244"):
                z=stability[stability.profile.eq(profile)&stability.window.eq(window)&stability.start_kind.eq("monthly")&stability.start_year.eq("all")].set_index("strategy")
                for m in ("median_return","p10_return","worst_drawdown"):
                    acceptance.append(dict(strategy=strategy,profile=profile,check=f"{window}_{m}",passed=bool(z.loc[strategy,m]>=z.loc["rolling_one__control",m]-1e-10)))
        s=pair[pair.strategy.eq(strategy)&pair.profile.eq("quote_slip2_m15")&pair.window.eq("single_year")&pair.start_year.isin(["2025","2026"])]
        acceptance.append(dict(strategy=strategy,profile="quote_slip2_m15",check="recent_sensitivity",passed=bool((s.delta_total_return.ge(-1e-10)&s.delta_max_drawdown.ge(-1e-10)).all())))
        s=pair[pair.strategy.eq(strategy)&pair.profile.eq(MAIN[0])&pair.window.eq("single_year")&pair.start_year.isin(["2025","2026"])]
        acceptance.append(dict(strategy=strategy,profile=MAIN[0],check="strict_recent_return",passed=bool(s.delta_total_return.gt(1e-10).any())))
    acceptance=pd.DataFrame(acceptance);acceptance.to_csv(OUT/"acceptance.csv",index=False)
    checks=json.loads((OUT/"engine_checks.json").read_text())
    year_checks=[json.loads((OUT/str(y)/"checks.json").read_text()) for y in range(2022,2027)]
    checks.update(accounts=int(d.window.eq("to_latest").sum()),distinct_starts=d.start.nunique(),
        control_parity=sum(c["control_parity"] for c in year_checks),max_cash_error=max(c["max_cash_error"] for c in year_checks),
        selection_decisions=len(decisions),historical_policy_scores=len(audit),actual_equity_validation_matches=True,
        forced_accounts=int(d.loc[d.window.eq("to_latest"),"forced"].gt(0).sum()),
        settlement_breach_accounts=int(d.loc[d.window.eq("to_latest"),"settlement_breaches"].gt(0).sum()))
    for record in json.loads((OUT/"input_hashes.json").read_text()):
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()==record["sha256"]
    checks["input_hashes_unchanged"]=True
    (OUT/"checks.json").write_text(json.dumps(checks,indent=2))
    root=Path(__file__).resolve().parents[2]
    sources=[Path(__file__),Path(__file__).with_name("evaluate_index_futures_volatility_exits.py"),Path(__file__).with_name("index_futures_volatility.py"),Path(__file__).with_name("index_futures_portfolio_fast.cpp")]
    (OUT/"code_hashes.json").write_text(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2))
    a=acceptance.groupby("strategy").passed.agg(["sum","count","all"])
    lines=["# 股指期货：EWMA/GK异常退出与恢复控制", "",
        "历史冻结至2026-11-06，2026非完整年度。50万元、不补资；每品种同时最多一手、风险预算组合最多两个品种。四种退出规则分别接固定一手、固定双品种风险预算、季度一手、季度双品种风险预算。原方案及原页面默认完整保留。", "",
        "## 预先固定规则", "",
        "EWMA alpha=2/21，以20个连续同合约日对数收益平方的均值初始化，之后递推。信号日K线使用截至前一日的EWMA日波动率，不把当天异常同时放进分母。实际持仓合约OHLC计算GK、高点回落/低点反弹与收盘水位，换月不拼接价格。",
        "多头：ln(H/C)/sigma>1.5、GK/sigma>1.5、水位<1/3；空头：ln(C/L)/sigma>1.5、GK/sigma>1.5、水位>2/3；三项满足两项。只止盈要求上一收盘扣已付费及假设平仓费后的该笔净收益>0；异常退出无盈亏条件。收盘确认、下一开盘执行，不能在高点或已知收盘价逃顶。",
        "冷却组在异常退出后阻止该品种双向再入场，连续两次有效收盘GK/sigma<1且绝对隔夜跳空/sigma<1才恢复，再满足原全局5日入场日历及模型。缺数据/一字线不算恢复，无固定时间强制解禁。启动时没有假设旧持仓/旧退出，冷却初始为空；这仍可能产生不同启动状态。",
        "GK不包含隔夜跳空风险，跳空只用于恢复与诊断，没有偷偷添加第四项退出条件。日线不能证明锁板时一定成交。历史不足/缺失/零振幅时不触发新退出，仍保留原退出和资金检查。",
        "季度政策选择在每个退出规则内部重做：过去36个月已结束122/244日窗口、实际账户权益、12个月近期权重、原切换成本和优势门槛。没有从未来选择最优退出规则，也没有改变预测因子、模型系数或标签。", "",
        "## 2022年以来逐年独立50万元", "", "每格为收益 / 最大回撤（负数）；各年重新启动，不能串成持续账户。主报价为每边万分之0.2536＋1bp滑点，15%/25%客户保证金；年度另测2bp滑点，保留原6bp/25%情景。报价应用于历史和四品种是研究假设。", ""]
    for profile in (*MAIN,"quote_slip2_m15"):
        lines.extend([f"### {profile}",""])
        s=d[d.profile.eq(profile)&d.window.eq("single_year")]
        table(lines,["策略",*map(str,range(2022,2027))],[(label(k),*[f"{pct(g[g.start_year.eq(str(y))].iloc[0].total_return)} / {pct(g[g.start_year.eq(str(y))].iloc[0].max_drawdown)}" for y in range(2022,2027)]) for k,g in s.groupby("strategy",sort=False)])
    for profile in MAIN:
        lines.extend([f"## {profile}：各年启动累计至共同末日", "", "持续账户不重置余额，不是2022起截断至各年年末。", ""])
        s=d[d.profile.eq(profile)&d.window.eq("to_latest")&d.annual]
        table(lines,["策略","启动年","累计收益","最大回撤","异常退出数","双品种天数","空仓比例"],[(label(r.strategy),r.start_year,pct(r.total_return),pct(r.max_drawdown),r.overlay_exits,r.two_product_days,pct(r.flat_ratio)) for r in s.itertuples()])
    annual=pd.read_csv(OUT/"annual_marked.csv",dtype={"start":str,"year":str})
    lines.extend(["## 2025启动持续账户：逐年盯市", "", "收益分母为该年初实际权益，交易胜率按完成腿计。", ""])
    s=annual[annual.start.eq("20250101")&annual.side.eq("all")&annual.profile.isin(MAIN[:2])]
    table(lines,["策略","情景","年份","当年收益","当年回撤","腿数","腿胜率"],[(label(r.strategy),r.profile,r.year,pct(r.total_return),pct(r.max_drawdown),r.trades,pct(r.win_rate)) for r in s.itertuples()])
    lines.extend(["## 等长窗口及起点年份分层", "", "58个月度起点及每月随后4个交易日，共290起点。完整122/244日窗口；不足窗口不补零。窗口高度重叠，描述统计不是独立样本置信区间。", ""])
    for profile in MAIN:
        for kind in ("all","monthly"):
            lines.extend([f"### {profile} / {kind}",""])
            s=stability[stability.profile.eq(profile)&stability.start_kind.eq(kind)&stability.start_year.eq("all")]
            table(lines,["策略","窗口","数量","收益中位数","P10","最差收益","最差回撤","空仓中位数"],[(label(r.strategy),r.window,r.accounts,pct(r.median_return),pct(r.p10_return),pct(r.worst_return),pct(r.worst_drawdown),pct(r.median_flat)) for r in s.itertuples()])
    lines.extend(["### 季度线按启动年份分层",""])
    s=stability[stability.profile.isin(MAIN[:2])&stability.start_kind.eq("all")&stability.start_year.ne("all")&stability.strategy.str.startswith("rolling")]
    table(lines,["策略","情景","启动年","窗口","数量","中位数","P10","最差回撤"],[(label(r.strategy),r.profile,r.start_year,r.window,r.accounts,pct(r.median_return),pct(r.p10_return),pct(r.worst_drawdown)) for r in s.itertuples()])
    lines.extend(["## 相邻起点收益差", "", "同月五起点都具备完整窗口时统计，最大−最小为百分点差；结束日期也平移，不能全算模型不稳定。", ""])
    s=dispersion[dispersion.profile.isin(MAIN[:2])]
    table(lines,["策略","情景","窗口","月份数","收益差中位数","P90","最大差"],[(label(r.strategy),r.profile,r.window,r.months,pct(r.median_range),pct(r.p90_range),pct(r.worst_range)) for r in s.itertuples()])
    lines.extend(["## 所有起点的尾部，不能只看原最差账户", ""])
    s=worst[worst.profile.isin(MAIN[:2])]
    table(lines,["策略","情景","窗口","最差口径","起点","收益","回撤","空仓","资金阻断"],[(label(r.strategy),r.profile,r.window,r.worst_by,r.start,pct(r.total_return),pct(r.max_drawdown),pct(r.flat_ratio),pct(r.blocked_ratio)) for r in s.itertuples()])
    lines.extend(["## 原2026年5月尾部账户：同起点对照", ""])
    s=d[d.start.eq("20260501")&d.profile.isin(MAIN[:2])&d.window.eq("sessions_122")&d.base.eq("rolling_one")]
    table(lines,["规则","情景","收益","最大回撤","异常退出次数","冷却阻断候选次数","空仓比例"],[(OVERLAY_LABELS[r.overlay],r.profile,pct(r.total_return),pct(r.max_drawdown),r.overlay_exits,r.cooldown_signal_blocks,pct(r.flat_ratio)) for r in s.itertuples()])
    cases=trades[trades.start.eq("20260501")&trades.profile.eq(MAIN[0])&trades.base.eq("rolling_one")]
    cases.to_csv(OUT/"may2026_trades.csv",index=False)
    table(lines,["规则","开仓","平仓","品种","方向","净盈亏元"],[(OVERLAY_LABELS[r.overlay],r.entry,r.exit,r.product,r.side,f"{r.pnl:,.2f}") for r in cases.itertuples()])
    lines.extend(["## 提前退出：错失盈利与避免亏损", "",
        "只匹配同账户、同品种、同方向、同入场日期且原方案更晚退出的交易。原交易净收益−提前退出净收益：正数是错失盈利，负数是避免亏损。未匹配路径不强行归因；这里的未来收益只做事后解释，绝不进入决策。新入场机会、资金路径和季度政策变化未包含在这项局部归因里，不能把它当作整个策略收益差。", ""])
    s=attr[attr.start.isin(["20250101","20260101"])&attr.profile.isin(MAIN[:2])]
    table(lines,["策略","情景","启动年","异常退出","匹配更晚退出","错失盈利元","避免亏损元","实际亏损退出数"],[(label(r.strategy),r.profile,r.start[:4],r.exits,r.matched_exits,f"{r.forgone_profit:,.0f}",f"{r.avoided_loss:,.0f}",r.realized_loss_exits) for r in s.itertuples()])
    lines.extend(["## 原升级门槛复核", "", "沿用22项近年收益/回撤、15%/25%保证金、月度等长窗口和滑点敏感性标准；不因结果改标准。另保留同策略基准成对差额paired.csv。", ""])
    table(lines,["策略","通过/总数","全部通过"],[(label(k),f"{r['sum']}/{r['count']}",str(r['all'])) for k,r in a.iterrows()])
    lines.extend(["## 验证与限制", "",f"`{json.dumps(checks,ensure_ascii=False)}`", "",
        "所有原方案控制账户逐日匹配上轮冻结账本，所有新账户按原始合约开盘/结算价独立核算现金、手续费、换月和两腿上限。完整与截短回放的已发生选择一致；选策略的历史验证资本与实际权益一致。合成测试覆盖未来数据变更、下一开盘跳空不影响前收盘盈利判定、同合约波动、暖启动、缺失、空头对称和冷却恢复。",
        "这是反复使用的旧历史，不是新OOT。原季度预测保持冻结，本轮没有将新退出路径重新定义为训练标签；标签与新退出不完全匹配也是后续独立研究方向。若以后尝试模型因子或新label，须重新执行成熟标签和滚动训练审计，不能仅按本次最差亏损调参。",
        "GK不覆盖隔夜跳空；日线成交假设不覆盖锁板、盘口和盘中强平。资金不违约不等于本金回撤可接受。冷却初始状态、错过第一笔行情与整数手数仍会造成启动差异。", "",
        "产物：summary.csv、annual_marked.csv、window_stability.csv、worst_starts.csv、within_month_dispersion.csv、exit_events.csv、exit_attribution.csv、attribution_summary.csv、selection.csv、selection_audit.csv、各年份ledgers/。", ""])
    (OUT/"report.md").write_text("\n".join(lines))
    print(a.to_string());print(json.dumps(checks,indent=2))


if __name__=="__main__":main()
