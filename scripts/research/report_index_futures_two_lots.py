"""Publish matched one/two-lot evidence without selecting a new live policy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_index_futures_two_lots import OUT, PROFILES, MAIN


def pct(value):
    return f"{value:.2%}" if pd.notna(value) else "—"


def table(lines,headers,rows):
    lines.extend(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
    lines.append("")


def main():
    summary=pd.read_csv(OUT/"summary.csv",dtype={"start":str,"end":str})
    annual=pd.read_csv(OUT/"annual_marked.csv",dtype={"start":str,"year":str})
    decisions=pd.read_csv(OUT/"selection.csv",dtype={"date":str,"cutoff":str})
    audits=pd.read_csv(OUT/"selection_audit.csv",dtype={"cutoff":str,"last_history_end":str})
    assert decisions.cutoff.lt(decisions.date).all()
    assert audits.last_history_end.le(audits.cutoff).all()
    summary["start_year"]=summary.start.str[:4]
    summary["calmar"]=summary.annual_return/(-summary.max_drawdown).replace(0,np.nan)
    keys=["start","start_kind","phase","annual","profile","style","window","end","start_year"]
    measures=["total_return","max_drawdown","sharpe","calmar","win_rate","two_lot_days",
              "forced","settlement_breaches","blocked_ratio","flat_ratio","min_margin_buffer",
              "trades","fees","positive_month_ratio","max_underwater_sessions"]
    paired=summary[summary.cap.eq(1)][keys+measures].merge(
        summary[summary.cap.eq(2)][keys+measures],on=keys,suffixes=("_1","_2"),validate="one_to_one")
    for measure in ("total_return","max_drawdown","sharpe","calmar","win_rate","blocked_ratio","flat_ratio"):
        paired[f"delta_{measure}"]=paired[f"{measure}_2"]-paired[f"{measure}_1"]
    paired["improves_return_and_drawdown"]=paired.delta_total_return.gt(1e-10)&paired.delta_max_drawdown.ge(-1e-10)
    paired["improves_return_and_sharpe"]=paired.delta_total_return.gt(1e-10)&paired.delta_sharpe.gt(1e-10)
    paired.to_csv(OUT/"paired.csv",index=False)
    grouped=[]
    for (profile,style,window,kind),g in paired.groupby(["profile","style","window","start_kind"]):
        for year,part in [("all",g),*list(g.groupby("start_year"))]:
            grouped.append(dict(profile=profile,style=style,window=window,start_kind=kind,start_year=year,
                accounts=len(part),higher_return=part.delta_total_return.gt(1e-10).mean(),
                worse_drawdown=part.delta_max_drawdown.lt(-1e-10).mean(),
                higher_sharpe=part.delta_sharpe.gt(1e-10).mean(),
                joint_improvement=part.improves_return_and_drawdown.mean(),
                median_return_delta=part.delta_total_return.median(),
                median_sharpe_delta=part.delta_sharpe.median(),
                **{f"{name}_{cap}":value for cap in (1,2) for name,value in (
                    ("median_return",part[f"total_return_{cap}"].median()),
                    ("q10_return",part[f"total_return_{cap}"].quantile(.1)),
                    ("worst_return",part[f"total_return_{cap}"].min()),
                    ("worst_drawdown",part[f"max_drawdown_{cap}"].min()),
                    ("positive_fraction",part[f"total_return_{cap}"].gt(0).mean()),
                    ("forced_accounts",int(part[f"forced_{cap}"].gt(0).sum())),
                    ("breached_accounts",int(part[f"settlement_breaches_{cap}"].gt(0).sum())),
                )}))
    pd.DataFrame(grouped).to_csv(OUT/"stability.csv",index=False)
    checks=json.loads((OUT/"engine_checks.json").read_text())
    checks["all_frozen_controls"]=sum(json.loads((OUT/str(y)/"checks.json").read_text())["frozen_controls"] for y in range(2022,2027))
    checks.update(causal_selection_decisions=len(decisions),causal_validation_policy_scores=len(audits),
        replay_accounts=int(summary.window.eq("to_latest").sum()),matched_windows=len(paired),
        forced_paths=int(summary.loc[summary.window.eq("to_latest"),"forced"].gt(0).sum()),
        settlement_breach_paths=int(summary.loc[summary.window.eq("to_latest"),"settlement_breaches"].gt(0).sum()))
    (OUT/"checks.json").write_text(json.dumps(checks,indent=2))
    trades=pd.read_csv(OUT/"trades.csv",dtype={"start":str,"entry":str,"exit":str})
    focus=trades[trades.start.eq("20260101")&trades.profile.eq("quote_slip1_m15")&trades["style"].eq("rolling")]
    focus.to_csv(OUT/"2026_trade_diagnosis.csv",index=False)
    diagnosis=[]
    for cap in (1,2):
        ledger=pd.read_parquet(OUT/"2026/ledgers"/f"20260101_rolling_quote_slip1_m15_{cap}.parquet")
        trace=pd.read_parquet(OUT/"2026/traces"/f"20260101_rolling_quote_slip1_m15_{cap}.parquet")
        path=pd.Series([500000.,*ledger.equity])
        drawdown=path/path.cummax()-1
        trough=int(drawdown.idxmin());peak=int(path.iloc[:trough+1].idxmax())
        diagnosis.append(dict(cap=cap,peak_equity=path[peak],trough_equity=path[trough],
            peak_date=ledger.exit_date.iloc[peak-1] if peak else "initial",
            trough_date=ledger.exit_date.iloc[trough-1],max_drawdown=drawdown[trough],
            min_margin_buffer=ledger.margin_buffer.min(),reserve_exits=int(trace.action.eq("reserve_exit").sum()),
            forced=int(ledger.forced_exit.sum())))
    pd.DataFrame(diagnosis).to_csv(OUT/"2026_drawdown_diagnosis.csv",index=False)
    lines=["# 股指期货：50万元，最多一手与最多两手", "",
        "研究日期：2026-11-17。完整历史截至2026-11-06，2026年不是全年。初始50万元、不补资，单品种同方向最多两手。", "",
        "本轮冻结两种保留策略的方向、入场、退出、全局每5交易日入场日历和季度模型；仅改变执行费用和持仓上限。两手不是收益乘二：每个账户逐笔重放，滚动重选在启动和季度切换时按当时实际权益、对应持仓上限重新验证过去36个月成熟122/244日窗口。", "",
        "入场先选原来最高分且一手可执行的品种，再选满足原风险缓冲的最大手数。原缓冲包含max(5%,3倍20日波动率)的逆向波动压力、压力后保证金和20%权益储备。资金不够两手则一手，不为了凑两手改选更便宜品种；持仓期间不加仓，缓冲不满足沿用整笔退出。", "",
        "主费用情景：每边手续费万分之0.2536＋每边1bp滑点，保证金15%；同时测试25%保证金。最新报价仅以IF举例，本轮对四个股指统一采用是研究假设，须向券商确认。每年独立账户另测0/2bp滑点；保留原3bp/15%、6bp/25%总摩擦情景。当前费率追溯应用于历史属于反事实比较，不是历史真实账单。模型仍采用冻结3/6bp标签预测，不借降费改变信号门槛。", "",
        "原日线引擎只在下一交易日开盘成交，不模拟当日开平；因此本轮无平今费。换月收旧平新开两边成本，不持有到期交割。未计现金利息、付费软件和税项。日线开盘与结算资金检查不能证明盘中不会强平或涨跌停时一定成交。", "",
        "历史已经多轮使用，本轮属于探索性容量研究，不是全新OOT；起点和窗口重叠，不能把数量当作独立统计证据。25%为全程固定保证金情景，不等于测试了持仓期间突然上调。当前实盘预案仍保留最多一手。", "",
        "## 结论", "",
        "两手提高了部分较早启动账户的累计收益，但没有可靠提高稳定性，不建议据此将当前一手预案直接升级为两手。年度重置账户、持续账户和等长窗口给出明显不同结果，仍存在较强起点依赖。以下所有一手/两手比较都采用相同费用，避免把降费收益误认为加仓收益。", "",
        "## 2026年新账户：路径变化诊断", "",
        "15%保证金、最新手续费＋1bp滑点、季度重选：两种上限账户初期都只持有一手；盈利积累后两手账户才开始加大新交易仓位。6月23日两手IF入场，6月24日触发原有资金储备退出；之后6月30日空仓账户按既定日历重新进入一手IM，持有至7月28日出现大额亏损。一手账户此时仍持有原IF，直到7月21日退出，因而没有做这笔IM。两手改变了退出和重新入场路径，不是把同一组盈亏翻倍。", "",
        "这组事后诊断用于解释结果，不据此对6月、IM或某笔亏损单独加过滤条件。未出现日线保证金违约并不等于回撤可接受。", ""]
    table(lines,["上限","峰值日期/权益","谷值日期/权益","最大回撤","最低可用保证金缓冲"],
        [(r["cap"],f'{r["peak_date"]} / {r["peak_equity"]:.2f}',f'{r["trough_date"]} / {r["trough_equity"]:.2f}',
          pct(r["max_drawdown"]),f'{r["min_margin_buffer"]:.2f}') for r in diagnosis])
    table(lines,["上限","入场","退出/末日估值","品种","方向/手数","扣费净盈亏"],
        [(r.cap,r.entry,r.exit,r.product,r.direction,f"{r.pnl:.2f}") for r in focus.itertuples()])
    labels={"fixed":"固定QVIX","rolling":"季度重选QVIX"}
    for profile in MAIN:
        p=PROFILES[profile]
        lines.extend([f"## {profile}：单边总摩擦{p.friction*10000:.4f}bp，保证金{p.margin:.0%}",""])
        for style in ("fixed","rolling"):
            sample=paired[paired.profile.eq(profile)&paired["style"].eq(style)&paired.annual]
            lines.extend([f"### {labels[style]}：每年独立50万元，单年收益 / 最大回撤",""])
            part=sample[sample.window.eq("single_year")].sort_values("start")
            table(lines,["启动年","一手收益","两手收益","一手回撤","两手回撤","两手日数","一手/两手Sharpe"],
                [(r.start_year,pct(r.total_return_1),pct(r.total_return_2),pct(r.max_drawdown_1),pct(r.max_drawdown_2),
                  r.two_lot_days_2,f"{r.sharpe_1:.2f} / {r.sharpe_2:.2f}") for r in part.itertuples()])
            lines.extend(["各年启动后持续至共同结束日（不补资、不年度重置）：",""])
            part=sample[sample.window.eq("to_latest")].sort_values("start")
            table(lines,["启动年","一手累计","两手累计","一手回撤","两手回撤"],
                [(r.start_year,pct(r.total_return_1),pct(r.total_return_2),pct(r.max_drawdown_1),pct(r.max_drawdown_2)) for r in part.itertuples()])
            lines.extend(["2025年启动的持续账户，逐年盯市（继承账户权益）：",""])
            a=annual[annual.profile.eq(profile)&annual["style"].eq(style)&annual.start.eq("20250101")&annual.side.eq("all")]
            table(lines,["年份","手数上限","当年收益","当年回撤","归属该年平仓的胜率","交易数"],
                [(r.year,r.cap,pct(r.total_return),pct(r.max_drawdown),pct(r.win_rate),r.trades) for r in a.sort_values(["year","cap"]).itertuples()])
        lines.extend(["### 相同月度起点的成对比较", ""])
        g=pd.DataFrame(grouped)
        g=g[g.profile.eq(profile)&g.start_kind.eq("monthly")&g.start_year.eq("all")]
        table(lines,["策略/窗口","起点数","两手收益更高比例","两手回撤更差比例","两手Sharpe更高比例","最差收益一手/两手","最差回撤一手/两手"],
            [(f"{labels[r.style]}/{r.window}",r.accounts,pct(r.higher_return),pct(r.worse_drawdown),pct(r.higher_sharpe),
              f"{pct(r.worst_return_1)} / {pct(r.worst_return_2)}",f"{pct(r.worst_drawdown_1)} / {pct(r.worst_drawdown_2)}") for r in g.itertuples()])
    lines.extend(["## 最近两年启动：等长窗口与尾部起点", ""])
    g=pd.DataFrame(grouped)
    g=g[g.profile.str.startswith("quote_slip1")&g.start_kind.eq("monthly")&g.start_year.isin(["2025","2026"])]
    table(lines,["情景","策略","启动年/窗口","数量","收益P10一手/两手","最差收益一手/两手","最差回撤一手/两手"],
        [(r.profile,labels[r.style],f"{r.start_year}/{r.window}",r.accounts,
          f"{pct(r.q10_return_1)} / {pct(r.q10_return_2)}",f"{pct(r.worst_return_1)} / {pct(r.worst_return_2)}",
          f"{pct(r.worst_drawdown_1)} / {pct(r.worst_drawdown_2)}") for r in g.itertuples()])
    lines.extend(["## 滑点敏感性：每年独立50万元", ""])
    part=paired[paired.profile.str.match("quote_slip[012]_m15")&paired.window.eq("single_year")]
    table(lines,["情景","策略/年","一手收益","两手收益","一手回撤","两手回撤"],
        [(r.profile,f"{labels[r.style]}/{r.start_year}",pct(r.total_return_1),pct(r.total_return_2),pct(r.max_drawdown_1),pct(r.max_drawdown_2)) for r in part.itertuples()])
    lines.extend(["## 最差累计起点（按两手收益排序，主报价情景）", ""])
    worst=paired[paired.profile.str.startswith("quote_slip1")&paired.window.eq("to_latest")].sort_values("total_return_2").head(12)
    table(lines,["情景","策略","起点","一手收益","两手收益","一手回撤","两手回撤","两手资金阻挡比例"],
        [(r.profile,labels[r.style],r.start,pct(r.total_return_1),pct(r.total_return_2),pct(r.max_drawdown_1),pct(r.max_drawdown_2),pct(r.blocked_ratio_2)) for r in worst.itertuples()])
    lines.extend(["## 复核与文件", "",f"核对结果：`{json.dumps(checks,ensure_ascii=False)}`。", "",
        "- protocol.json / input_hashes.json：先固定假设及输入哈希。",
        "- summary.csv / paired.csv / stability.csv：完整窗口、成对差值、按启动年及月度/相邻日网格分组。",
        "- annual_marked.csv / trades.csv：持续账户逐年盯市及逐笔多空结果；未结束交易在共同末日按假设平仓计费。",
        "- selection.csv / selection_audit.csv：逐次启动/切换、实际验证权益、过去样本截止日和政策评分。",
        "- 各年份ledgers/和traces/：每日资金、实际持仓、费用、保证金不足及退出原因。", ""])
    (OUT/"report.md").write_text("\n".join(lines))
    print(json.dumps(checks,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
