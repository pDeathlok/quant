"""Matched portfolio comparisons and predeclared upgrade acceptance audit."""
import json

import numpy as np
import pandas as pd

from evaluate_index_futures_portfolio import OUT,BASELINE,NEW,MAIN

LABELS={"fixed_one":"原固定一手","rolling_one":"原季度重选一手","diversified":"双品种独立信号",
    "risk_budget":"双品种＋风险预算","hedged":"核心信号＋对冲","relative_carry":"相对贴水＋动量配对",
    "rolling_portfolio":"季度滚动选择完整策略"}


def pct(v):return f"{v:.2%}" if pd.notna(v) else "—"


def table(lines,headers,rows):
    lines.extend(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
    lines.append("")


def main():
    d=pd.read_csv(OUT/"summary.csv",dtype={"start":str,"end":str})
    base=pd.read_csv(BASELINE/"summary.csv",dtype={"start":str,"end":str})
    base=base[base.cap.eq(1)&base.profile.isin([*MAIN,"quote_slip2_m15"])].copy()
    base["strategy"]=base["style"].map({"fixed":"fixed_one","rolling":"rolling_one"})
    base["margin_mode"]=0;base["two_product_days"]=0;base["hedged_days"]=0
    conditional=base[base.annual&base.profile.eq("quote_slip1_m15")].copy()
    conditional["margin_mode"]=1
    all_rows=pd.concat([base,conditional,d],ignore_index=True)
    all_rows["start_year"]=all_rows.start.str[:4]
    all_rows.to_csv(OUT/"comparison.csv",index=False)
    keys=["start","start_kind","phase","annual","profile","margin_mode","window","end"]
    measures=["total_return","max_drawdown","sharpe","flat_ratio","trades","win_rate","fees",
        "forced","settlement_breaches","blocked_ratio","two_product_days","hedged_days"]
    paired=[]
    for control in ("fixed_one","rolling_one"):
        b=all_rows[all_rows.strategy.eq(control)][keys+measures]
        p=d.merge(b,on=keys,suffixes=("","_baseline"),validate="many_to_one")
        p["baseline"]=control
        for m in ("total_return","max_drawdown","sharpe","flat_ratio"):
            p[f"delta_{m}"]=p[m]-p[f"{m}_baseline"]
        paired.append(p)
    pair=pd.concat(paired,ignore_index=True)
    pair["start_year"]=pair.start.str[:4]
    pair.to_csv(OUT/"paired.csv",index=False)
    grouped=[]
    for key,g in pair.groupby(["baseline","strategy","profile","margin_mode","window","start_kind"]):
        for year,part in [("all",g),*list(g.groupby("start_year"))]:
            rec=dict(zip(["baseline","strategy","profile","margin_mode","window","start_kind"],key),
                start_year=year,accounts=len(part),higher_return=float(part.delta_total_return.gt(1e-10).mean()),
                worse_drawdown=float(part.delta_max_drawdown.lt(-1e-10).mean()),
                higher_sharpe=float(part.delta_sharpe.gt(1e-10).mean()),
                joint_improvement=float((part.delta_total_return.gt(1e-10)&part.delta_max_drawdown.ge(-1e-10)).mean()),
                two_product_days=int(part.two_product_days.sum()),hedged_days=int(part.hedged_days.sum()))
            for suffix in ("","_baseline"):
                rec.update({f"{k}{suffix}":v for k,v in (
                    ("median_return",part[f"total_return{suffix}"].median()),
                    ("q10_return",part[f"total_return{suffix}"].quantile(.1)),
                    ("worst_return",part[f"total_return{suffix}"].min()),
                    ("worst_drawdown",part[f"max_drawdown{suffix}"].min()),
                    ("positive_fraction",part[f"total_return{suffix}"].gt(0).mean()),
                    ("median_sharpe",part[f"sharpe{suffix}"].median()),
                    ("forced_accounts",int(part[f"forced{suffix}"].gt(0).sum())),
                )})
            grouped.append(rec)
    grouped=pd.DataFrame(grouped);grouped.to_csv(OUT/"stability.csv",index=False)
    acceptance=[]
    for strategy in NEW:
        checks=[]
        for profile in ("quote_slip1_m15","quote_slip1_m25"):
            part=pair[pair.baseline.eq("rolling_one")&pair.strategy.eq(strategy)&pair.profile.eq(profile)&pair.margin_mode.eq(0)]
            for year in ("2025","2026"):
                r=part[part.window.eq("single_year")&part.start_year.eq(year)].iloc[0]
                checks.extend([dict(profile=profile,check=f"{year}_return",passed=bool(r.delta_total_return>=-1e-10)),
                               dict(profile=profile,check=f"{year}_drawdown",passed=bool(r.delta_max_drawdown>=-1e-10))])
            for horizon in ("sessions_122","sessions_244"):
                r=grouped[(grouped.baseline.eq("rolling_one"))&grouped.strategy.eq(strategy)&grouped.profile.eq(profile)
                    &grouped.margin_mode.eq(0)&grouped.window.eq(horizon)&grouped.start_kind.eq("monthly")&grouped.start_year.eq("all")].iloc[0]
                for metric in ("median_return","q10_return","worst_drawdown"):
                    checks.append(dict(profile=profile,check=f"{horizon}_{metric}",passed=bool(r[metric]>=r[f"{metric}_baseline"]-1e-10)))
        sensitivity=pair[pair.baseline.eq("rolling_one")&pair.strategy.eq(strategy)&pair.profile.eq("quote_slip2_m15")
            &pair.margin_mode.eq(0)&pair.window.eq("single_year")&pair.start_year.isin(["2025","2026"])]
        checks.append(dict(profile="quote_slip2_m15",check="recent_sensitivity",
            passed=bool(sensitivity.delta_total_return.ge(-1e-10).all()&sensitivity.delta_max_drawdown.ge(-1e-10).all())))
        strict=pair[pair.baseline.eq("rolling_one")&pair.strategy.eq(strategy)&pair.profile.eq("quote_slip1_m15")
            &pair.margin_mode.eq(0)&pair.window.eq("single_year")&pair.start_year.isin(["2025","2026"])].delta_total_return.gt(1e-10).any()
        checks.append(dict(profile="quote_slip1_m15",check="strict_recent_return_improvement",passed=bool(strict)))
        for check in checks:acceptance.append(dict(strategy=strategy,**check))
    acceptance=pd.DataFrame(acceptance);acceptance.to_csv(OUT/"acceptance.csv",index=False)
    approved=acceptance.groupby("strategy").passed.all()
    counts=acceptance.groupby("strategy").passed.agg(["sum","count"])
    decisions=pd.read_csv(OUT/"selection.csv",dtype={"date":str,"cutoff":str})
    audit=pd.read_csv(OUT/"selection_audit.csv",dtype={"cutoff":str,"last_history_end":str})
    assert decisions.cutoff.lt(decisions.date).all() and audit.last_history_end.le(audit.cutoff).all()
    selected=decisions.groupby(["profile","margin_mode","selected"]).size().rename("decisions").reset_index()
    selected.to_csv(OUT/"selection_distribution.csv",index=False)
    checks=json.loads((OUT/"engine_checks.json").read_text())
    checks.update(replayed_new_accounts=int(d.window.eq("to_latest").sum()),paired_windows=len(pair),
        forced_accounts=int(d.loc[d.window.eq("to_latest"),"forced"].gt(0).sum()),
        settlement_breach_accounts=int(d.loc[d.window.eq("to_latest"),"settlement_breaches"].gt(0).sum()),
        causal_decisions=len(decisions),historical_policy_scores=len(audit),
        all_account_max_cash_error=max(json.loads((OUT/str(y)/"checks.json").read_text())["max_cash_error"] for y in range(2022,2027)))
    (OUT/"checks.json").write_text(json.dumps(checks,indent=2))
    lines=["# 股指期货：每品种一手、最多两手的完整策略比较", "",
        "研究日期2026-11-17；完整历史截止2026-11-06。2026为不完整年度。初始50万元、不补资。新组合全部满足每品种同时最多一手，最多两个品种；不包含同品种跨月两手或额外ETF资金。", "",
        "## 结论与升级门槛", "",
        ("本轮无新方案通过全部预先声明的升级条件，维持原一手默认。" if not approved.any() else "存在满足本轮历史条件的候选，但仍需全新前瞻验证，不能视为未来收益保证。"), "",
        "门槛包括15%/25%保证金下2025与2026新账户收益不低于、回撤不高于原季度重选一手；122/244日月度窗口的收益中位数、P10和最差回撤不劣于基准；2bp滑点近年敏感性不得恶化，并至少有近年严格收益改善。窗口重叠且历史已多轮使用，属于探索性比较，不是新OOT。", ""]
    table(lines,["策略","通过条件/总数","通过全部"],[(LABELS[s],f"{counts.loc[s,'sum']}/{counts.loc[s,'count']}",str(bool(ok))) for s,ok in approved.items()])
    lines.extend(["## 完整交易规则", "",
        "- 双品种独立信号：按原60日方向、QVIX盈利/收益风险门槛排序；第一笔持有期间，只有全局入场日且没有退出动作时才允许第二个不同品种进入。各自使用原5日续持退出和20/10/5状态期限。",
        "- 双品种＋风险预算：在上一方案基础上，第二笔加入后，过去60日协方差估计的组合两倍日波动金额不超过当前权益5%；否则保留一手。",
        "- 核心信号＋对冲：原最高分信号作为核心；在其他品种中选一手反方向、过去60日组合方差最低的对冲腿，要求方差确实下降且两倍组合日波动不超过权益5%。不满足资金或风险要求则保持原核心一手。核心退出时两腿一起退出。",
        "- 相对贴水＋动量：一多一空，长腿20日现货动量不弱于短腿；按年化基差推算20日相对持有收益，扣双边费用后为正，再按收益/波动排序。组合风险须低于较大单腿且两倍日波动不超过权益5%。20日到期或当前相对持有收益不再为正时同时退出。没有把贴水视作必然收敛收益，也未单独预测分红。",
        "- 季度滚动组合：只用过去36个月已结束122/244日窗口，在原四种一手政策及四种组合策略中选择。按当时真实账户权益重新验证，保留原评分、覆盖、资金与切换优势要求；两腿开平换月全部计费。", "",
        "所有方案继续使用组合最坏方向损失＋保证金＋20%权益储备的资金约束，不把历史低相关性用于减少这项压力储备。报价情景每边手续费万分之0.2536＋1bp滑点；四品种同报价是假设。原6bp/25%情景作对照。主测试保证金按两腿相加，附加大边情景未经客户账户确认。", "",
        "## 逐年独立50万元：主报价、15%保证金", ""])
    sample=all_rows[all_rows.profile.eq("quote_slip1_m15")&all_rows.margin_mode.eq(0)&all_rows.window.eq("single_year")]
    table(lines,["策略","2022收益/回撤","2023收益/回撤","2024收益/回撤","2025收益/回撤","2026收益/回撤"],
        [(LABELS[s],*[f"{pct(g[g.start_year.eq(str(y))].iloc[0].total_return)} / {pct(g[g.start_year.eq(str(y))].iloc[0].max_drawdown)}" for y in range(2022,2027)]) for s,g in sample.groupby("strategy",sort=False)])
    for profile in MAIN:
        lines.extend([f"## {profile}：各年启动累计至共同末日", ""])
        sample=all_rows[all_rows.profile.eq(profile)&all_rows.margin_mode.eq(0)&all_rows.window.eq("to_latest")&all_rows.annual]
        table(lines,["策略","启动年","累计收益","最大回撤","Sharpe","双品种日数","多空对冲日数"],
            [(LABELS[r.strategy],r.start_year,pct(r.total_return),pct(r.max_drawdown),f"{r.sharpe:.2f}",r.two_product_days,r.hedged_days) for r in sample.itertuples()])
        lines.extend(["同月度起点、相同长度，与原季度重选一手成对比较：", ""])
        sample=grouped[grouped.profile.eq(profile)&grouped.margin_mode.eq(0)&grouped.baseline.eq("rolling_one")
            &grouped.start_kind.eq("monthly")&grouped.start_year.eq("all")&grouped.window.isin(["sessions_122","sessions_244","to_latest"])]
        table(lines,["策略/窗口","数量","收益更高比例","回撤更差比例","同时收益更高且回撤不差","收益P10 基准/候选","最差回撤 基准/候选"],
            [(f"{LABELS[r.strategy]}/{r.window}",r.accounts,pct(r.higher_return),pct(r.worse_drawdown),pct(r.joint_improvement),
              f"{pct(r.q10_return_baseline)} / {pct(r.q10_return)}",f"{pct(r.worst_drawdown_baseline)} / {pct(r.worst_drawdown)}") for r in sample.itertuples()])
    lines.extend(["## 最近两年：高保证金、滑点和大边保证金敏感性", ""])
    sample=all_rows[all_rows.window.eq("single_year")&all_rows.start_year.isin(["2025","2026"])]
    table(lines,["策略","情景","保证金计算","年份","收益","回撤","双品种日数"],
        [(LABELS[r.strategy],r.profile,"双边相加" if r.margin_mode==0 else "大边（待确认）",r.start_year,pct(r.total_return),pct(r.max_drawdown),r.two_product_days) for r in sample.itertuples()])
    lines.extend(["## 2025年启动持续账户：逐年盯市", ""])
    annual=pd.read_csv(OUT/"annual_marked.csv",dtype={"start":str,"year":str})
    a=annual[annual.start.eq("20250101")&annual.profile.eq("quote_slip1_m15")&annual.margin_mode.eq(0)&annual.side.eq("all")]
    old=pd.read_csv(BASELINE/"annual_marked.csv",dtype={"start":str,"year":str})
    old=old[old.start.eq("20250101")&old.profile.eq("quote_slip1_m15")&old.cap.eq(1)&old.side.eq("all")].copy()
    old["strategy"]=old["style"].map({"fixed":"fixed_one","rolling":"rolling_one"})
    a=pd.concat([old,a],ignore_index=True)
    table(lines,["策略","年份","当年收益","当年最大回撤","完成交易腿数","交易腿胜率"],
        [(LABELS[r.strategy],r.year,pct(r.total_return),pct(r.max_drawdown),r.trades,pct(r.win_rate)) for r in a.itertuples()])
    lines.extend(["胜率以单独交易腿计，不把对冲腿亏损当作整个配对失败；比较策略主要看整体账户收益和回撤。", "", "## 滚动选择分布", ""])
    table(lines,["费用情景","保证金计算","选中策略","决策次数"],
        [(r.profile,r.margin_mode,r.selected,r.decisions) for r in selected.itertuples()])
    lines.extend(["## 验证与限制", "",f"`{json.dumps(checks,ensure_ascii=False)}`", "",
        "每条新账户都从原始合约开盘价独立重算成交费用、换月、各腿盈亏及账户资金；不是把旧收益曲线拼接。另验证未来价格变化不影响此前决策。",
        "未建模盘口、涨跌停锁板、盘中追保、对冲两腿成交延迟、强平实际滑点；开盘与结算未违约不构成不会爆仓的保证。低历史波动和相关性也不能保证未来对冲有效。",
        "跨指数相对贴水含风格、分红和融资差异，不能按无风险套利解读。历史公开数据版本可能修订，原模型预测沿用原研究的数据时点限制。", "",
        "结果文件：comparison.csv、paired.csv、stability.csv、acceptance.csv、annual_marked.csv、trades.csv、selection.csv、selection_audit.csv、各年份ledgers/（每日账本和逐腿审计数组）。当前开仓预案仍保持原一手，不据此自动启用新组合。", ""])
    (OUT/"report.md").write_text("\n".join(lines))
    print(counts.to_string());print(approved.to_string());print(json.dumps(checks,indent=2))


if __name__=="__main__":main()
