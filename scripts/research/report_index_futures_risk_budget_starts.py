"""Annual, attribution and matched-start diagnostics for separate risk variants."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_index_futures_risk_budget_starts import OUT, CONFIGS, MAIN

LABELS={"fixed_one":"固定政策一手","rolling_one":"原季度重选一手",
    "fixed_risk":"固定政策＋风险预算","fixed_risk_capped":"固定政策＋预算封顶",
    "rolling_risk":"风险预算独立季度重选","rolling_risk_capped":"季度重选＋预算封顶",
    "rolling_risk_anchor":"季度重选＋封顶＋启动锚定"}


def pct(value):return f"{value:.2%}" if pd.notna(value) else "—"


def table(lines,headers,rows):
    lines.extend(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
    lines.append("")


def main():
    d=pd.read_csv(OUT/"summary.csv",dtype={"start":str,"end":str,"cohort":str})
    d["start_year"]=d.start.str[:4]
    selections=pd.read_csv(OUT/"selection.csv",dtype={"start":str,"date":str,"cutoff":str})
    audit=pd.read_csv(OUT/"selection_audit.csv",dtype={"cutoff":str,"last_history_end":str})
    assert selections.cutoff.lt(selections.date).all()
    assert audit.last_history_end.le(audit.cutoff).all()
    linked=selections.merge(audit.drop_duplicates(["validation_id","policy"]),
        left_on=["validation_id","selected"],right_on=["validation_id","policy"],
        validate="many_to_one",suffixes=("","_audit"),how="left")
    assert linked.validation_capital.notna().all()
    np.testing.assert_allclose(linked.equity,linked.validation_capital,rtol=0,atol=1e-6)
    assert linked.cutoff.eq(linked.cutoff_audit).all()
    keys=["start","profile","window","end"]
    assert not d.duplicated(keys+["strategy"]).any()
    pairs=[]
    for control in ("rolling_one","fixed_one","fixed_risk","rolling_risk_capped"):
        measures=["total_return","max_drawdown","sharpe","flat_ratio","two_product_days"]
        base=d[d.strategy.eq(control)][keys+measures]
        pair=d.merge(base,on=keys,validate="many_to_one",suffixes=("","_baseline"))
        pair["baseline"]=control
        for m in measures:pair[f"delta_{m}"]=pair[m]-pair[f"{m}_baseline"]
        pairs.append(pair)
    pairs=pd.concat(pairs,ignore_index=True)
    pairs.to_csv(OUT/"paired.csv",index=False)
    records=[]
    for key,g in d[d.window.isin(["sessions_122","sessions_244"])].groupby(["strategy","profile","window"]):
        for kind,part in [("all",g),*list(g.groupby("start_kind"))]:
            for year,s in [("all",part),*list(part.groupby("start_year"))]:
                records.append(dict(zip(["strategy","profile","window"],key),start_kind=kind,start_year=year,
                    accounts=len(s),median_return=s.total_return.median(),p10_return=s.total_return.quantile(.1),
                    worst_return=s.total_return.min(),return_iqr=s.total_return.quantile(.75)-s.total_return.quantile(.25),
                    worst_drawdown=s.max_drawdown.min(),median_sharpe=s.sharpe.median(),
                    positive_ratio=s.total_return.gt(0).mean(),median_flat=s.flat_ratio.median(),
                    median_blocked=s.blocked_ratio.median(),two_days=s.two_product_days.sum()))
    stability=pd.DataFrame(records);stability.to_csv(OUT/"window_stability.csv",index=False)
    records=[]
    for key,g in d[d.window.isin(["sessions_122","sessions_244"])].groupby(["strategy","profile","window","cohort"]):
        if len(g)!=5:continue
        records.append(dict(zip(["strategy","profile","window","cohort"],key),
            return_range=g.total_return.max()-g.total_return.min(),drawdown_range=g.max_drawdown.max()-g.max_drawdown.min(),
            startup_policies=g.startup_policy.nunique(),first_entries=g.first_entry.nunique(dropna=False),
            worst_return=g.total_return.min(),best_return=g.total_return.max(),worst_drawdown=g.max_drawdown.min()))
    dispersion=pd.DataFrame(records);dispersion.to_csv(OUT/"within_month_dispersion.csv",index=False)
    ds=dispersion.groupby(["strategy","profile","window"]).agg(months=("cohort","size"),
        median_range=("return_range","median"),p90_range=("return_range",lambda x:x.quantile(.9)),
        worst_range=("return_range","max"),policy_disagreement=("startup_policies",lambda x:x.gt(1).mean()),
        first_entry_disagreement=("first_entries",lambda x:x.gt(1).mean())).reset_index()
    ds.to_csv(OUT/"dispersion_summary.csv",index=False)
    # Arithmetic return attribution uses matched initial cash and horizons, not
    # regression claims: (risk-fixed1)+(fixed1-rolling1) = risk-rolling1.
    attr=d.pivot(index=keys,columns="strategy",values="total_return").reset_index()
    attr["second_position_contribution"]=attr.fixed_risk-attr.fixed_one
    attr["fixed_policy_contribution"]=attr.fixed_one-attr.rolling_one
    attr["total_difference"]=attr.fixed_risk-attr.rolling_one
    np.testing.assert_allclose(attr.second_position_contribution+attr.fixed_policy_contribution,attr.total_difference,atol=1e-12)
    attr.to_csv(OUT/"return_attribution.csv",index=False)
    worst=[]
    for key,g in d[d.window.isin(["sessions_122","sessions_244"])].groupby(["strategy","profile","window"]):
        for measure in ("total_return","max_drawdown"):
            r=g.loc[g[measure].idxmin()].to_dict();r["worst_by"]=measure;worst.append(r)
    pd.DataFrame(worst).to_csv(OUT/"worst_starts.csv",index=False)
    acceptance=[]
    for strategy in ("fixed_risk_capped","rolling_risk","rolling_risk_capped","rolling_risk_anchor"):
        for profile in MAIN[:2]:
            p=pairs[pairs.baseline.eq("rolling_one")&pairs.strategy.eq(strategy)&pairs.profile.eq(profile)]
            for year in ("2025","2026"):
                r=p[p.window.eq("single_year")&p.start_year.eq(year)].iloc[0]
                for metric in ("total_return","max_drawdown"):
                    acceptance.append(dict(strategy=strategy,profile=profile,check=f"{year}_{metric}",passed=bool(r[f"delta_{metric}"]>=-1e-10)))
            for window in ("sessions_122","sessions_244"):
                s=stability[stability.profile.eq(profile)&stability.window.eq(window)&stability.start_kind.eq("monthly")&stability.start_year.eq("all")].set_index("strategy")
                for metric in ("median_return","p10_return","worst_drawdown"):
                    acceptance.append(dict(strategy=strategy,profile=profile,check=f"{window}_{metric}",passed=bool(s.loc[strategy,metric]>=s.loc["rolling_one",metric]-1e-10)))
        p=pairs[pairs.baseline.eq("rolling_one")&pairs.strategy.eq(strategy)&pairs.profile.eq("quote_slip2_m15")&pairs.window.eq("single_year")&pairs.start_year.isin(["2025","2026"])]
        acceptance.append(dict(strategy=strategy,profile="quote_slip2_m15",check="recent_cost_sensitivity",passed=bool((p.delta_total_return.ge(-1e-10)&p.delta_max_drawdown.ge(-1e-10)).all())))
        p=pairs[pairs.baseline.eq("rolling_one")&pairs.strategy.eq(strategy)&pairs.profile.eq(MAIN[0])&pairs.window.eq("single_year")&pairs.start_year.isin(["2025","2026"])]
        acceptance.append(dict(strategy=strategy,profile=MAIN[0],check="strict_recent_return",passed=bool(p.delta_total_return.gt(1e-10).any())))
    acceptance=pd.DataFrame(acceptance);acceptance.to_csv(OUT/"acceptance.csv",index=False)
    checks=json.loads((OUT/"engine_checks.json").read_text())
    checks.update(accounts=int(d.window.eq("to_latest").sum()),distinct_starts=d.start.nunique(),
        profiles=list(d.profile.unique()),causal_selection_decisions=len(selections),historical_policy_scores=len(audit),
        all_account_max_cash_error=max(json.loads((OUT/str(y)/"checks.json").read_text())["max_cash_error"] for y in range(2022,2027)),
        forced_accounts=int(d.loc[d.window.eq("to_latest"),"forced"].gt(0).sum()),
        settlement_breach_accounts=int(d.loc[d.window.eq("to_latest"),"settlement_breaches"].gt(0).sum()),
        actual_equity_validation_matches=True)
    source_files=[Path(__file__),Path(__file__).with_name("evaluate_index_futures_risk_budget_starts.py"),Path(__file__).with_name("index_futures_portfolio.py"),Path(__file__).with_name("index_futures_portfolio_fast.cpp")]
    root=Path(__file__).resolve().parents[2]
    for record in json.loads((OUT/"input_hashes.json").read_text()):
        assert hashlib.sha256((root/record["path"]).read_bytes()).hexdigest()==record["sha256"]
    checks["input_hashes_unchanged"]=True
    (OUT/"code_hashes.json").write_text(json.dumps({str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files},indent=2))
    (OUT/"checks.json").write_text(json.dumps(checks,indent=2))
    lines=["# 股指期货：风险预算独立迭代与启动一致性", "",
        "研究日期2026-11-17；历史仍冻结至2026-11-06，2026非完整年度。所有账户初始50万元、不补资，每品种最多一手、合计最多两手。原季度滚动一手完整保留，不把本轮候选替换为实盘默认。", "",
        "## 本轮回答", "",
        "1. 原固定政策＋风险预算在2025/2026独立新账户上确实优于原季度一手，但2025没有第二笔仓位，优势来自固定政策；2026第二笔只贡献约2.09个百分点。持续账户的收益增加伴随更大回撤。",
        "2. 新增独立季度重选，让风险预算内部四种政策自行比较；另测第二笔预算封顶、启动时共享季度切点。没有改变原模型标签、因子或模型参数，继续沿用季度成熟历史训练的预测，避免把政策迭代伪称新模型重训实验。",
        "3. 启动锚定可减少常见的相邻日起点差异，但没有消除最坏差异；高保证金下部分收益下分位变差，不能宣称问题已解决。所有新方案均须接受原收益/回撤门槛，不因本轮失败而改门槛。",
        "4. 不能忽略原一手也存在的尾部问题：2026年5月启动、持有122交易日，七种方案均亏42.90%、最大回撤49.23%，期间没有第二笔仓位。保留一手是保留研究对照，不是证明一手已适合任意日期实盘启动。", "",
        "## 独立研究线与固定规则", "",
        "- 一手基准：原固定政策、原季度重选两条完整保留。‘固定’指政策不切换，底层预测仍是原有季度训练序列。",
        "- 风险预算原版：第二个不同品种加入后，过去60日协方差估计的两倍组合日波动金额不超过实际权益5%；仍须满足两腿保证金、最坏方向压力损失及20%现金储备。",
        "- 独立季度重选：只在风险预算内部的base/aux55/confidence60/opposing_exit四种政策中选，不需要先赢过一手策略。使用过去36个月已结束的122/244日多起点窗口、12个月近期权重、当时实际权益和切换优势门槛。",
        "- 第二笔预算封顶：仅第二笔开仓时，风险预算和组合压力可执行性用min(实际权益,50万元)检验；不删除盈利、不重置资金、不向亏损账户注资。第一笔和持仓维护仍按实际权益。",
        "- 季度启动锚定：新账户启动政策只使用所属季度首个交易日前已知历史，让同季度新账户使用共同的选择切点；随后仍按实际权益季度重选。全局每5日入场日历不变，不回填旧持仓、不等待未来信号确认。",
        "- 三个主要情景：每边手续费万分之0.2536＋1bp滑点、客户保证金15%或25%；原6bp/25%压力对照。年度补2bp滑点。报价套用四品种及历史年份是研究假设，不是确认过的历史费率。主测试两腿保证金相加。", "",
        "## 2022年以来：每年独立50万元", "", "下表每格是收益 / 最大回撤（负数）；各年重新开户，不能把这些收益串成持续账户。", ""]
    for profile in (*MAIN,"quote_slip2_m15"):
        lines.extend([f"### {profile}",""])
        s=d[d.profile.eq(profile)&d.window.eq("single_year")]
        table(lines,["策略",*map(str,range(2022,2027))],[(LABELS[k],*[f"{pct(g[g.start_year.eq(str(y))].iloc[0].total_return)} / {pct(g[g.start_year.eq(str(y))].iloc[0].max_drawdown)}" for y in range(2022,2027)]) for k,g in s.groupby("strategy",sort=False)])
    lines.extend(["## 原风险预算的收益归因", "", "此处是相同现金、窗口的差额分解，不能当作独立可加的未来收益来源。", ""])
    s=attr[attr.profile.eq(MAIN[0])&attr.window.eq("single_year")]
    table(lines,["年份","政策贡献","第二笔贡献","总优势"],[(r.start[:4],pct(r.fixed_policy_contribution),pct(r.second_position_contribution),pct(r.total_difference)) for r in s.itertuples()])
    for profile in MAIN:
        lines.extend([f"## {profile}：每年启动后累计至2026-11-06", "", "同一行持续记账，不在年初恢复50万元；不展示2022起至各年年末的截断曲线。", ""])
        s=d[d.profile.eq(profile)&d.window.eq("to_latest")&d.annual]
        table(lines,["策略","启动年","累计收益","最大回撤","双品种天数","空仓比例","资金阻断比例"],[(LABELS[r.strategy],r.start_year,pct(r.total_return),pct(r.max_drawdown),r.two_product_days,pct(r.flat_ratio),pct(r.blocked_ratio)) for r in s.itertuples()])
    annual=pd.read_csv(OUT/"annual_marked.csv",dtype={"start":str,"year":str})
    lines.extend(["## 2025启动持续账户的逐年盯市", "", "当年收益的分母是该年初的真实账户权益；跨年持仓不强制平仓，表中交易数/胜率按完成交易腿归属。", ""])
    s=annual[annual.start.eq("20250101")&annual.side.eq("all")&annual.profile.isin(MAIN[:2])]
    table(lines,["策略","情景","年份","当年收益","当年回撤","完成腿数","腿胜率"],[(LABELS[r.strategy],r.profile,r.year,pct(r.total_return),pct(r.max_drawdown),r.trades,pct(r.win_rate)) for r in s.itertuples()])
    lines.extend(["## 等长窗口：不能用长短不同的累计收益证明起点稳健", "", "58个月度起点及每月随后4个交易日，共290起点。122/244日窗口只保留完整窗口；同月相邻日与跨月窗口高度重叠，下面是描述统计，不是独立样本置信区间。", ""])
    for profile in MAIN:
        for kind in ("all","monthly"):
            lines.extend([f"### {profile} / {kind}",""])
            s=stability[stability.profile.eq(profile)&stability.start_kind.eq(kind)&stability.start_year.eq("all")]
            table(lines,["策略","交易日数","窗口数","收益中位数","收益P10","最差收益","最差回撤","空仓中位数"],[(LABELS[r.strategy],r.window,r.accounts,pct(r.median_return),pct(r.p10_return),pct(r.worst_return),pct(r.worst_drawdown),pct(r.median_flat)) for r in s.itertuples()])
    lines.extend(["## 启动年份分层的等长窗口", "", "只展示主报价两种保证金；2026完整244日窗口不足，缺失不补零。", ""])
    s=stability[stability.profile.isin(MAIN[:2])&stability.start_kind.eq("all")&stability.start_year.ne("all")]
    table(lines,["策略","情景","启动年","窗口","数量","收益中位数","P10","最差回撤"],[(LABELS[r.strategy],r.profile,r.start_year,r.window,r.accounts,pct(r.median_return),pct(r.p10_return),pct(r.worst_drawdown)) for r in s.itertuples()])
    lines.extend(["## 同月五个相邻起点：能解决多少启动差异", "", "收益范围=max−min，是百分点差。仅使用五个起点都有完整等长窗口的月份。比较也包含窗口结束日平移带来的真实市场暴露差异，不能全部归因于模型不稳定。", ""])
    table(lines,["策略","情景","窗口","月份数","收益差中位数","收益差P90","最大差","启动政策不一致月份","首次入场不一致月份"],[(LABELS[r.strategy],r.profile,r.window,r.months,pct(r.median_range),pct(r.p90_range),pct(r.worst_range),pct(r.policy_disagreement),pct(r.first_entry_disagreement)) for r in ds[ds.profile.isin(MAIN[:2])].itertuples()])
    lines.extend(["## 最差起点", ""])
    s=pd.DataFrame(worst);s=s[s.profile.isin(MAIN[:2])]
    table(lines,["策略","情景","窗口","最差口径","起点","收益","回撤","双品种日数","空仓","阻断"],[(LABELS[r.strategy],r.profile,r.window,r.worst_by,r.start,pct(r.total_return),pct(r.max_drawdown),r.two_product_days,pct(r.flat_ratio),pct(r.blocked_ratio)) for r in s.itertuples()])
    lines.extend(["## 起点差异的具体来源", "",
        "2024年2月1/2/5/6日启动的原季度一手，初始政策均为aux55，首次入场均在2月6日，244日收益55.70%；2月7日启动仍选aux55，却只能等到2月21日首次入场，同长度收益25.71%。相差29.99个百分点，不能靠统一政策切点消除。窗口结束日也不同，下面保留完整日期供复核。", ""])
    s=d[d.profile.eq(MAIN[0])&d.window.eq("sessions_244")&d.cohort.eq("202402")&d.strategy.eq("rolling_one")]
    table(lines,["起点","终点","初始政策","首次入场","收益","回撤"],[(r.start,r.end,r.startup_policy,str(int(r.first_entry)) if pd.notna(r.first_entry) else "—",pct(r.total_return),pct(r.max_drawdown)) for r in s.itertuples()])
    lines.extend(["2026年5月启动尾部账户从一手开始连续亏损，之后实际权益改变可交易标的和退出时机。这里只做归因，不根据这些已知交易添加日期过滤。首次IF多单亏约4.84万元，第二笔IF多单亏约13.37万元；账户全程没有同时两手，第二笔预算封顶无法保护这类账户。", ""])
    trades=pd.read_csv(OUT/"trades.csv",dtype={"start":str,"entry":str,"exit":str})
    cases=trades[trades.start.eq("20260501")&trades.profile.eq(MAIN[0])&trades.strategy.eq("rolling_one")]
    cases.to_csv(OUT/"worst_account_trades.csv",index=False)
    table(lines,["入场","退出","合约","方向","交易净盈亏元","持有交易日"],[(r.entry,r.exit,r.code,r.side,f"{r.pnl:,.2f}",int(r.days)) for r in cases.itertuples()])
    lines.extend(["封顶＋季度重选在2026年初，依据当时历史选到opposing_exit，至10月才改base。同年6月IF长仓的大额损失前，收益积累更少，因此相同量级亏损造成更大比例回撤：全年39.98%收益/25.09%回撤，原季度一手40.83%/18.23%。这说明资金规则改变后必须重做政策选择评价，不能只看固定策略的封顶效果。", ""])
    lines.extend(["## 原升级条件复核", "", "沿用上一轮近年15%/25%收益回撤、月度等长窗口中位数/P10/最差回撤与滑点敏感性条件；不据新结果重新选择标准。", ""])
    a=acceptance.groupby("strategy").passed.agg(["sum","count","all"])
    table(lines,["策略","通过/总数","全部通过"],[(LABELS[k],f"{r['sum']}/{r['count']}",str(r['all'])) for k,r in a.iterrows()])
    lines.extend(["## 防穿越验证与解释边界", "",f"`{json.dumps(checks,ensure_ascii=False)}`", "",
        "45组旧账户逐日一致；三条新滚动策略完整回放与截短后重新决策一致；每次选择的历史窗口结束时间不晚于切点，切点早于执行日。训练审计检查成熟标签严格早于训练切点，协方差只用信号日及更早数据。资金检查在成交开盘按当时开盘价和实际权益执行，不把下一日价格提供给之前信号。",
        "独立现金审计核对开盘盈亏、换月/开平费用、两腿持仓和结算资金；合成测试覆盖未来输入突变、封顶不注资/不重置、四种风险政策、两腿上限。数据哈希冻结，源码哈希另存code_hashes.json。",
        "这仍是已被多轮研究的历史样本。因果切点合规不等于获得全新OOT；供应商修订数据、前期研究选择和日线成交简化仍限制可外推性。最终候选需冻结后做新增日期的前瞻检验。",
        "日线未见资金违约不代表盘中不会追保；没有盘口冲击、涨跌停锁板、跨腿成交延迟和动态保证金上调。资金阻断指标指有原始候选但实际权益无法支持任何候选的日数比例，不把主动风险过滤算成缺钱。",
        "下一阶段分别保留一手季度线、固定风险预算线、风险预算内部季度线。先研究第一笔也适用的账户尾部风险、可恢复空仓与续持退出，再研究新增第二笔相对保持一手的条件净收益/尾部风险标签。固定参数族，在历史训练窗口内选择并在后续区间验证；不以2026年5月等已知亏损日期制定例外。启动锚定作为一致性对照，不能用它掩盖错失行情和高保证金下分位下降。", "",
        "逐笔与逐日复核：trades.csv、selection.csv、selection_audit.csv、return_attribution.csv、window_stability.csv、within_month_dispersion.csv、worst_starts.csv，以及各年份ledgers/。", ""])
    (OUT/"report.md").write_text("\n".join(lines))
    print(a.to_string());print(json.dumps(checks,indent=2))


if __name__=="__main__":main()
