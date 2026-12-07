"""Account-level incremental attribution and tail comparisons for second-lot roles."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_index_futures_auxiliary import OUT,MAIN,ROOT
from report_index_futures_volatility_exits import pct,table

NAMES={"hold":"原一手","cash_guard":"直接退出防守","alpha":"条件收益增强",
       "hedge":"条件风险对冲","adaptive":"增强／对冲／现金选择",
       "legacy_risk":"原双品种风险预算","ewma_cooldown":"前轮异常退出＋冷却"}


def label(strategy):
    style,role=strategy.split("_",1)
    return ("固定／" if style=="fixed" else "季度／")+NAMES[role]


def main():
    dates={k:str for k in ("start","end","entry","exit","date","cutoff","cohort","signal_date")}
    original=pd.read_csv(OUT/"summary.csv",dtype=dates)
    old=pd.read_csv(ROOT/"volatility_exits/summary.csv",dtype=dates)
    old=old[old.overlay.eq("shock_cooldown")&old.base.isin(["fixed_one","rolling_one"])].copy()
    old["style"]=old.base.str.split("_").str[0];old["strategy"]=old["style"]+"_ewma_cooldown"
    old["role"]="ewma_cooldown";old["legacy"]=False
    d=pd.concat([original,old],ignore_index=True);d["start_year"]=d.start.str[:4]
    d.to_csv(OUT/"comparison.csv",index=False)
    keys=["start","profile","window","end"]
    measures=["total_return","max_drawdown","sharpe","flat_ratio","core_pnl","fees"]
    pairs=[]
    for style in ("fixed","rolling"):
        control=d[d.strategy.eq(f"{style}_hold")][keys+measures]
        p=d[d["style"].eq(style)].merge(control,on=keys,validate="many_to_one",suffixes=("","_baseline"))
        p["comparison"]="same_style"
        for m in measures:p[f"delta_{m}"]=p[m]-p[f"{m}_baseline"]
        pairs.append(p)
    control=d[d.strategy.eq("rolling_hold")][keys+measures]
    p=d.merge(control,on=keys,validate="many_to_one",suffixes=("","_baseline"));p["comparison"]="original_rolling"
    for m in measures:p[f"delta_{m}"]=p[m]-p[f"{m}_baseline"]
    pairs.append(p);pairs=pd.concat(pairs,ignore_index=True);pairs.to_csv(OUT/"paired.csv",index=False)
    inc=pairs[pairs.comparison.eq("same_style")&~pairs.legacy&pairs.role.ne("ewma_cooldown")].copy()
    inc["account_incremental_pnl"]=inc.delta_total_return*500000
    inc["primary_path_change_pnl"]=inc.delta_core_pnl
    inc["auxiliary_pnl"]=inc.alpha_pnl+inc.hedge_pnl
    np.testing.assert_allclose(inc.account_incremental_pnl,inc.primary_path_change_pnl+inc.auxiliary_pnl,rtol=0,atol=1e-6)
    inc.to_csv(OUT/"incremental_outcomes.csv",index=False)
    records=[]
    for key,g in d[d.window.isin(["sessions_122","sessions_244"])].groupby(["strategy","profile","window"]):
        for kind,part in [("all",g),*list(g.groupby("start_kind"))]:
            for year,s in [("all",part),*list(part.groupby("start_year"))]:
                records.append(dict(zip(["strategy","profile","window"],key),start_kind=kind,start_year=year,accounts=len(s),
                    median_return=s.total_return.median(),p10_return=s.total_return.quantile(.1),
                    worst_return=s.total_return.min(),worst_drawdown=s.max_drawdown.min(),
                    median_sharpe=s.sharpe.median(),median_flat=s.flat_ratio.median(),median_blocked=s.blocked_ratio.median()))
    stability=pd.DataFrame(records);stability.to_csv(OUT/"window_stability.csv",index=False)
    records=[];worst=[]
    for key,g in d[d.window.isin(["sessions_122","sessions_244"])].groupby(["strategy","profile","window","cohort"]):
        if len(g)==5:records.append(dict(zip(["strategy","profile","window","cohort"],key),return_range=g.total_return.max()-g.total_return.min()))
    within=pd.DataFrame(records);within.to_csv(OUT/"within_month_dispersion.csv",index=False)
    dispersion=within.groupby(["strategy","profile","window"]).agg(months=("cohort","size"),median_range=("return_range","median"),
        p90_range=("return_range",lambda x:x.quantile(.9)),worst_range=("return_range","max")).reset_index()
    dispersion.to_csv(OUT/"dispersion_summary.csv",index=False)
    for key,g in d[d.window.isin(["sessions_122","sessions_244"])].groupby(["strategy","profile","window"]):
        for metric in ("total_return","max_drawdown"):
            r=g.loc[g[metric].idxmin()].to_dict();r["worst_by"]=metric;worst.append(r)
    worst=pd.DataFrame(worst);worst.to_csv(OUT/"worst_starts.csv",index=False)
    choices=pd.read_csv(OUT/"selection.csv",dtype=dates)
    audit=pd.read_csv(OUT/"selection_audit.csv",dtype={**dates,"last_history_end":str})
    assert choices.cutoff.lt(choices.date).all() and audit.last_history_end.le(audit.cutoff).all()
    linked=choices.merge(audit.drop_duplicates(["validation_id","policy"]),left_on=["validation_id","selected"],right_on=["validation_id","policy"],
        how="left",validate="many_to_one",suffixes=("","_audit"))
    assert linked.validation_capital.notna().all() and linked.cutoff.eq(linked.cutoff_audit).all()
    np.testing.assert_allclose(linked.equity,linked.validation_capital,rtol=0,atol=1e-6)
    trades=pd.read_csv(OUT/"trades.csv",dtype=dates)
    actions=pd.read_csv(OUT/"actions.csv",dtype=dates)
    entries=actions[actions.choice.isin([2,3])].copy()
    entries["product"]=entries.aux_product.astype(int).map(dict(enumerate(["IC","IF","IH","IM"])))
    aux=trades[trades.leg_role.isin(["alpha","hedge"])].rename(columns={"entry":"date","exit":"label_maturity","pnl":"realized_aux_net_pnl"})
    event_keys=["start","profile","strategy","date","product"]
    outcomes=entries.merge(aux[event_keys+["label_maturity","realized_aux_net_pnl","direction","days","leg_role"]],
        on=event_keys,how="left",validate="one_to_one")
    assert outcomes.realized_aux_net_pnl.notna().all() and outcomes.signal_date.lt(outcomes.date).all()
    assert outcomes.label_maturity.gt(outcomes.date).all()
    outcomes["profitable_auxiliary"]=outcomes.realized_aux_net_pnl>0
    outcomes.to_csv(OUT/"auxiliary_action_outcomes.csv",index=False)
    market=outcomes.groupby(["profile","date","product","direction","leg_role","label_maturity"]).agg(
        replayed_entries=("start","size"),distinct_starts=("start","nunique"),
        realized_net_pnl=("realized_aux_net_pnl","mean"),predicted_net_pnl=("aux_mu","mean"),
        predicted_probability=("aux_probability","mean")).reset_index()
    market.to_csv(OUT/"unique_market_actions.csv",index=False)
    distribution=trades.groupby(["start","profile","strategy","leg_role","side"]).agg(trades=("pnl","size"),
        net_pnl=("pnl","sum"),win_rate=("pnl",lambda x:x.gt(0).mean()),worst_trade=("pnl","min"),mean_days=("days","mean")).reset_index()
    distribution.to_csv(OUT/"role_trade_summary.csv",index=False)
    acceptance=[]
    for strategy in original.loc[original.role.ne("hold"),"strategy"].unique():
        for profile in MAIN[:2]:
            s=p[p.strategy.eq(strategy)&p.profile.eq(profile)]
            for year in ("2025","2026"):
                r=s[s.window.eq("single_year")&s.start_year.eq(year)].iloc[0]
                for metric in ("total_return","max_drawdown"):
                    acceptance.append(dict(strategy=strategy,profile=profile,check=f"{year}_{metric}",passed=bool(r[f"delta_{metric}"]>=-1e-10)))
            for window in ("sessions_122","sessions_244"):
                s=stability[stability.profile.eq(profile)&stability.window.eq(window)&stability.start_kind.eq("monthly")&stability.start_year.eq("all")].set_index("strategy")
                for metric in ("median_return","p10_return","worst_drawdown"):
                    acceptance.append(dict(strategy=strategy,profile=profile,check=f"{window}_{metric}",passed=bool(s.loc[strategy,metric]>=s.loc["rolling_hold",metric]-1e-10)))
        s=p[p.strategy.eq(strategy)&p.profile.eq("quote_slip2_m15")&p.window.eq("single_year")&p.start_year.isin(["2025","2026"])]
        acceptance.append(dict(strategy=strategy,profile="quote_slip2_m15",check="recent_cost_sensitivity",passed=bool((s.delta_total_return.ge(-1e-10)&s.delta_max_drawdown.ge(-1e-10)).all())))
        s=p[p.strategy.eq(strategy)&p.profile.eq(MAIN[0])&p.window.eq("single_year")&p.start_year.isin(["2025","2026"])]
        acceptance.append(dict(strategy=strategy,profile=MAIN[0],check="strict_recent_return",passed=bool(s.delta_total_return.gt(1e-10).any())))
    acceptance=pd.DataFrame(acceptance);acceptance.to_csv(OUT/"acceptance.csv",index=False)
    checks=json.loads((OUT/"engine_checks.json").read_text())
    cc=[json.loads((OUT/str(y)/"checks.json").read_text()) for y in range(2022,2027)]
    checks.update(accounts=int(original.window.eq("to_latest").sum()),distinct_starts=original.start.nunique(),
        control_parity=sum(r["control_parity"] for r in cc),max_cash_error=max(r["max_cash_error"] for r in cc),
        selection_decisions=len(choices),historical_policy_scores=len(audit),actual_equity_validation_matches=True,
        auxiliary_entries=len(outcomes),unique_auxiliary_market_dates=outcomes.date.nunique(),
        unique_auxiliary_actions=len(outcomes.drop_duplicates(["date","product","direction","leg_role"])),
        account_incremental_decomposition_matches=True,
        forced_accounts=int(original.loc[original.window.eq("to_latest"),"forced"].gt(0).sum()),
        settlement_breach_accounts=int(original.loc[original.window.eq("to_latest"),"settlement_breaches"].gt(0).sum()))
    for record in json.loads((OUT/"input_hashes.json").read_text()):
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()==record["sha256"]
    checks["input_hashes_unchanged"]=True
    (OUT/"checks.json").write_text(json.dumps(checks,indent=2))
    source_names=("index_futures_auxiliary.py","evaluate_index_futures_auxiliary.py","report_index_futures_auxiliary.py","index_futures_portfolio_fast.cpp")
    (OUT/"code_hashes.json").write_text(json.dumps({name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in source_names},indent=2))
    a=acceptance.groupby("strategy").passed.agg(["sum","count","all"])
    lines=["# 股指期货：第一手基础上的收益增强、风险对冲与现金选择", "",
        "50万元、不补资，每品种最多一手、总共最多两手；历史冻结至2026-11-06。固定第一手政策先比较，再接季度政策重选。原一手、原双品种风险预算和前轮EWMA异常退出＋冷却完整保留。", "",
        "本轮没有找到足够证据支持升级第二手。1975条辅助开仓回放实际上集中在3个市场日期；不能把多起点、费用情景和策略的重复回放当作1975个独立样本。季度增强/对冲年度新账户多数时候没有第二手，保持基准不变不等于新增收益证据。", "",
        "## 本轮范围与规则", "",
        "本轮复用原季度预测，不声称训练了新的第二手模型。第二手预测概率更高只是入场条件，不是确定性保证。完整协议在protocol.json，阈值未根据本轮结果调整。",
        "- 直接退出防守：第一手续持预测首次非正，或上一收盘EWMA/GK三选二不利信号，下一开盘直接平第一手。原退出优先，不在同一开盘再入场。这里刻意不混入上一轮冷却规则，旧冷却另作对照。",
        "- 收益增强：第一手已存在、非防守状态且全局入场日；第二个品种满足原方向/政策门槛，5日盈利概率至少60%、净收益减半倍预测风险为正；组合尾部损失估计不超过第一手的1.25倍、两倍日波动不超过权益5%。扣新增尾部风险后的预计增量收益须超过0.1%权益与三倍往返成本中的较大值。",
        "- 风险对冲：第一手防守状态、全局入场日，选择另一个品种反向一手；组合尾部损失估计至少降低10%，两倍日波动不超过权益5%。组合预计净收益减半倍尾部风险，还必须优于只持第一手与直接空仓，超过相同成本优势门槛。允许对冲腿本身预期亏损。",
        "- 条件选择：健康时按增强规则，防守时按对冲规则；没有合格对冲且第一手风险调整评分明显为负时直接退出，否则继续只持第一手。不因需要两手而更换第一手标的。",
        "- 第二手最多5交易日；第一手退出时一并关闭。增强仓盈利证据转弱退出；对冲需求消失或风险降低失效退出。资金储备不足先撤第二手，第一手也不足时退出全部。无同开盘退出再入场，无孤立对冲腿。",
        "风险情景使用信号日前已知20/60日历史的重叠5日现货收益，取两种长度中较差的ES95，以及较大的两倍日波动；结合前收盘合约名义金额计算。不够60日共同历史时不新增第二手。该ES是历史压力估计，不能当作损失上界。",
        "5日预测仍来自原模型，实际辅助仓可能因第一手或自身退出而不足5日，存在label与执行期限差异。保存动作与成熟结果是后续专用模型的数据准备，不是用未来结果指导本轮开仓。", "",
        "## 各年独立50万元", "", "每格为收益 / 最大回撤（负数）。年度重新启动不能串成持续账户。主报价每边万分之0.2536＋1bp滑点；15%/25%保证金和原6bp/25%压力情景，年度另测2bp滑点。", ""]
    for profile in (*MAIN,"quote_slip2_m15"):
        lines.extend([f"### {profile}",""])
        s=d[d.profile.eq(profile)&d.window.eq("single_year")]
        table(lines,["策略",*map(str,range(2022,2027))],[(label(k),*[f"{pct(g[g.start_year.eq(str(y))].iloc[0].total_return)} / {pct(g[g.start_year.eq(str(y))].iloc[0].max_drawdown)}" for y in range(2022,2027)]) for k,g in s.groupby("strategy",sort=False)])
    for profile in MAIN:
        lines.extend([f"## {profile}：各年启动累计至共同末日", ""])
        s=d[d.profile.eq(profile)&d.window.eq("to_latest")&d.annual]
        table(lines,["策略","启动年","累计收益","最大回撤","双品种日数","空仓比例"],[(label(r.strategy),r.start_year,pct(r.total_return),pct(r.max_drawdown),r.two_product_days,pct(r.flat_ratio)) for r in s.itertuples()])
    annual=pd.read_csv(OUT/"annual_marked.csv",dtype={"start":str,"year":str})
    lines.extend(["## 2025启动持续账户：逐年盯市", "", "年度收益分母为当年初实际权益；交易腿按完成时归属。", ""])
    s=annual[annual.start.eq("20250101")&annual.side.eq("all")&annual.profile.isin(MAIN[:2])]
    table(lines,["策略","情景","年份","当年收益","当年回撤","完成腿数","腿胜率"],[(label(r.strategy),r.profile,r.year,pct(r.total_return),pct(r.max_drawdown),r.trades,pct(r.win_rate)) for r in s.itertuples()])
    lines.extend(["## 等长窗口与启动稳健性", "", "290起点、完整122/244日窗口，缺失不补零；重叠窗口不是独立样本。", ""])
    for profile in MAIN:
        for kind in ("all","monthly"):
            lines.extend([f"### {profile} / {kind}",""])
            s=stability[stability.profile.eq(profile)&stability.start_kind.eq(kind)&stability.start_year.eq("all")]
            table(lines,["策略","窗口","数量","收益中位数","收益P10","最差收益","最差回撤","空仓中位数"],[(label(r.strategy),r.window,r.accounts,pct(r.median_return),pct(r.p10_return),pct(r.worst_return),pct(r.worst_drawdown),pct(r.median_flat)) for r in s.itertuples()])
    lines.extend(["### 季度线按启动年份分层",""])
    s=stability[stability.profile.isin(MAIN[:2])&stability.strategy.str.startswith("rolling")&stability.start_kind.eq("all")&stability.start_year.ne("all")]
    table(lines,["策略","情景","启动年","窗口","数量","中位数","P10","最差回撤"],[(label(r.strategy),r.profile,r.start_year,r.window,r.accounts,pct(r.median_return),pct(r.p10_return),pct(r.worst_drawdown)) for r in s.itertuples()])
    lines.extend(["## 最差起点", ""])
    s=worst[worst.profile.isin(MAIN[:2])&worst.strategy.str.startswith("rolling")]
    table(lines,["策略","情景","窗口","最差口径","起点","收益","回撤","空仓"],[(label(r.strategy),r.profile,r.window,r.worst_by,r.start,pct(r.total_return),pct(r.max_drawdown),pct(r.flat_ratio)) for r in s.itertuples()])
    lines.extend(["## 同月相邻五起点的收益差", "", "收益差是最大−最小，单位为百分点；不同起点的结束日也不同。", ""])
    s=dispersion[dispersion.profile.isin(MAIN[:2])&dispersion.strategy.str.startswith("rolling")]
    table(lines,["策略","情景","窗口","月份数","中位差","P90差","最大差"],[(label(r.strategy),r.profile,r.window,r.months,pct(r.median_range),pct(r.p90_range),pct(r.worst_range)) for r in s.itertuples()])
    lines.extend(["## 第二手是否真正开出：年度执行门槛", ""])
    s=d[d.annual&d.window.eq("single_year")&d.profile.isin(MAIN[:2])&d.role.isin(["alpha","hedge","adaptive"]) ]
    table(lines,["策略","情景","年份","候选数","资金通过","风险通过","增强开仓","对冲开仓","直接退出"],[(label(r.strategy),r.profile,r.start_year,int(r.signal_aux_candidates),int(r.funded_aux_candidates),int(r.tail_pass_candidates),int(r.alpha_entries),int(r.hedge_entries),int(r.cash_exits)) for r in s.itertuples()])
    lines.extend(["### 去除多起点重复后的实际市场机会", "",
        "主报价下仅以下三个日期出现辅助开仓；预测分数并不保证兑现。三个样本不足以评价概率校准，更不能据此否定所有对冲方法。对冲腿亏损本身不是失败判据，仍须看账户整体风险与净收益。", ""])
    s=market[market.profile.eq(MAIN[0])]
    table(lines,["入场","品种","方向","用途","退出","重复回放数","预测净收益元","实际净收益元"],[(r.date,r.product,"多" if r.direction>0 else "空",r.leg_role,r.label_maturity,r.replayed_entries,f"{r.predicted_net_pnl:,.0f}",f"{r.realized_net_pnl:,.0f}") for r in s.itertuples()])
    lines.extend(["## 账户增量归因", "", "增量账户盈亏=第一手交易路径的盈亏变化＋第二手净盈亏。第一手变化包括资金、退出、后续入场和季度政策变化，不能把第二手单独赚钱当作账户增益。以下为年度独立账户；全部窗口和累计归因另存CSV。", ""])
    s=inc[inc.window.eq("single_year")&inc.profile.isin(MAIN[:2])&inc.role.ne("hold")]
    table(lines,["策略","情景","年份","账户增量元","第一手路径变化元","第二手净盈亏元"],[(label(r.strategy),r.profile,r.start_year,f"{r.account_incremental_pnl:,.0f}",f"{r.primary_path_change_pnl:,.0f}",f"{r.auxiliary_pnl:,.0f}") for r in s.itertuples()])
    lines.extend(["## 辅助腿多空与实现结果", "", "下面是2025/2026各年启动持续至共同末日的完成辅助腿。对冲腿不以单独盈利为目标。多起点重复交易不能当作独立训练样本。", ""])
    s=distribution[distribution.start.isin(["20250101","20260101"])&distribution.profile.isin(MAIN[:2])&distribution.leg_role.isin(["alpha","hedge"])]
    table(lines,["策略","情景","启动年","用途","方向","腿数","净盈亏元","胜率","最差腿元","平均天数"],[(label(r.strategy),r.profile,r.start[:4],r.leg_role,r.side,r.trades,f"{r.net_pnl:,.0f}",pct(r.win_rate),f"{r.worst_trade:,.0f}",f"{r.mean_days:.1f}") for r in s.itertuples()])
    lines.extend(["## 原升级条件复核", "", "沿用22项近年收益/回撤、15%/25%保证金、月度等长窗口和成本敏感性条件，未按本轮结果放宽。季度增强/对冲的21/22主要来自与基准相同，不是接近证实有效；缺少近年严格增益且独立辅助机会极少。", ""])
    table(lines,["策略","通过/总数","全部通过"],[(label(k),f"{r['sum']}/{r['count']}",str(r['all'])) for k,r in a.iterrows()])
    lines.extend(["## 审计与边界", "",f"`{json.dumps(checks,ensure_ascii=False)}`", "",
        "所有控制账户逐日匹配旧结果；新账户按原始开盘与结算价独立核算资金、手续费、换月及两手上限。历史验证窗口结束不晚于切点，切点早于执行日，验证本金与实际权益一致。完整和截短回放一致，合成测试覆盖未来输入修改、第二手独立退出、资金不足保留原第一手、现金选择及不留孤立对冲腿。",
        "auxiliary_action_outcomes.csv保存实际开出的第二手及实现净盈亏、实际期限和成熟日；它是有选择偏差的观察样本，不包含所有未执行动作的反事实结果。incremental_outcomes.csv是完整账户相对同风格第一手的增量分解，不能直接当作每个决策时刻的监督标签。下一轮若训练专用模型，应补齐同一状态下持有/加仓/对冲/退出的反事实回放，再按标签成熟日分组、去重/降权和滚动验证。",
        "已反复研究的历史不是新OOT。历史ES和概率都存在估计误差，5日期限与实际提前退出不完全匹配；不模拟锁板、盘中追保、盘口和两腿成交延迟。没有日线资金违约不代表没有严重回撤。现阶段不调整实盘/页面默认策略。", "",
        "结果：comparison.csv、summary.csv、annual_marked.csv、window_stability.csv、worst_starts.csv、dispersion_summary.csv、incremental_outcomes.csv、auxiliary_action_outcomes.csv、role_trade_summary.csv、actions.csv、selection.csv、selection_audit.csv、各年份ledgers/。", ""])
    (OUT/"report.md").write_text("\n".join(lines))
    print(a.to_string());print(json.dumps(checks,indent=2))


if __name__=="__main__":main()
