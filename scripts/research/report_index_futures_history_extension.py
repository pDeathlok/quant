"""Coverage, maturity and controlled lookback attribution for early history."""
import hashlib
import json
from pathlib import Path
import pandas as pd
from evaluate_index_futures_action_models import ROOT


def main() -> None:
    out=ROOT/'action_history_extension';window=ROOT/'action_history_window'
    d=pd.read_csv(window/'four_arm_summary.csv',dtype={'year':str})
    checks=json.loads((out/'checks.json').read_text())
    inputs=[ROOT/'adaptation_comparison/quarterly_predictions.parquet',ROOT/'panic_factors/forecasts.parquet',
            ROOT/'exit_calibration_starts/calibrated_forecasts.parquet',out/'early_training_labels.parquet']
    inputs += [ROOT/f'{p}_daily.parquet' for p in ['IC','IF','IH','IM']]
    (out/'provenance_hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},indent=2))
    lines=['# 早期动作历史补齐与36/60个月训练窗口','',
        '2026-11-18。历史评估仍截止2026-11-06；新增训练标签的结束日均不晚于2021-12-31。固定base入场政策，原模型/日历/费用/资金约束不变，未构建新的连续动作策略。','',
        '早期价格并不等于因果预测覆盖：原季度预测从2020年开始。2020/21包含当时缺少入场或续持模型的暖启动回退路径；另做仅保留有限续持预测且原入场QVIX已训练、未回退的严格子集。未补IM上市前行情，未用后期模型回填早期信号。','',
        '36个月窗口下新增早期历史只影响早期测试。2025/26两种补历史版本各157224条账户动作结果与原版本完全一致。60个月是单独预登记对照，仍保留12个月半衰期，不继续搜索窗口。','',
        '## 账户模型逐年条件增量','',
        '单位百分点，收益差/回撤差相对原持有；回撤差正值为改善。年份为信号年份，20日条件窗口重叠，不能相加、年化或作为年度策略收益。','',
        '| 情景 | 年份 | 版本 | 日期数 | 收益差 | 回撤差 | 就绪比例 |','|---|---|---|---:|---:|---:|---:|']
    s=d[d.scope.eq('all')&d.model.eq('ridge_account')]
    for r in s.itertuples():
        lines.append(f'| {r.profile} | {r.year} | {r.arm} | {r.dates} | {100*r.delta_return:.2f} | {100*r.delta_dd:.2f} | {r.ready:.1%} |')
    lines.extend(['','## 边界','',
        '- 新增56个市场日期，其中严格成熟模型子集只有28个。训练记录数量增加不能替代不同市场事件覆盖。',
        '- 补齐36个月历史提高早期就绪率，但2022账户模型条件收益差−3.56个百分点；2023/24有改善，不能据此宣称整体稳定。',
        '- 60个月加历史在2026普通保证金下收益差仍为负，回撤也比持有更差；高保证金同样未翻转。没有新策略升级。',
        '- 严格成熟模型子集作为36个月敏感性保留。60个月研究使用全部因果回退路径，未声称测试了所有成熟子集×窗口交叉。',
        '- 原始供应商历史不是严格逐版本档案；时间切点审计不消除数据修订或反复研究测试期的偏差。','',
        '```json',json.dumps(checks,indent=2),'```',''])
    (out/'report.md').write_text('\n'.join(lines))
    files=[Path(__file__),Path(__file__).with_name('extend_index_futures_action_history.py'),Path(__file__).with_name('compare_index_futures_history_window.py'),Path(__file__).with_name('evaluate_index_futures_action_models.py')]
    (window/'code_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
    print(checks)


if __name__=='__main__':main()
