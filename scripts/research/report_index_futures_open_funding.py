"""Publish only the user-selected 15% scenario, without ranking by hindsight."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/research/index_futures/open_funding_fixed_15'
NAMES={'one':'固定一手','one_cooldown':'一手＋冷却','two':'双品种','hedge':'固定对冲','relative_carry':'相对贴水'}


def table(frame: pd.DataFrame) -> str:
    return '| '+' | '.join(map(str,frame.columns))+' |\n|'+'|'.join(['---']*len(frame.columns))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in frame.itertuples(index=False,name=None))


def main() -> None:
    d=pd.read_csv(OUT/'summary.csv');old=pd.read_csv(OUT/'old_controls.csv')
    assert set(d.profile)=={'quote_slip1_m15'} and set(old.profile)=={'quote_slip1_m15'}
    annual=d[d.window.eq('single_year')].copy()
    annual['year']=annual.start.astype(str).str[:4]
    annual['收益/基数回撤']=annual.apply(lambda r:f'{r.base_return:.2%} / {r.base_drawdown:.2%}',axis=1)
    a=annual.pivot(index='year',columns='strategy',values='收益/基数回撤').reindex(columns=NAMES).rename(columns=NAMES).reset_index()
    cumulative=d[d.window.eq('to_latest')&d.start.isin([20220101,20250101])].copy()
    cumulative['收益/基数回撤']=cumulative.apply(lambda r:f'{r.base_return:.2%} / {r.base_drawdown:.2%}',axis=1)
    c=cumulative.pivot(index='start',columns='strategy',values='收益/基数回撤').reindex(columns=NAMES).rename(columns=NAMES).reset_index()
    w=d[d.window.isin(['sessions_122','sessions_244'])].groupby(['strategy','window']).agg(
        n=('start','size'),median=('base_return','median'),p10=('base_return',lambda x:x.quantile(.1)),
        worst_return=('base_return','min'),worst_drawdown=('base_drawdown','max'))
    w.to_csv(OUT/'window_comparison.csv')
    wf=w.reset_index();wf.strategy=wf.strategy.map(NAMES)
    for col in ('median','p10','worst_return','worst_drawdown'):wf[col]=wf[col].map(lambda x:f'{x:.2%}')
    f=annual[annual.year.eq('2026')][['strategy','peak_extra','cumulative_in','longest_calendar_span','longest_trading_span','deposit_days']].copy()
    f.strategy=f.strategy.map(NAMES)
    for col in ('peak_extra','cumulative_in'):f[col]=f[col].map(lambda x:f'{x/10000:.2f}万元')
    worst=d[d.window.eq('to_latest')].groupby('strategy').agg(peak_extra=('peak_extra','max'),
        max_span=('longest_calendar_span','max'),worst_return=('base_return','min'),worst_dd=('base_drawdown','max'))
    worst.to_csv(OUT/'all_start_extremes.csv')
    worst.index=worst.index.map(NAMES);worst=worst.reset_index()
    worst.peak_extra=worst.peak_extra.map(lambda x:f'{x/10000:.2f}万元')
    for col in ('worst_return','worst_dd'):worst[col]=worst[col].map(lambda x:f'{x:.2%}')
    report='''# 15%保证金、允许补资：第一批固定策略结果

2026-11-18。历史截止2026-11-06，2026不是全年。本轮仅展示15%保证金。

## 口径

最多两手、每品种一手，50万元为初始资金和展示基数，允许及时补款。表内收益=扣费损益/50万元，基数回撤=最大损益回撤金额/50万元；不是实际总投入收益率，也不是旧报告按净值峰值计算的回撤率。

“固定”指入场政策固定，原季度训练的预测仍按当时信息使用。本轮没有重新做季度策略重选。双品种允许两条合格方向信号；固定对冲保留组合方差下降条件；相对贴水是旧的原始基差＋动量规则，不是尚缺数据的分红调整新策略。

手续费假设每边0.00002536，另加1bp滑点。主结果不含融资或机会成本，不假定借款。旧接口和旧文件保留。50万元及保证金只用于资金账，不影响新模式交易。

## 独立年度账户

每格为收益/基数回撤。最大回撤超过100%表示从盈利峰值回落超过50万元，不等于当年净亏损超过50万元。

'''+table(a)+'''

## 各年启动累计至共同末日

主文展示2022与2025启动；完整起点保留summary.csv，逐年盯市见continuous_annual.csv。不得将重置账户逐年收益相加代替持续账户。

'''+table(c)+'''

## 等长窗口与起点

同一月度＋相邻日起点网格，122日264个完整窗口、244日232个完整窗口；重叠账户不是独立样本。

'''+table(wf)+'''

## 2026年初启动：补款规模与持续期

峰值是同时未收回的追加资金；累计转入包括取回后再次转入，不能把累计转入误作资金池需求。最长自然日跨度按起止日期之差，交易日含端点；最长时长与峰值不一定属于同一次补款事件。

'''+table(f)+'''

双品种2026年初账户：7月17日补6.48万元，7月20日再补5.96万元，7月22日释放，共同峰值12.44万元。10月另有补款，其中最长一段10月15日至22日，跨度7自然日、6个交易日。全年累计转入19.78万元，期末已收回。若补入后不撤回，峰值仍12.44万元，但模拟占用持续112自然日，说明占用时长与资金调度规则有关。

## 全起点持续账户极端情况

各列分别取极值，未必来自同一起点，不能拼成一条账户路径。

'''+table(worst)+'''

2026年5月若干起点的双品种账户，追加峰值44.67万元，总净投入峰值94.67万元，最长占用29自然日；截至末日交易净亏37.98万元。累计重复转入198.88万元不是需同时准备198.88万元。期末尚未转出的22.11万元在模型终端清仓后已可释放；不将尚未到来的提款日假装已经发生。

相对贴水在2026年7月部分起点净亏52.37万元，超过初始50万元。即使最多两手、允许补资，交易损失也可以超过50万元。该规则不应因年初启动某些年份有利润就升级。

## 资金限制与交易风险的区别

固定一手的5个独立年度收益均与旧不补资固定一手相同；完整244日窗口也相同。122日窗口仅4/264条改变，至共同末日8/290条改变。新一手全部本轮起点无需追加，部分路径变化来自取消原压力储备退出，而不是实际补入现金。不能把固定一手优于旧季度基准的所有差异都归因于允许补资。

双品种2025收益提高但2026显著恶化；固定对冲长期收益偏低且2026仍亏损；冷却在部分尾部窗口改善，但早年收益和全起点持续账户仍有反例。当前没有得到收益与稳定性同时占优的新默认。

下一步优先在相同第一手上比较第二手的条件参与，以及两手组合退出/恢复；避免仅因可补资就自动开满。保留本金比例风险阈值为独立对照，不恢复为隐藏硬约束。季度重选需在新资金口径内重新验证，不能沿用旧账户最优日程冒充新结果。

## 资金与核对边界

资金账按开盘交易前、开盘交易后、结算及终端清仓检查；每次当时不足才转入。结算后释放额度最早次交易日取回；主模型不能证明实际盘中资金充足、出入金及时或涨跌停成交。盘中极值压力和额外滑点尚未在本批重新测试，不能把表中金额当作保证足够的实盘准备金。

共1,450条新交易路径、3,955条窗口/资金汇总；旧接口10条年度路径与保存账本一致；25项初始资金不影响交易检查、25项前缀检查通过，独立现金核对最大误差约2.10e−9元。股指相关206项测试通过。历史已反复使用，不是新鲜OOT；未改变页面默认。
'''
    (OUT/'report.md').write_text(report)
    print(OUT/'report.md')


if __name__=='__main__':main()
