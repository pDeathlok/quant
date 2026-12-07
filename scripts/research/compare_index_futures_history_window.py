"""One preregistered 60-month contrast, keeping the 12-month recency decay."""
import json
from pathlib import Path
import pandas as pd
import evaluate_index_futures_action_models as models

OUT=models.ROOT/'action_history_window'


def register() -> None:
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=dict(date='2026-11-18',lookbacks=[36,60],decay_months=12,alpha=20,
        design='Additional60month contrast: original2022+ vs added2020/21causal labels. Compare with same two36month arms; isolate extra data from window change. No scanning other windows or choosing winner by2026.',
        unchanged='40dates/4quarters; features,labels,actions,profiles,quarterly maturity and evaluation rows unchanged; fixed primary policy. No continuous strategy or deployment.',
        early='Preserve documented causal warmup fallback; full-maturity sensitivity retained in36monthstudy. Do not claim early fallback is fully trained QVIX.',
        limit='Same repeatedly researched historical evaluation, not independent confirmation.')
    p=OUT/'protocol.json';body=json.dumps(protocol,indent=2)
    if p.exists() and p.read_text()!=body:raise RuntimeError('Frozen protocol changed')
    p.write_text(body)


def main() -> None:
    register();early=pd.read_parquet(models.ROOT/'action_history_extension/early_training_labels.parquet')
    models.LOOKBACK_MONTHS=60
    for arm,data in [('original60',early.iloc[:0]),('extended60',early)]:
        target=OUT/arm;target.mkdir(exist_ok=True);(target/'protocol.json').write_bytes((OUT/'protocol.json').read_bytes())
        models.OUT=target;models.main(extra_data=data)
    paths={'original36':models.ROOT/'action_models','extended36':models.ROOT/'action_history_extension/all_causal',
           'original60':OUT/'original60','extended60':OUT/'extended60'}
    combined=pd.concat([pd.read_csv(p/'summary.csv',dtype={'year':str}).assign(arm=a) for a,p in paths.items()])
    combined.to_csv(OUT/'four_arm_summary.csv',index=False)
    print(combined[combined.profile.eq('quote_slip1_m15')&combined.scope.eq('all')&combined.year.isin(['2025','2026'])&combined.model.eq('ridge_account')].to_string(index=False))


if __name__=='__main__':
    import sys
    if '--register-only' in sys.argv:register()
    else:main()
