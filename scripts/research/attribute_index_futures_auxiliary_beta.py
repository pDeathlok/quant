"""Ex-post attribution of the original three-session overlay on distinct events."""
import numpy as np
import pandas as pd
from evaluate_index_futures_first_close import CASES, OUT, PROFILE

def main():
    events=pd.read_csv(CASES/'events.csv',dtype={'entry':str,'end':str,'signal':str}).query("rule=='strong'")
    paths=pd.read_csv(CASES/'path.csv',dtype={'entry':str,'next_open':str})
    root=CASES.parent
    spots={p:pd.read_parquet(root/f'{p}_spot.parquet').set_index('trade_date').sort_index() for p in ['IF','IH','IM','IC']}
    returns=pd.DataFrame({p:s.close for p,s in spots.items()}).sort_index().pct_change(fill_method=None)
    rows=[]
    for v in events.itertuples():
        path=paths[paths.rule.eq('strong')&paths.entry.eq(v.entry)].iloc[:3]
        end=path.next_open.iloc[-1]
        s=spots[v.product]; c=spots[v.core]; m=200 if v.product in ['IC','IM'] else 300
        pair=returns.loc[:v.signal,[v.product,v.core]].tail(60)
        assert len(pair.dropna())==60
        beta=pair.iloc[:,0].cov(pair.iloc[:,1])/pair.iloc[:,1].var()
        spot=v.side*m*(s.at[end,'open']-s.at[v.entry,'open'])
        exposure=v.side*m*s.at[v.entry,'open']
        common=exposure*beta*(c.at[end,'open']/c.at[v.entry,'open']-1)
        fees=PROFILE.friction*m*(path.open.iloc[0]+path.next_open_price.iloc[-1])
        gross=v.side*m*(path.next_open_price.iloc[-1]-path.open.iloc[0])
        np.testing.assert_allclose(gross-fees,v.cap3,atol=1e-6)
        rows.append(dict(entry=v.entry,exit=end,side=v.side,core=v.core,aux=v.product,
            common=common,relative_spot=spot-common,basis_residual=gross-spot,cost=fees,net=v.cap3))
    pd.DataFrame(rows).to_csv(OUT/'beta_attribution.csv',index=False)
if __name__=='__main__':main()
