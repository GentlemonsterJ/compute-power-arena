"""Forward-only, out-of-policy calibration check. No re-pricing of executed offers."""
from collections import deque, defaultdict
import numpy as np
import pandas as pd
from .analyze import OUT, ROOT, par, save
from .demand import C

def probe(df):
    # Each value here belongs to this provider alone. Auction sequence deals
    # with simultaneous events. The current result is added AFTER the forecast.
    rows=[]
    for dc,dt in df.groupby('dc'):
        events=defaultdict(deque)
        for r in dt.sort_values('market_seen').itertuples():
            col=events[(r.n_registered,r.unit_price)]
            while col and col[0][0]<r.market_seen-C['lookback']:col.popleft()
            assert not col or col[-1][0]<r.market_seen
            mass=C['prior_count']
            hat=(mass*r.win_p+sum(v for _,v in col))/(mass+len(col))
            rows.append(dict(dc=dc+1,seq=int(r.market_seen)+1,job=r.job_id,unit=r.unit_price,
                             p=r.win_p,group_n=len(col),adjusted=hat,won=int(r.observed_win)))
            col.append((r.market_seen,int(r.observed_win)))
    return pd.DataFrame(rows)

def main():
    stats=[];data=[]
    for r in pd.read_csv(OUT/'main_paths.csv').query("arm=='joint'").itertuples():
        d=probe(par(ROOT/r.folder,'quotes').query('public'))
        assert len(d)==r.public_bids
        assert np.isclose((d.p-d.won).pow(2).mean(),r.brier)
        data.append(d.assign(window=r.window,seed=r.seed))
        stats.append(dict(window=r.window,seed=r.seed,n=len(d),model=d.p.mean(),adjusted=d.adjusted.mean(),won=d.won.mean(),
                          brier=(d.p-d.won).pow(2).mean(),brier_adj=(d.adjusted-d.won).pow(2).mean(),
                          observations=d.group_n.mean()))
    pd.concat(data,ignore_index=True).to_parquet(OUT/'reliability.parquet',index=False)
    s=save(pd.DataFrame(stats),'reliability_seeds')
    print(save(s.drop(columns='seed').groupby('window').mean().reset_index(),'reliability').round(4).to_string(index=False))

if __name__=='__main__':main()
