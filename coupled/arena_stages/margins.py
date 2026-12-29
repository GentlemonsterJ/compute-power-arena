"""Ex-post joint margin screen. The witness seller must satisfy both thresholds."""
import pandas as pd,numpy as np
from evolve import taskpath
from stats import LAND,MAIN,PROTO
def calculate():
    runs=pd.read_csv(LAND/'main.csv')
    out=[]
    for row in runs.itertuples():
        for off in PROTO['offsets'][row.dataset]:
            for seed in PROTO['seeds']:
                sub=taskpath(row.tag,row.dataset,off,seed)
                m=pd.read_parquet(sub/'competition.parquet')
                o=pd.read_parquet(sub/'trade_orders.parquet')
                n=len(o)
                if len(m):
                    good=m[m.competitive.astype(bool)].copy()
                    good['threshold']=good[['margin_loss','max_positive_joint']].min(axis=1)
                    scores=good.groupby('job_id').threshold.max()
                    w=o.job_id.map(scores).fillna(0.)
                else:w=pd.Series(0.,index=o.index)
                assert (w>1.e-10).sum()==o.competitive.sum()
                for threshold in (1.e-10,.001,.01,.10,1.0):
                    x=w>threshold
                    out.append(dict(dataset=row.dataset,offset=off,tag=row.tag,seed=seed,threshold=threshold,
                                jobs=n,competitive_n=x.sum(),orders_pct=100*x.mean(),
                                work_pct=100*o.ref_h[x].sum()/o.ref_h.sum(),deals=(x&o.deal).sum()))
    z=pd.DataFrame(out)
    z.to_csv(LAND/'margin_by_seed.csv',index=False)
    a=z.drop(columns='offset').groupby(['dataset','tag','threshold','seed']).mean()
    a.groupby(['dataset','tag','threshold']).mean().to_csv(LAND/'margin.csv')
    a.groupby(['dataset','tag','threshold']).std().to_csv(LAND/'margin_sd.csv')
if __name__=='__main__':calculate()
