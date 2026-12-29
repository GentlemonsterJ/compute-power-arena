"""Controlled price experiment. No revaluation of historical deliveries."""
from .stats import ROOT as R
import pandas as pd, numpy as np, json
from concurrent.futures import ThreadPoolExecutor
from pandas.testing import assert_frame_equal

folder=R/'controlled'
def read(f):
    z=json.loads(f.read_text())
    m=z['metrics']
    c=z['centers'][m['target']-1]
    assert abs(c['revenue']-c['local_rev']-c['public_rev'])<1e-7
    c['local_fines']=c['fines']-c['public_fine']
    c['peer_net']=c['sold']+c['credit_in']-c['bought']-c['credit_out']-c['auction']-c['transfer']
    c['other_energy']=c['electricity']-c['public_electricity']
    c['other_net']=c['local_rev']+c['peer_net']-c['local_fines']-c['other_energy']
    assert abs(c['other_net']+c['public_margin']-c['profit'])<1e-7
    if m['opp']=='flat':
        g=f.parent;h=g.parent.parent/'raise'/g.name
        for tab,tm,cols in [('orders','time','job_id time owner registered valid executor decision best_cost hours'),
                            ('quotes','time','job_id dc time unit_price start public observed_win n_registered')]:
            def prefix(d):
                a=pd.read_parquet(d/(tab+'.parquet'),columns=cols.split(),use_threads=False)
                return a[a[tm]<84].reset_index(drop=True)
            assert_frame_equal(prefix(g),prefix(h),check_exact=True)
    return c

def main():
    fs=sorted((folder/'main').glob('*/*/*/*/ok.json'))
    assert len(fs)==320
    with ThreadPoolExecutor(max_workers=6) as pool:a=pd.DataFrame(pool.map(read,fs))
    a.to_csv(folder/'centers.csv',index=False)
    head=['window','arm','opp']
    cols='profit public_n public_bids public_rev public_fine public_electricity public_margin other_net local_rev local_fines peer_net other_energy electricity gpu_util'.split()
    b=a.groupby(head+['seed'])[cols].mean()
    b.to_csv(folder/'ledgers_by_seed.csv')
    c=b.groupby(head).mean()
    c.to_csv(folder/'ledger.csv')
    k=[]
    for w,x in b.reset_index().groupby('window'):
        programs={(a,o):v.set_index('seed')[cols].sort_index() for (a,o),v in x.groupby(['arm','opp'])}
        for l,r in [(('E01',o),('E10',o)) for o in ('flat','raise')]+[((a,'raise'),(a,'flat')) for a in ('E01','E10')]:
            d=programs[l]-programs[r]
            assert len(d)==5
            h=d.std()*2.7764451052/np.sqrt(5)
            for col,avg in d.mean().items():
                k.append(dict(window=w,contrast=' '.join(l)+' - '+' '.join(r),metric=col,mean=avg,low=avg-h[col],high=avg+h[col]))
    z=pd.DataFrame(k)
    z.to_csv(folder/'ledger_ci.csv',index=False)
    print('160 pairs checked before hour 84 and all 320 center ledgers reconstructed')
    print(c.round(2).loc[['Kestrel W1','Kestrel W2']].to_string())
if __name__=='__main__':main()
