"""Cash flow reconciliation and paired full vs no-market reruns, balanced V6 D."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from arena_v6 import run as v
from .run import alternatives,layout_in_worker,HERE
from arena_v4.run import digest

class NoMarket(v.Manager):
    def dispatch(self,view,job):
        return replace(super().dispatch(view,job),ask=False)

def replay(args):
    ds,off,seed,layout,out=args
    p=Path('full')/f'{ds}_{off}'/str(seed)
    item=alternatives(ds,off)[layout]
    with layout_in_worker(ds,off,item):
        manager=v.Manager
        try:
            v.Manager=NoMarket
            m,dc=v.one(ds,off,seed,'full','no_market',out/layout,168)
        finally:
            v.Manager=manager
    assert m['trades']==m['ask']==m['service']==m['transfer']==m['credit']==0
    ref=pd.read_parquet(out/layout/p/'no_market/jobs.parquet',columns=v.FROZEN)
    for q in dc:q['layout']=layout
    penalties=[]
    for a in ['park','ewa','fp']:
        folder=HERE/'data'/layout/p/a
        check=json.loads((folder/'verified.json').read_text())
        assert check['verified'] and digest(folder/'jobs.parquet')==check['hashes']['jobs.parquet']
        j=pd.read_parquet(folder/'jobs.parquet')
        pd.testing.assert_frame_equal(j[v.FROZEN],ref,check_exact=True)
        j=j[j.arrival>=0]
        fall=j[j.status=='terminated']
        f=fall[fall.tier=='Flexible']
        np.testing.assert_allclose(f.fine,.85*f.customer)
        for kind,z in [('all',j),('terminated',fall),('flexible_terminated',f),('flexible_not_started',f[f.start.isna()])]:
            penalties.append(dict(window=m['window'],layout=layout,seed=seed,arm=a,cohort=kind,orders=len(z)/4,
                                  customer=z.customer.sum()/4,fines=z.fine.sum()/4,remaining=(z.customer-z.fine).sum()/4))
    return dc,penalties

def main(out,n):
    out.mkdir(parents=True,exist_ok=False)
    tasks=[(d,o,s,k,out) for d,offs in v.CFG['windows'].items() for o in offs for s in v.CFG['seeds']
           for k,l in alternatives(d,o).items() if l['balanced']]
    assert len(tasks)==75
    with ProcessPoolExecutor(n) as pool:
        res=list(pool.map(replay,tasks))
    base=pd.DataFrame([row for dc,_ in res for row in dc])
    base.to_csv(out/'no_market_centers.csv',index=False)
    mix=pd.DataFrame([row for _,pen in res for row in pen])
    mix.to_csv(out/'cohorts.csv',index=False)
    mix.groupby(['window','arm','cohort'])[['orders','customer','fines','remaining']].mean().to_csv(out/'cohort_means.csv')
    keys=['window','seed','layout','dc']
    obs=pd.read_csv(HERE/'data/centers.csv').query("arm in ['park','ewa','fp']")
    fin='revenue sold bought credit_in credit_out fines electricity auction transfer profit'.split()
    pair=obs.merge(base[keys+fin],on=keys,how='inner',suffixes=('','_local'),validate='m:1')
    assert len(pair)==900 and not pair.duplicated(keys+['arm']).any()
    np.testing.assert_allclose(pair.revenue,pair.revenue_local,rtol=0,atol=1e-7)
    pair['net_service']=pair.sold-pair.bought+pair.credit_in-pair.credit_out
    pair['fines_saved']=pair.fines_local-pair.fines
    pair['electricity_saved']=pair.electricity_local-pair.electricity
    pair['change']=pair.profit-pair.profit_local
    np.testing.assert_allclose(pair.change,pair.net_service+pair.fines_saved+pair.electricity_saved-pair.auction-pair.transfer,rtol=0,atol=1e-7)
    pair.to_csv(out/'paired_centers.csv',index=False)
    cols=fin+['profit_local','net_service','fines_saved','electricity_saved','change']
    for tag,x in [('per_dc',['dc']),('mean_dc',[])]:
        dims=['arm','seed']+x
        weeks=pair.groupby(['window']+dims)[cols].mean().reset_index()
        ds=weeks.assign(window=weeks.window.str.split().str[0]).groupby(['window']+dims)[cols].mean().reset_index()
        summary=pd.concat([weeks,ds]).groupby(['window','arm']+x)
        m=summary[cols].mean()
        m['customer_share_pct']=100*m.revenue/(m.revenue+m.sold)
        m['increment_pct_of_local']=100*m.change/m.profit_local
        m['ci_half_width']=summary.change.std()*t.ppf(.975,4)/np.sqrt(5)
        m.to_csv(out/(tag+'.csv'))
        if not x:
            print(m[['revenue','sold','fines','electricity','profit','profit_local','change','ci_half_width','customer_share_pct']].round(4).to_string())
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('out',type=Path)
    a.add_argument('--workers',type=int,default=20)
    opt=a.parse_args()
    main(opt.out,opt.workers)
