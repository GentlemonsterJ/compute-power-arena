"""Expand compact no-bid retries and recover the exact pre-draw state of all EWA decisions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.ewa import ROOT,B,RUNS,CFG,C,COEF,names,probabilities_at_decisions

def learning(log):
    parts=[]
    for dc,x in log.groupby('dc'):
        y=x.sort_values('update').copy()
        a=np.vstack([np.full(len(COEF),C['initial_attraction']),y[names('A')].values])
        prior=np.r_[C['initial_experience'],y.N.values]
        y[names('preA')]=a[y.seen_updates.values]
        y['preN']=prior[y.seen_updates.values]
        parts.append(y.join(probabilities_at_decisions(y,dc)))
    return pd.concat(parts).sort_values(['dc','decision'])

def rounds(orders,logs,inputs):
    # Every retry follows an auction with no valid bids. Only the last
    # attempt can have a valid quote or payment in this market.
    count=orders.attempts.to_numpy()
    ids=np.repeat(np.arange(len(orders)),count)
    k=np.arange(len(ids))-np.repeat(count.cumsum()-count,count)
    final=k==count[ids]-1
    v=inputs.iloc[ids].reset_index(drop=True)
    t=np.minimum(v.arrival_time+k*CFG['retry_s'],v.due_time)
    price=np.where(t==v.due_time,v.max_price,v.min_price+(v.max_price-v.min_price)*(t-v.arrival_time)/(v.due_time-v.arrival_time))
    out=v[['row_id','job_id']].copy()
    out['round']=k;out['auction_s']=t;out['market_price']=price
    for col in ['winner','revenue','penalty','bid_dc0','bid_dc1','bid_dc2','bid_dc3']:
        out[col]=np.where(final,orders[col].values[ids],-1 if col=='winner' else np.nan if col.startswith('bid') else 0.)
    out['status']=np.where(final,orders.status.to_numpy()[ids],'retry')
    for i in range(4):
        co=logs[logs.dc==i].set_index('row_id').coefficient.reindex(orders.row_id)
        out[f'coefficient_dc{i}']=np.where(final,co.values[ids],np.nan)
        out[f'return_dc{i}']=np.where(out.winner==i,out.revenue-out.penalty,0)
    assert np.array_equal(orders.last_bid_s.values,out.auction_s[final].values)
    assert np.isclose(orders.revenue.sum(),out.revenue.sum())
    return out.sort_values(['auction_s','market_price','row_id'],ascending=[True,False,True])

def extract(dataset,seed,method,out):
    out.mkdir(exist_ok=True,parents=True)
    path=ROOT/dataset
    log=pd.read_parquet(path/'learning'/str(seed)/(method+'.parquet'))
    trades=pd.read_parquet(path/'orders'/str(seed)/(method+'.parquet'))
    inputs=pd.read_parquet(B/dataset/'inputs'/f'{seed}.parquet')
    for key,frame in [('attempts',rounds(trades,log,inputs)),('learning',learning(log)),('orders',trades)]:
        frame.to_csv(out/f'{dataset}_{seed}_{method}_{key}.csv.gz',index=False,na_rep='NA',compression={'method':'gzip','compresslevel':2})
        print(key,len(frame))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=['kestrel','alibaba'])
    p.add_argument('seed',type=int)
    p.add_argument('method',choices=list(RUNS))
    p.add_argument('--output',type=Path,default=ROOT/'expanded')
    args=p.parse_args()
    extract(args.dataset,args.seed,args.method,args.output)
