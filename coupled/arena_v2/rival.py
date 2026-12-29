"""Offline seller best responses to one rival price step. Fixed sealed starts, owner SLA, auction draw and costs."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from environment import allocation_rng
from planning import RULES
from engine import ROOT,DESIGN
D=ROOT/'rival'
ladder=RULES['offer_prices']
alpha=1-RULES['delivery_hazard']
def evaluate(args):
    a,d,o,k=args
    folder=ROOT/'runs'/a/f'{d}_{o}'/str(k)
    t=pd.read_parquet(folder/'competition.parquet')
    events=[]
    if len(t)==0:return events
    for job,rows in t.groupby('job_id'):
        ids=sorted(rows.bidder.tolist())
        sellers={r.bidder:r for r in rows.itertuples()}
        prices={i:sellers[i].price for i in ids}
        assert all(p in ladder for p in prices.values())
        fallback=sellers[ids[0]].reserve
        draw={}
        def winner(q):
            costs={i:price*sellers[i].hours+sellers[i].extra for i,price in q.items() if price is not None}
            opt=min(costs.values(),default=fallback)
            if opt>=fallback:return -1
            tied=sorted(i for i,c in costs.items() if c==opt)
            if len(tied) not in draw:
                draw[len(tied)]=int(allocation_rng(k,str(job)).integers(len(tied)))
            return tied[draw[len(tied)]]
        actual=winner(prices)
        for i,s in sellers.items():
            assert actual==(-1 if s.factual_executor==s.owner else s.factual_executor)
            def gain(p,market):
                return alpha*(p*s.hours)-s.cost if p is not None and winner({**market,i:p})==i else 0.
            def best(market):
                options=[(gain(p,market),p) for p in [None]+ladder]
                return max(options,key=lambda e:e[0])
            baseline,bid=best(prices)
            assert abs(baseline-s.max_positive_joint)<1e-7
            for rival in ids:
                if rival==i:continue
                for step in (-1,1):
                    pos=ladder.index(prices[rival])+step
                    if not 0<=pos<len(ladder):continue
                    changed={**prices,rival:ladder[pos]}
                    other,bid2=best(changed)
                    regret=other-gain(bid,changed)
                    assert regret>=-1.e-9
                    events.append(dict(arm=a,dataset=d,offset=o,seed=k,job_id=job,dc=i+1,rival=rival+1,step=step,
                          old_rival=prices[rival],new_rival=ladder[pos],old_best=bid,new_best=bid2,
                          old_gain=baseline,new_gain=other,old_action_loss=regret,
                          actual_winner_flip=actual!=winner(changed),best_flip=bid!=bid2,
                          bid_to_bid=bid is not None and bid2 is not None and bid!=bid2,
                          loss_gt_cent=regret>.01,loss_gt_ten=regret>.1,loss_gt_one=regret>1))
    return events
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    runs=[(a,d,o,k) for a in DESIGN['arms'] for d,offs in DESIGN['windows'].items() for o in offs for k in DESIGN['seeds']]
    ready=[t for t in runs if (ROOT/'runs'/t[0]/f'{t[1]}_{t[2]}'/str(t[3])/'metrics.json').exists()]
    with ProcessPoolExecutor(5) as pool:df=pd.DataFrame([x for z in pool.map(evaluate,ready) for x in z])
    df.to_parquet(D/'cases.parquet',index=False)
    cols=['actual_winner_flip','best_flip','bid_to_bid','loss_gt_cent','loss_gt_ten','loss_gt_one']
    key=['arm','dataset','offset','seed','job_id']
    orders=df.groupby(key)[cols].max().astype(int)
    orders.to_csv(D/'orders.csv')
    agg=orders.groupby(['arm','dataset'])
    a=agg.sum()
    a['multi_orders']=agg.size()
    for c in cols:a[c+'_pct']=100*a[c]/a.multi_orders
    a.reset_index().to_csv(D/'orders_by_arm.csv',index=False)
    b=df.groupby(['arm','dataset','step'])[cols+['old_action_loss']].mean()
    b['cases']=df.groupby(['arm','dataset','step']).size()
    b.to_csv(D/'by_step.csv')
    for p in ready:
        i=ROOT/'runs'/p[0]/f'{p[1]}_{p[2]}'/str(p[3])/'metrics.json'
        assert json.loads(i.read_text())['trade_multi_n']==orders.groupby(level=[0,1,2,3]).size().get(p,0)
    print('Verified',len(ready),'runs',len(df),'step comparisons',len(orders),'multi orders')
