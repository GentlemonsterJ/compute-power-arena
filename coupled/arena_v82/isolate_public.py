"""Change only past rival transaction prices in the focal forecast, never an actual bid.
The running world always follows the recorded raise regime, including posterior weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from itertools import product
import numpy as np
import pandas as pd
from .controlled import run,D,Fixed,Pricing,controlled_price
from .prices import estimate,optimize
base=Fixed.quote
def trial(args):
    row,target,step=args
    ref=D/'main'/f"{row['dataset']}_{row['offset_h']}"/str(row['seed'])/'raise'/f'E{step:02d}_dc{target+1}'
    rows=[]
    def observe(a,v,r,registered):
        bid=base(a,v,r,registered)
        if a.dc!=target or v.now<84:return bid
        events=a.memory.events[-128:]
        def visible(e):return e['now']>=84 and e['winner']!=a.dc and e['price'] is not None
        assert all(e['now']<=v.now and (not visible(e) or e['price']==.30) for e in events)
        alternative=[dict(e,price=.20) if visible(e) else e for e in events]
        t,_,keep=a.options;g=a.space.grid
        def best(history):
            p=estimate(a.space,'C',history,a.dc,v.now,r,registered,a.weight)[0]
            k,b,val,_,_=optimize(g,keep,a.cost,r.hours,p,a.decisions[-1]['avoided_bill'])
            return k,b,val,p
        i,j,val,p=best(events);u,z,alt,p0=best(alternative)
        assert a.decisions[-1]['action']==i and t[j]==bid.start
        np.testing.assert_allclose(p,np.frombuffer(a.decisions[-1]['price_prob'],np.float64),atol=5.1e-9,rtol=1e-10)
        n=sum(map(visible,events))
        if not n or len(registered)==1:assert (i,j)==(u,z)
        assert alt[u]>0 and val[i]>0
        rows.append(dict(window=row['window'],seed=row['seed'],target=target+1,arm=f'E{step:02d}',job_id=r.id,hour=v.now,
                    public_round=len(a.memory.events)+1,bidders=len(registered),changed_history_n=n,
                    price=g[i],shadow_price=g[u],p_real=p[i],p_shadow=p0[u],start=t[j],shadow_start=t[z],
                    reprice=i!=u,delta=g[i]-g[u],reschedule=abs(t[j]-t[z])>1e-7,model_gap=val[i]-val[u]))
        return bid
    roles=['raise']*4;roles[target]='model'
    with patch.object(run,'Bidder',Fixed),patch.object(Fixed,'quote',observe),patch.object(Pricing,'decide',controlled_price):
        y,_,_=run.play(row,roles,'E',step,168)
    for tab in ['quotes','jobs','ledger','grid','orders','bids','feedback','sales','announcements','centers']:
        expected=pd.read_parquet(ref/(tab+'.parquet'))
        if tab=='announcements':
            # Arrow restores nested lists as arrays while the event bus uses tuples.
            expected['registered']=expected['registered'].map(tuple)
        pd.testing.assert_frame_equal(expected,y[tab],check_exact=True,check_dtype=False)
    return rows
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=16)
    n=parser.parse_args().workers
    samples=[x for x,m,_,_ in run.v8.jobs('main') if m=='joint']
    tasks=list(product(samples,range(4),[10,1]))
    with ProcessPoolExecutor(max_workers=n,mp_context=run.e.mp.get_context('fork')) as pool:
        frames=list(pool.map(trial,tasks))
    assert len(frames)==160
    x=pd.DataFrame([r for rows in frames for r in rows])
    x.to_parquet(D/'direct_history.parquet',index=False)
    out=[]
    for scope,df in [('all',x),('multi',x[x.bidders>=2]),('exposed',x[(x.bidders>=2)&(x.changed_history_n>0)])]:
        z=df.groupby(['window','arm','seed']).agg(n=('job_id','size'),changes=('reprice','sum'),reprice_pct=('reprice','mean'),
                    delta=('delta','mean'),reschedule_pct=('reschedule','mean'),gap=('model_gap','mean')).reset_index()
        z[['reprice_pct','reschedule_pct']]*=100
        out.append(z.assign(scope=scope))
    z=pd.concat(out)
    z.to_csv(D/'direct_seeds.csv',index=False)
    q=z.groupby(['window','arm','scope'])
    ag=q[['n','changes','reprice_pct','delta','reschedule_pct','gap']].mean().assign(n_seeds=q.size())
    ag.to_csv(D/'direct_means.csv')
    print('verified',len(frames),'probed',len(x));print(ag.round(4).to_string())
if __name__=='__main__':main()
