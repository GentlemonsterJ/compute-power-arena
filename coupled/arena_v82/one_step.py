"""Hold pre-decision state fixed and intervene before clearing. Never feed this back."""
from unittest.mock import patch
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import pandas as pd
import numpy as np
from . import run
from .prices import estimate,optimize
ROOT=run.ROOT
base_quote=run.Bidder.quote

def probe(self,v,r,roster,records):
    bid=base_quote(self,v,r,roster)
    a=self.decisions[-1]
    p=np.frombuffer(a['price_prob'],np.float64)
    candidates=np.frombuffer(a['value_curve'],np.float64)
    t,_,keep=self.options
    c=self.cost
    g=self.space.grid
    full=estimate(self.space,'C',self.memory.events,self.dc,v.now,r,roster,self.weight)[0]
    k,b,val,margin,best=optimize(g,keep,c,r.hours,full,a['avoided_bill'])
    np.testing.assert_allclose(full,p,atol=5.1e-9,rtol=1e-10)
    np.testing.assert_allclose(val,candidates,atol=5.1e-9,rtol=1e-10)
    assert k==a['action'] and bid.start==t[b]
    alt=self.power.predict(v,(),t,r.est,r.gpu,'no_commit')
    prior=estimate(self.space,'B',self.memory.events,self.dc,v.now,r,roster,self.weight)[0]
    cs=self.opp+self.bias*r.hours
    for factor,cost,prob,other in [
        ('ties',c,prior,a['avoided_bill']),
        ('resource',self.fc['cost']+self.original+self.bias*r.hours,full,a['avoided_bill']),
        ('rival_award',c,full,0.),
        ('announced_and_rival',alt['cost']+cs,full,0.),
        ('grid_forecast',self.fc['hist_cost']+cs,full,0.)]:
        kk,bb,values,_,_=optimize(g,keep,cost,r.hours,prob,other)
        abstain=values[kk]<=0.
        fixed=0. if abstain else full[kk]*(g[kk]*r.hours*keep[bb]-c[bb]+a['avoided_bill'])
        loss=val[k]-fixed
        if loss < -1e-8:raise ValueError('negative optimality loss')
        records.append(dict(job_id=r.id,dc=self.dc+1,time=v.now,roster_n=len(roster),factor=factor,price=g[k],start=t[b],
            alt_price=np.nan if abstain else g[kk],alt_start=np.nan if abstain else t[bb],
            abstain=abstain,reprice=not abstain and kk!=k,reschedule=not abstain and abs(t[b]-t[bb])>1e-7,
            loss=max(0.,loss),cent=loss>=.01,ten_cent=loss>=.1,full_value=val[k],alternative_under_full=fixed))
    return bid

def trial(task):
    r,s,step,arm,target,hours,group=task
    ref=ROOT/'runs'/group/f"{r['dataset']}_{r['offset_h']}"/str(r['seed'])/'self'/f'E{step:02d}'
    out=ROOT/'direct'/group/(ref.parents[2].name+'_'+str(r['seed'])+'_'+ref.name+'.parquet')
    out.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    def tap(a,v,m,roster):return probe(a,v,m,roster,rows)
    with patch.object(run.Bidder,'quote',tap):
        y,_,_=run.play(r,['model']*4,s,step,hours)
    for f in ['jobs','ledger','bids','grid','centers','feedback','quotes','orders']:
        pd.testing.assert_frame_equal(y[f],pd.read_parquet(ref/(f+'.parquet')),check_exact=True,check_dtype=False)
    assert len(rows)==len(y['quotes'].query('public'))*5
    df=pd.DataFrame(rows).assign(seed=r['seed'],window=r['window'],tick=step/100)
    df.to_parquet(out,index=False,compression='zstd')
    return out
def stats(fs):
    x=pd.concat([pd.read_parquet(f) for f in fs])
    keys=['window','tick','factor']
    sd=x.groupby(keys+['seed']).agg(n=('job_id','size'),reprice=('reprice','mean'),reschedule=('reschedule','mean'),abstain=('abstain','mean'),mean_loss=('loss','mean'),cent=('cent','mean'),ten_cent=('ten_cent','mean')).reset_index()
    for f in ['reprice','reschedule','abstain','cent','ten_cent']:sd[f]*=100
    out=fs[0].parent
    sd.to_csv(out/'seeds.csv',index=False)
    sd.drop(columns='seed').groupby(keys).mean().reset_index().to_csv(out/'means.csv',index=False)
    print('verified replays',len(fs),'probes',len(x))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--workers',type=int,default=6);a.add_argument('--smoke',action='store_true')
    o=a.parse_args()
    o.seeds=None;o.windows=None;o.stages=['E'];o.ticks=[10,1];o.group='smoke' if o.smoke else 'main';o.mixed=False
    with ProcessPoolExecutor(max_workers=o.workers,mp_context=run.e.mp.get_context('fork')) as ex:
        fs=[]
        for f in as_completed([ex.submit(trial,r) for r in run.jobs(o)]):
            fs.append(f.result());print(len(fs),fs[-1].name,flush=True)
        stats(fs)
