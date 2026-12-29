"""B sensitivity. Only strip the station premium from the published price signal.
Keep real electricity settlement, realized margin feedback and private accounts unchanged.
"""
import json
from types import SimpleNamespace
from arena_v4.supply import Supply
from . import experiment as e
from .results import pairs,pct
ROOT=e.HERE/'controls'/'price_signal'
class BaseHistory(e.CustomerReplay):
    def __init__(self,x,hw,cpu,off,seed,agents,c,signal,**kwargs):
        assert signal=='live'
        super().__init__(x,hw,cpu,off,seed,agents,c,signal,supply=Supply(hw,off,'blind'),**kwargs)

def run(task):
    p,arm=task
    original=e.CustomerReplay
    try:
        e.CustomerReplay=BaseHistory
        e.execution(('B',ROOT,p,arm,168,-1))
    finally:e.CustomerReplay=original
    rel=e.Path(p.layout)/f'{p.dataset}_{p.offset_h}'/str(p.seed)/arm
    left,right=e.HERE/'runs/B'/rel,ROOT/rel
    def load(table):return [e.pd.read_parquet(d/(table+'.parquet')) for d in (left,right)]
    live,ref=[json.loads((d/'metrics.json').read_text())[0] for d in (left,right)]
    a,b=load('grid')
    cols=lambda name:[name+str(i) for i in range(1,5)]
    e.np.testing.assert_array_equal(a[cols('price')].values,a[cols('published')].values)
    e.np.testing.assert_allclose(b[cols('published')].values,e.np.repeat(b.base_price.values[:,None],4,1))
    e.np.testing.assert_array_equal(a[['base_price','demand_mw']].values,b[['base_price','demand_mw']].values)
    x,y=[j[j.arrival>=0].set_index('job_id') for j in load('jobs')]
    both=x.start.notna()&y.start.notna()
    s,t=[z[z.owner.eq(-1)].set_index(['job_id','bidder']).sort_index() for z in load('bids')]
    e.pd.testing.assert_index_equal(s.index,t.index)
    called=(s.status.eq('valid')&t.status.eq('valid'))
    delta={k:live[k]-ref[k] for k in ['profit','electricity','public_margin','gpu_util','coverage','public_multi_rate','trades']}
    return dict(window=p.window,seed=p.seed,layout=p.layout,arm=arm,**delta,
        changed_start_pct=pct((both&(x.start-y.start).abs().gt(1e-7)).sum(),both.sum()),
        changed_entry_pct=100*(s.status!=t.status).mean(),
        both_bid=int(called.sum()),changed_bid_pct=pct((called&s.unit_price.ne(t.unit_price)).sum(),called.sum()),
        changed_public_winner_pct=100*(x[x.public].owner!=y[y.public].owner).mean(),
        changed_call_pct=100*(x[~x.public].asked!=y[~y.public].asked).mean(),
        price_mad=e.np.abs(a.loc[a.q.between(0,671),cols('price')].values-b.loc[b.q.between(0,671),cols('price')].values).mean())
if __name__=='__main__':
    p=e.argparse.ArgumentParser()
    p.add_argument('--subset',default='balanced')
    p.add_argument('--workers',type=int,default=15)
    args=p.parse_args()
    arms=['fp','park','ewa','mahrl','dron','nfsp']
    tasks=[(SimpleNamespace(**r._asdict()),arm) for r in e.plans(args.subset).itertuples(index=False) for arm in arms]
    rows=[]
    with e.ProcessPoolExecutor(max_workers=min(len(tasks),args.workers),mp_context=e.mp.get_context('fork')) as pool:
        for f in e.as_completed(pool.submit(run,t) for t in tasks):
            z=f.result();rows.append(z);print(len(rows),z['window'],z['seed'],z['arm'],round(z['profit'],3))
    if args.subset=='balanced':
        e.write(ROOT/'design.json',dict(code=e.digest(e.HERE/'price_signal.py'),published='historical base only',settlement='live',effect='B live minus base-only forecast'))
        frame=e.pd.DataFrame(rows).sort_values(['window','arm','seed'])
        frame.to_csv(ROOT/'paired.csv',index=False)
        frame.groupby(['window','arm']).mean(numeric_only=True).drop(columns='seed').to_csv(ROOT/'means.csv')
        pairs(frame,['profit','coverage','gpu_util','electricity'],['window','arm']).to_csv(ROOT/'ci.csv',index=False)
