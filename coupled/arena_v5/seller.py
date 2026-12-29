"""Unilateral seller participation diagnostics. Keep the target's owner decisions enabled."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from copy import deepcopy
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import t
from arena_v4.inputs import hardware,cpu_capacity
from arena_v4.run import dump,digest
from .policies import Rule
from .run import prepare,frame_for
from .stages import ROOT
from .engine import Engine
from .verify import verify

class Decline(Rule):
    def register(self,v,r):return False

def check(args):
    base,out,ds,off,seed,c,short=args
    src=base/f'{ds}_{off}'/str(seed)/'risk'
    cfg=deepcopy(c)
    if short:cfg['hours']=8
    data=frame_for(prepare(ds,off,seed),cfg)
    hw=hardware(ds,off)
    cpu=cpu_capacity(hw[2])
    original=pd.read_parquet(src/'centers.parquet').sort_values('dc')
    # Aggregation compares like-priced physical trajectories, not a rebilling.
    records=[]
    for i in range(4):
        agents=[(Decline if i==k else Rule)(k,'markup',deepcopy(cfg)) for k in range(4)]
        z=Engine(data,hw,cpu,off,seed,agents,cfg).run()
        audit=verify(z['jobs'],z['grid'],z['centers'],hw,cpu,cfg['hours'],offset=off,config=cfg,source=data,
                     orders=z['orders'],bids=z['bids'],ledger_events=z['ledger'])
        p=out/f'{ds}_{off}'/str(seed)/f'dc{i+1}'
        p.mkdir(parents=True,exist_ok=False)
        assert not ((z['bids'].bidder==i)&(z['bids'].status!='pass')).any()
        assert not (z['jobs'].outsourced&(z['jobs'].executor==i)).any()
        after=z['centers'].sort_values('dc').iloc[i]
        before=original.iloc[i]
        assert after.sold==0 and after.credit_out==0 and before.revenue==after.revenue
        row=dict(dataset=ds,offset=off,seed=seed,dc=i+1,active=before.profit,decline=after.profit)
        for k in ['profit','electricity','transfer','auction','bought','fines','sold','credit_out','credit_in']:
            row[k]=before[k]-after[k]
        assert abs(row['profit']-(row['sold']+row['credit_in']-sum(row[k] for k in ['credit_out','fines','bought','transfer','auction','electricity'])))<1e-6
        records.append(row)
        for k,v in z.items():v.to_parquet(p/(k+'.parquet'),compression='zstd',index=False)
        audit['hashes']={q.name:digest(q) for q in p.glob('*.parquet')}
        dump(p/'verified.json',audit)
    return records

def main(source,out,small):
    out.mkdir(exist_ok=False,parents=True)
    c=json.loads((source/'configs.json').read_text())['risk']
    assert c['hours']==(8 if small else 168)
    dump(out/'config.json',dict(c,target_action='decline registration only',code_sha=digest(Path(__file__))))
    args=[(source,out,d,o,s,c,small) for d,offs in c['windows'].items() for o in offs for s in c['seeds']]
    rows=[]
    with ProcessPoolExecutor(18) as pool:
        for f in as_completed(pool.submit(check,u) for u in args):rows+=f.result()
    r=pd.DataFrame(rows).sort_values(['offset','dc','seed'])
    r.to_csv(out/'per_seed.csv',index=False)
    g=r.drop(columns='seed').groupby(['dataset','offset','dc'])
    m=g.mean()
    if not small:
        assert g.size().eq(5).all()
        ci=t.ppf(.975,4)*g.profit.std()/np.sqrt(5)
        m['lo']=m.profit-ci
        m['hi']=m.profit+ci
    m.to_csv(out/'mean.csv')
    print(m.round(3).to_string())
    print('PASS',len(rows),'unilateral trajectories')
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),'--smoke' in sys.argv)
