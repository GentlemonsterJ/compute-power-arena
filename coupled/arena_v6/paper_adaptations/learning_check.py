"""Post-hoc network checks and reconstruction of allowed peer information on all RL quotes."""
from collections import deque
from pathlib import Path
import argparse,json
import pandas as pd
import numpy as np
import torch
from .runner import nets, HERE, PLAN
from concurrent.futures import ProcessPoolExecutor

def changes(root):
    rows=[]
    for kind in ['mahrl','dron','nfsp']:
        for f in sorted((root/kind/'fit').glob('*/*/trained.json')):
            a=json.loads(f.read_text())
            ds,seed=a['dataset'],a['seed']
            for dc,net in enumerate(nets(kind,ds,seed),1):
                modules=net.models if kind=='mahrl' else [net.q]+([net.avg] if kind=='nfsp' else [])
                old=[[p.detach().clone() for p in m.parameters()] for m in modules]
                net.load(f.parent/f'dc{dc}.pt')
                for name,m,b in zip(['upper','lower','v','q'] if kind=='mahrl' else ['q','average'],modules,old):
                    delta=sum(float((x-y).square().sum().detach()) for x,y in zip(m.parameters(),b))**.5
                    assert np.isfinite(delta)
                    rows.append(dict(arm=kind,dataset=ds,seed=seed,dc=dc,network=name,change_l2=delta))
    d=pd.DataFrame(rows)
    assert len(d)==280
    return d

def peer_check(arg):
    arm,folder=arg
    orders=pd.read_parquet(folder/'orders.parquet',columns=['route','job_id','time','unit_price','executor','registered'])
    pubs=orders[orders.route=='public']
    quotes=pd.read_parquet(folder/'quotes.parquet',columns=['job_id','public','dc','roster','observation'])
    records={}
    for r in quotes[quotes.public].itertuples(): records.setdefault(r.job_id,[]).append(r)
    prior=deque(maxlen=64)
    total=0
    mx=0
    for r in pubs.itertuples():
        bids=records.pop(r.job_id,[])
        roster={int(z.dc) for z in bids}
        assert len(roster)==r.registered
        expected=[]
        for dc in range(4):
            prices=[p for attendees,i,p in prior if i==dc]
            expected.append((sum(dc in s for s,_,_ in prior)/max(1,len(prior)),
                             len(prices)/max(1,len(prior)),
                             sum(prices)/len(prices) if prices else 1.,
                             int(dc in roster)))
        for b in bids:
            assert set(json.loads(b.roster))==roster
            obs=json.loads(b.observation)
            assert obs[-13]==len(roster)/4
            actual=[v for k,e in enumerate(expected) if k!=b.dc for v in e]
            mx=max(mx,max(abs(v-w) for v,w in zip(actual,obs[-12:])))
            total+=1
        prior.append((roster,r.executor,r.unit_price))
    assert not records and mx<1e-6,(folder,mx)
    return dict(path=str(folder.relative_to(folder.parents[5])),arm=arm,bids=total,max_peer_error=mx)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=HERE/'results')
    root=ap.parse_args().root
    out=root/'checks'
    out.mkdir(exist_ok=True,parents=True)
    tasks=[(kind,root/kind/'paths'/p.layout/f'{p.dataset}_{p.offset_h}'/str(p.seed))
           for kind in ('mahrl','dron','nfsp') for p in PLAN.itertuples()]
    with ProcessPoolExecutor(8) as pool:
        df=pd.DataFrame(pool.map(peer_check,tasks))
    df.to_csv(out/'peer_information.csv',index=False)
    print(df.groupby('arm').agg({'bids':'sum','max_peer_error':'max'}))
    ch=changes(root)
    ch.to_csv(out/'network_changes.csv',index=False)
    print(ch.groupby(['arm','network']).change_l2.agg(['size','min','max']))
    print('unchanged',sum(ch.change_l2==0))
if __name__=='__main__':main()
