"""Exploratory closed-loop correction after the frozen V8 experiment.

Run only as a separate process. A scoped dependency override keeps the original
source hashes, policies and archives untouched. Each process runs one path at
a time. The estimator's only extra argument is this bidder's own past decisions.
"""
import argparse
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
from . import run, agent
from .demand import estimate, C
from .analyze import ROOT

def correct(p,history,now_seq,n):
    wins=np.zeros(15);count=np.zeros(15)
    for h in reversed(history):
        if h['market_seen']>=now_seq: raise ValueError('out-of-order history')
        if now_seq-h['market_seen']>C['lookback']:break
        if h['n_registered']!=n:continue
        k=int(round(h['unit_price']*10))-1
        count[k]+=1
        wins[k]+=int(h['observed_win'])
    return (C['prior_count']*p+wins)/(C['prior_count']+count),count

class Pilot(agent.Bidder):
    def quote(self,v,r,registered):
        if self.method!='joint':return super().quote(v,r,registered)
        m={}
        def own_estimate(events,dc,now,r,roster,mode,fast_weight):
            assert dc==self.dc and events is self.memory.events
            p,a,b,n=estimate(events,dc,now,r,roster,mode,fast_weight)
            new,count=correct(p,self.decisions,len(events),len(roster))
            m.update(uncalibrated=p,samples=count)
            return new,a,b,n
        with patch.object(agent,'estimate',own_estimate):
            bid=super().quote(v,r,registered)
        d=self.decisions[-1];k=int(round(bid.unit*10))-1
        d.update(uncalibrated_p=m['uncalibrated'][k],calibration_n=int(m['samples'][k]),variant='own_win')
        return bid

def worker(task):
    original=run.fingerprint
    def fingerprint():
        return dict(original(),**{'pilot.py':run.e.digest(Path(__file__))})
    with patch.object(run,'Bidder',Pilot),patch.object(run,'fingerprint',fingerprint):
        return run.run_one(task)

def plans(suite):
    for p,arm,dc,opp in run.jobs('smoke' if suite=='smoke' else 'main'):
        if arm!='joint':continue
        if suite=='main' or suite=='smoke':
            yield (p,arm,dc,opp)
        else:
            for i in range(4):
                for o in (['mixed'] if suite=='mixed' else ['low','up','high','down']):
                    yield (p,arm,i,o)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('suites',nargs='+',choices=['smoke','main','mixed','switch'])
    ap.add_argument('--workers',type=int,default=16)
    args=ap.parse_args()
    # Unit checks on the estimator, including the off-by-one boundary.
    x=np.linspace(.9,.1,15)
    own=[dict(market_seen=t,n_registered=n,unit_price=.2,observed_win=win) for t,n,win in [(0,4,True),(1,4,False),(2,3,True)]]
    y,n=correct(x,own,129,4)
    assert n.sum()==n[1]==1 and y[1]==4*x[1]/5
    assert np.array_equal(correct(x,[],0,4)[0],x)
    for suite in args.suites:
        name='pilot_'+suite
        tasks=[(j,suite,name,24 if suite=='smoke' else 168) for j in plans(suite)]
        folder=ROOT/'runs'/name
        folder.mkdir(exist_ok=True,parents=True)
        run.e.write(folder/f'plan_{run.os.getpid()}.json',dict(tasks=tasks,variant='own_win',prior=C['prior_count'],rounds=C['lookback']))
        ts=monotonic()
        with run.e.ProcessPoolExecutor(max_workers=min(len(tasks),args.workers),mp_context=run.e.mp.get_context('fork')) as pool:
            for i,f in enumerate(run.e.as_completed([pool.submit(worker,t) for t in tasks])):
                print(suite,i+1,round(monotonic()-ts),f.result(),flush=True)
