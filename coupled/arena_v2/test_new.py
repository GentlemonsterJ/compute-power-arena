"""Targeted boundary checks on the new interfaces. Invoke from arena_v2."""
from dataclasses import replace
import numpy as np
import pytest
from market import Bid
from engine import engine,build,cutoff,DESIGN
from planning import starts,transit,penalty,fees
from tradeaudit import _tags
from types import SimpleNamespace
from simulate import jsonable

def example(tag):
    return build(DESIGN['arms'][tag],'kestrel',288,101)

def one(s,offset=0):
    selected=[j for j in s.jobs if j.arrival>=s.w][offset]
    s.jobs=(selected,)
    return selected

def test_event_stale():
    s=example('v22')
    j=one(s)
    j=replace(j,est=.25,contract=.25,reserve=.25,due=j.arrival+1.,hard=j.arrival+2.,mobile=False)
    s.jobs=(j,)
    def trace(duration):
        s.actual[j.id]=duration
        a=engine(s)
        trigger=[]
        orig=a.start_ready
        def observe():
            trigger.append(a.now)
            return orig()
        a.start_ready=observe
        df,h=a.run()
        assert df.stopped.notna().all() and df.fine.iat[0]==j.termination
        return np.array(trigger),h['busy']
    (t1,x),(t2,y)=trace(3.332),trace(9.234)
    assert np.array_equal(t1,t2) and np.allclose(x,y)

@pytest.mark.parametrize('late',[0,1,4,'hard'])
def test_seller_cutoff_and_penalty(late):
    s=example('v22')
    j=one(s)
    c=s.rules
    grant=cutoff(j,late)
    assert grant==(j.hard if late=='hard' else min(j.hard,j.due+late))
    a=engine(s)
    a.activate()
    assert a.players[j.owner].c==c
    offer=Bid((j.owner+1)%4,.1,j.due-j.est+1,j.due+1,j.gpu,j.contract)
    exact=offer.payment+(fees(j,offer.bidder,c)+penalty(j,offer.finish))
    a.platform.rng_key=j.id
    assert penalty(j,offer.finish)>0
    assert a.platform.award(j,[offer],exact,a.players[j.owner]) is None
    assert a.platform.award(j,[offer],exact+.0001,a.players[j.owner])==offer
    assert penalty(j,j.hard)<=j.termination+1.e-8

def test_frozen_terms_and_private_observation():
    stages=['v20','v21','v22','v23','v24','v25off','v25peak','v26']
    before=example('v20')
    for tag in stages:
        s=example(tag)
        assert np.array_equal(s.cap,before.cap)
        for j,k in zip(s.jobs,before.jobs):
            if j.arrival<s.w:
                assert j==k
                continue
            assert (j.id,j.arrival,j.due,j.hard,j.revenue,j.contract)==(k.id,k.arrival,k.due,k.hard,k.revenue,k.contract)
        a=engine(s)
        v=a.view(0)
        assert not any(hasattr(v,x) for x in ['actual','private','bids','future','orders','market','series'])
        assert len(set(id(x) for x in a.players))==4

def test_moving_local_window():
    s=example('v22')
    j=next(x for x in s.jobs if s.business.get(x.id)=='base')
    a=engine(s)
    a.now=j.arrival
    v=a.view(j.owner)
    t=starts(v,replace(j,hard=j.arrival+j.est+24),s.rules,False)
    assert 0<max(t)-min(t)<=1.00001

def test_zero_current_price_leak():
    for tag in ('v23p5','v25peak','v26warm'):
        s=example(tag)
        a=engine(s)
        j=one(s)
        n=a.n
        a.now=s.w
        a.closed.clear()
        for t in range(s.w-24,s.w):
            a.closed.append((t,s.demand[t],s.rrp[t],tuple([s.rrp[t]]*4)))
        a.activate()
        v=a.view(j.owner)
        assert len(v.grid_history)==24*n and v.grid_history[-1][0]==s.w*n-1
        x=a.players[j.owner].outsource(v,j)
        s.series=s.series.copy()
        s.series[s.w*n:]=1e9
        s.actual[j.id]=999.
        assert a.players[j.owner].outsource(a.view(j.owner),j)==x

