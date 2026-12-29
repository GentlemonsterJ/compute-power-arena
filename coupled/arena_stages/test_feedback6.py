"""Regression checks for V6's offline, matched price intervention."""
import numpy as np
import pandas as pd
from agents import Agent
from feedback6 import comparison,threshold_tables,differs,clone_agent,THRESHOLDS
from planning import RULES
from power import Power


def test_mechanical_and_conditional_denominators():
    r=dict(request={},owner=0,participants=[1,2],executor=1,planned=3.0,
           bids=[dict(bidder=1,start=3.,price=.1),dict(bidder=2,start=3.,price=.14)])
    s=dict(request={},owner=0,participants=[2,3],executor=3,planned=4.0,
           bids=[dict(bidder=2,start=4.,price=.14),dict(bidder=3,start=4.,price=.12)])
    v=comparison(r,s)
    assert v['common_bids']==1 and v['registration_change']==2 and v['price_change']==0 and v['bid_time_change']==1
    assert v['seller_change'] and v['both_traded'] and v['planned_change']
    w=comparison(r,dict(owner=0,executor=0,planned=None))
    assert w['executor_change'] and w['ask_change'] and w['registration_change']==0
    assert not w['both_traded'] and not w['seller_change']
    assert not differs(None,np.nan) and differs(0.,None) and not differs(1e-10,0.)


def test_profit_cutoff_strict_and_weighting():
    f=pd.DataFrame(dict(tag='X',dataset='A',offset=0,seed=101,ask_change_direct=[1,1,0],
        ask_gain=[1e-8,0.01,0],local_changed=[0,0,0],local_gain=[0.,0.,0.],
        has_local=[1,1,1],reference_h=[1.,8.,1.]))
    t=threshold_tables(f,pd.DataFrame()).query('decision=="ask"')
    assert list(t.threshold_AUD)==THRESHOLDS
    assert list(t.above)==[2,1,1,0,0,0]
    assert list(t.above_gpu_pct)==[90,80,80,0,0,0]


def test_shadow_has_private_scratch_and_random_stream():
    a=Agent(0,'adaptive','hybrid',RULES,101)
    b=clone_agent(a,Power('fixed'))
    b.weights[0]=10
    b.events[1]='x'
    assert a.weights[0]!=10 and not a.events
    b.rng.random()
    assert b.rng.bit_generator.state!=a.rng.bit_generator.state
