"""End-to-end checks for the public API. All rows in this module are synthetic."""
from dataclasses import fields
import numpy as np
import pandas as pd
import pytest
from .engine import Engine,settings
from .policies import Rule
from .protocol import Dispatch,Offer
from .verify import verify

def order(jid='A',arrival=0.,owner=0,est=.25,actual=.25,cpu=1,gpu=1,**kw):
    d=dict(job_id=jid,arrival=arrival,owner=owner,gpu_type='H100',gpu_count=gpu,cpu=cpu,
          actual=actual,est=est,reserve=est,contract=est,due=2.,hard=3.,customer=2.,
          delay_penalty_rate=1.,termination_penalty=4.,input_data_size=0.,output_data_size=0.,
          tier='Standard',transferable=True)
    return {**d,**kw}

class Hand(Rule):
    def __init__(self,dc,c):
        super().__init__(dc,'standby',c)
        self.views=[]
    def dispatch(self,v,j):
        self.views.append(v)
        return Dispatch(None,j.mobile and j.id.startswith('Q'),.01,1.)
    def register(self,v,r):return self.dc==1
    def quote(self,v,r,registered):return Offer(2.,r.earliest)
    def accept(self,v,j,d,p,best):return True

def play(rows,agents=Hand,seed=101,gpu=1,cpu=2,c=None,signal='live'):
    cfg=settings();cfg.update(warm=0,hours=3,tail=2)
    cfg.update(c or {})
    caps=np.full(4,gpu)
    hw=(np.full(4,.00025)*caps,np.full(4,.0005),caps)
    cpus=np.full(4,cpu)
    a=[agents(i,cfg) for i in range(4)]
    df=pd.DataFrame(rows)
    x=Engine(df,hw,cpus,288,seed,a,cfg,signal)
    out=x.run()
    verify(out['jobs'],out['grid'],out['centers'],hw,cpus,cfg['hours'],offset=288,source=df,config=cfg)
    return x,out

def test_seller_paid_bid_once_even_if_economically_bad():
    x,r=play([order('Q',contract=3.)])
    j=r['jobs'].iloc[0]
    assert j.executor==1 and j.payment==6 and j.customer==2 and j.auction==.01
    assert r['centers'].loc[0,'profit']<-4 and r['centers'].loc[1,'sold']==6.
    with pytest.raises(RuntimeError):x.settle_job(x.state['Q'],True)

def test_owner_rejection_fee_once():
    class Reject(Hand):
        def accept(self,*a):return False
    x,r=play([order('Q')],Reject)
    assert x.state['Q'].ex==0 and r['orders'].decision.iloc[0]=='owner_declined'
    assert r['centers'].bought.sum()==0 and r['centers'].auction.sum()==.01

def test_hard_release_and_simultaneous_gpu_cpu():
    x,r=play([order('b',actual=.25),order('a',actual=2.,due=.25,hard=.5,cpu=2)],gpu=2)
    assert x.state['a'].start==0 and x.state['b'].start==.5
    assert x.state['a'].fine==4 and x.state['a'].end==.5
    assert sum(r['grid'].busy_h1)==.75

def test_return_hard_and_unstarted():
    x,r=play([order('Q',est=.1,actual=3.5),order('b',arrival=.1,owner=1,hard=1.1,due=1.)])
    assert x.state['Q'].fine==4 and x.state['Q'].payment==0 and x.state['Q'].end==3.
    assert x.state['b'].start is None and x.state['b'].fine==4
    assert r['centers'].fines.sum()==8 and r['centers'].sold.sum()==0

def test_closes_at_boundaries_and_same_time_reuse():
    x,r=play([order('a',est=1.,actual=1.,due=.75,hard=1.),order('b',arrival=1.)])
    assert x.state['a'].fine==.25 and x.state['a'].status=='late'
    assert x.state['b'].start==1.
    assert x.agents[0].views[1].published[-1][0]==3
    assert x.agents[0].views[1].free_gpu==1
    assert np.isclose(r['grid'].busy_h1.sum(),1.25)

def test_overrun_after_agreement_no_double_sale_or_interruption():
    class Later(Hand):
        def quote(self,v,r,registered):return Offer(.2,.5)
    x,r=play([order('a',owner=1,est=.5,actual=.7),order('Q1',arrival=.1),
              order('Q2',arrival=.12)],Later,c={'protect_promises':False})
    assert x.state['Q1'].start==.7 and x.state['Q1'].target==.5
    assert x.state['Q1'].displaced>0
    assert x.state['Q2'].ex==0 and r['bids'].status.tolist()==['valid','pass','pass','resource','pass','pass']

def test_no_hidden_duration_or_competitor_in_observation():
    r=[order('x',est=1.,actual=.9),order('y',arrival=.1,owner=2),order('z',arrival=.2)]
    x,_=play(r)
    y,_=play([{**r[0],'actual':2.3},r[1],r[2],order('f',arrival=1.5)])
    vx=x.agents[0].views[1]
    assert vx==y.agents[0].views[1]
    assert [w.id for w in vx.work]==['x']
    assert 'actual' not in {field.name for field in fields(vx.work[0].local_contract)}
    assert x.agents[2].views[0].work==()

def test_blind_only_hides_settlement_signal():
    jobs=[order('a'),order('b',arrival=.5)]
    a,x=play(jobs)
    b,y=play(jobs,signal='blind')
    np.testing.assert_array_equal(x['grid'].price1,y['grid'].price1)
    assert 'electricity' not in dict(b.agents[0].views[1].own_ledger)
    assert 'electricity' in dict(a.agents[0].views[1].own_ledger)

def test_cannot_move_firm_or_running_work():
    class Cheat(Hand):
        def quote(self,v,r,registered):return Offer(1.,1.5)
        def revise(self,v):return 'Q',1.1
    with pytest.raises(ValueError,match='cannot move'):
        play([order('Q')],Cheat)

def test_voluntary_change_only_for_self():
    class Move(Hand):
        def dispatch(self,v,j):return Dispatch(1.5,False)
        def revise(self,v):return 'A',v.now
    x,r=play([order()],Move)
    assert x.state['A'].start==1 and x.state['A'].shifts==1

def test_replay_stable_and_capacity_conserved():
    jobs=[order('Q'),order('A',arrival=.05,owner=2),order('B',arrival=.12)]
    a,x=play(jobs)
    b,y=play(jobs[::-1])
    for name in x:
        pd.testing.assert_frame_equal(x[name].sort_values('job_id').reset_index(drop=True)
                                  if name=='jobs' else x[name],
                                  y[name].sort_values('job_id').reset_index(drop=True)
                                  if name=='jobs' else y[name])
    f=x['flow']
    assert f.exported.sum()==f.imported.sum()
    assert f.groupby('dc').closing.last().sum()==0

def test_firm_protection_uses_only_known_hard_bound():
    class Later(Hand):
        def quote(self,v,r,registered):return Offer(.2,.5)
    for actual in [.3,.7]:
        x,t=play([order('a',owner=1,est=.5,actual=actual),order('Q',arrival=.1)],Later)
        assert x.state['Q'].ex==0 and t['bids'].status.iloc[0]=='firm_conflict'

def test_later_local_job_cannot_displace_firm_start():
    class Later(Hand):
        def quote(self,v,r,registered):return Offer(.2,.5)
        def dispatch(self,v,j):
            if j.id=='local':return Dispatch(.1,False)
            return super().dispatch(v,j)
    x,t=play([order('Q'),order('local',arrival=.1,est=.2,actual=1.,owner=1)],Later)
    assert x.state['local'].start==.75 and x.state['Q'].start==.5
    assert x.state['local'].j.id in x.deferred_by_guard

def test_short_local_contract_can_use_gap_before_firm_start():
    class Later(Hand):
        def quote(self,v,r,registered):return Offer(.2,.5)
    x,t=play([order('Q'),order('b',owner=1,arrival=.1,due=.35,hard=.5)],Later)
    assert x.state['b'].start==.1 and x.state['Q'].start==.5
