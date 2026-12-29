"""End-to-end adversarial transactions. The agent never sees hidden labels."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from .stages import stages
from .protocol import Dispatch,Offer
from .policies import Rule,best_choice,menu
from .engine import Engine
from .risk import buyer_cost
from .verify import verify
from arena_v4.test_engine import order

class Client(Rule):
    def dispatch(self,v,j):
        self.seen=(v,j)
        return Dispatch(None,j.id.startswith('Q'),100,1)
    def register(self,v,r):
        self.received=r
        return v.dc==1
    def quote(self,v,r,registered):
        return Offer(1.,max(r.earliest,self.c.get('at',0.)),self.c.get('level','firm'))
    def accept(self,*args):return True

def play(rows,arm='proof',**changes):
    c=stages()[arm]
    c.update(hours=6,warm=0,tail=24,**changes)
    agents=[Client(i,'markup',c) for i in range(4)]
    hw=(np.full(4,.00025),np.full(4,.0005),np.ones(4,dtype=int))
    cpu=np.full(4,2)
    df=pd.DataFrame(rows)
    df['samples_json']='[0.1,0.25,0.6,1.25]'
    out=Engine(df,hw,cpu,288,101,agents,c).run()
    verify(out['jobs'],out['grid'],out['centers'],hw,cpu,c['hours'],offset=288,
           config=c,source=df,orders=out['orders'],bids=out['bids'],ledger_events=out['ledger'])
    return out,agents

def test_declaring_no_slot_cannot_create_rescue_window():
    j=order('Q',hard=6)
    x,_=play([j],at=2.)
    y,_=play([j],'credit',at=2.)
    assert x['orders'].iloc[0].route=='normal' and x['orders'].iloc[0].feasible_start==0
    assert x['bids'].iloc[0].status=='window'
    assert y['jobs'].iloc[0].outsourced
    assert y['orders'].iloc[0].route=='rescue'

def test_customer_already_late_is_not_automatically_seller_default():
    x,_=play([order('A',est=3,actual=3,hard=6),order('Q',hard=6)],at=2.)
    j=x['jobs'].query('job_id=="Q"').iloc[0]
    assert j.outsourced and j.b2b_due==2.25 and j.fine>0 and j.credit==0

@pytest.mark.parametrize('hours,expected,paid',[(1,0,2),(3,.25,2),(6,1,0)])
def test_two_sided_contract_and_one_penalty(hours,expected,paid):
    x,_=play([order('Q',actual=hours,contract=2,hard=5)])
    j=x['jobs'].iloc[0]
    assert j.credit==pytest.approx(expected) and j.payment==paid
    c=x['centers']
    assert c.credit_in[0]==c.credit_out[1]==j.credit
    assert c.bought.sum()==c.sold.sum()==paid
    assert c.fines.sum()==j.fine

def test_different_contract_strengths_and_truth_separation():
    for future in [.25,2]:
        x,_=play([order('A',owner=1,actual=future,est=.25,hard=4),
                  order('Q',arrival=.01,hard=5,actual=.1)],'choice',at=1.)
        assert not x['jobs'].iloc[1].outsourced
        assert 'firm_conflict' in x['bids'].status.values
        y,a=play([order('A',owner=1,actual=future,est=.25,hard=4),
                  order('Q',arrival=.01,hard=5,actual=.1)],'choice',level='soft',at=1.)
        row=y['jobs'].iloc[1]
        assert row.booking=='soft' and row.start==max(future,1.)
        assert not hasattr(a[1].received,'customer')
        assert not hasattr(a[1].received,'actual')

def test_distribution_is_optional_and_timing_is_an_agent_choice():
    _,a=play([order('Q',est=1.,hard=5)],'risk')
    v,j=a[0].seen
    v=replace(v,prices=(100.,)*4+(40.,)*92)
    j=replace(j,samples=(1.,1.,1.6))
    point=best_choice(menu(v,j,stages()['visible']))
    risk=best_choice(menu(v,j,stages()['risk']))
    assert point[0]==1 and risk[0]<1
    assert buyer_cost(j,2.,2,0,stages()['risk'])[1]==pytest.approx(.2)
    assert buyer_cost(j,2.,2,0,stages()['no_credit'])[0]>buyer_cost(j,2.,2,0,stages()['risk'])[0]

def test_never_credits_revenue_before_outcome():
    y,a=play([order('Q',actual=3,contract=2,hard=5),order('Z',arrival=1.,hard=5)])
    assert dict(a[0].seen[0].own_ledger)['credit_in']==0
    assert y['centers'].credit_in.sum()>0
