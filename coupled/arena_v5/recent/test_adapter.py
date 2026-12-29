"""Mechanism cases on the actual V5 event loop. The fixture isolates one seller."""
import numpy as np
import pandas as pd
import pytest
from arena_v4.test_engine import order
from ..protocol import Dispatch
from ..stages import stages
from .adapter import FeedbackEngine, Seller, parameters, method_for, project
from .run import audit_trace


class Invited(Seller):
    def dispatch(self,v,j):
        return Dispatch(None,True,100.,1.)
    def register(self,v,r):
        assert not hasattr(r,'actual') and not hasattr(r,'customer')
        if self.dc!=1:
            return False
        self.provisional[r.id]=(r.earliest,.005,'firm')
        return True
    def accept(self,v,j,d,p,best):
        return j.id!='reject'


def scenario(arm,rows):
    config=dict(stages()['risk'],hours=2,tail=5,warm=0)
    p=parameters()
    agents=[Invited(i,arm,config,101,p) for i in range(4)]
    df=pd.DataFrame(rows)
    df['samples_json']='[0.25]'
    hw=(np.full(4,.00025*4),np.full(4,.0005),np.full(4,4))
    y=FeedbackEngine(df,hw,np.full(4,4),288,101,agents,config).run()
    audit_trace(y,agents,hw,p)
    return agents[1],y


@pytest.mark.parametrize('arm',['fp','ewa','park'])
def test_hidden_future_labels_do_not_change_a_sealed_bid(arm):
    a,_=scenario(arm,[order(actual=.1)])
    b,_=scenario(arm,[order(actual=3.5),order('future',arrival=1.)])
    assert a.decisions[0]==b.decisions[0]
    assert a.feedback[0]['reward']!=next(x['reward'] for x in b.feedback if x['job_id']=='A')


def test_feedback_requires_meter_and_contract_and_preserves_order_id():
    a,y=scenario('ewa',[order('one',actual=.08),order('two',arrival=.1,actual=.65),
                       order('reject',arrival=.15),order('four',arrival=.25,actual=.25)])
    assert [x['job_id'] for x in a.feedback]==['reject','one','four','two']
    assert [x['time'] for x in a.feedback]==[.15,.25,.5,.75]
    assert [x['updates'] for x in a.decisions]==[0,0,0,2]
    assert a.feedback[0]['reward']==0
    with pytest.raises(KeyError):
        a.receive('one',1.,1.,True,0.,0.,0.)
    assert len(a.feedback)==4


def test_termination_is_unpaid_and_only_seller_credit_deducted():
    a,y=scenario('ewa',[order('long',actual=4.)])
    j=y['jobs'].iloc[0]
    assert j.status=='terminated' and j.payment==0 and j.credit>0 and j.fine>0
    f=a.feedback[0]
    assert f['reward']==pytest.approx(-f['energy_cost']-j.credit)
    assert len(a.feedback)==1


def test_rotation_and_price_lattice():
    assert [method_for('fp_dc3',i) for i in range(4)]==['markup','markup','fp','markup']
    assert project(.03,[.02,.04])==.02
    assert project(.41,[.02,.04])==.04
