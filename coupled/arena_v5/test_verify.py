"""Independent hand-built records. No simulation agent or matching code required."""
import numpy as np
import pandas as pd
import pytest
from arena_v4.inputs import hardware, cpu_capacity
from arena_v4.supply import Supply
from .verify import verify, POLICY


@pytest.fixture
def path():
    cfg = dict(POLICY, booking_mode='choice', route_rule='proof', credit_cap=.5,
               credit_hours=4., auction_cost=.01, rescue_grace_h=4.)
    hw = hardware('kestrel', 288)
    j = pd.DataFrame(dict(
        job_id=list('abcd'), owner=[0,0,0,1], executor=[0,0,1,2],
        arrival=[-.25,.02,.04,.06], start=[-.25,.02,.08,.5],
        end=[0,.12,.48,.75], actual=[.25,.1,.4,.6], est=[.25,.1,.2,.15],
        due=[.1,.4,.2,.52], hard=[.6,.9,.9,.75],
        status=['on_time','on_time','late','terminated'], settled=[0,.12,.48,.75],
        fine=[0,0,.28,2.], unit_price=[0,0,2,.8], payment=[0,0,2.,0],
        auction=[0,0,.01,.01], asked=[False,False,True,True],
        target=[None,None,.08,.25], booking=['local','local','firm','soft'],
        b2b_due=[None,None,.28,.52], credit=[0.,0.,.05,.4]))
    j['reserve'] = j.est
    j['transferable'] = True
    j['contract'] = j['delay_penalty_rate'] = 1.
    j['gpu_count'] = 1
    j['cpu'] = 2
    j['customer'] = 3.
    j['termination_penalty'] = 2.
    j['input_data_size'] = j['output_data_size'] = j['transfer'] = 0.
    s = j[['job_id','owner','actual','arrival','due','hard','customer']].copy()
    o = pd.DataFrame(dict(
        job_id=j.job_id, owner=j.owner, executor=j.executor, time=j.arrival, ask=j.asked,
        registered=[0,0,2,1], valid=[0,0,2,1], decision=['warm','local','sold','sold'],
        fallback_start=[None,None,None,None], originally_rescue=[False,True,True,True],
        feasible_start=[None,.02,None,.11], route=['none','none','rescue','normal'],
        cutoff=[None,None,.9,.52], best_cost=[None,None,2.08,.8]))
    b = pd.DataFrame(dict(
        job_id=list('cccddd'), owner=[0,0,0,1,1,1], bidder=[1,2,3,0,2,3],
        status=['valid','valid','pass','pass','valid','pass'],
        unit_price=[2.,3.,None,None,.8,None], start=[.08,.1,None,None,.25,None],
        finish=[.28,.3,None,None,.4,None], all_in=[2.08,3.1,None,None,.8,None],
        won=[True,False,False,False,True,False],
        booking=['firm','soft',None,None,'soft',None]))
    events = [
        (.02,0,'revenue','b',3.),(.04,0,'revenue','c',3.),(.06,1,'revenue','d',3.),
        (.04,0,'auction','c',.01),(.06,1,'auction','d',.01),
        (.48,0,'fines','c',.28),(.48,0,'bought','c',2.),(.48,1,'sold','c',2.),
        (.48,0,'credit_in','c',.05),(.48,1,'credit_out','c',.05),
        (.75,1,'fines','d',2.),(.75,1,'credit_in','d',.4),(.75,2,'credit_out','d',.4)]
    meter = Supply(hw,288)
    electricity = np.zeros(4)
    for q, busy in enumerate([[.25,0,0,0],[.1,.17,0,0],[0,.23,0,0],[0,0,.25,0],[0,0,0,0]],-1):
        vals = meter.settle(q,busy)['bill']
        if q >= 0:
            electricity += vals
            events.extend(((q+1)*.25,i,'electricity',None,cost) for i,cost in enumerate(vals) if cost)
    c = pd.DataFrame(dict(
        dc=range(4), revenue=[6,3,0,0], fines=[.28,2,0,0], auction=[.01,.01,0,0],
        transfer=[0.]*4, bought=[2,0,0,0], sold=[0,2,0,0], electricity=electricity,
        credit_in=[.05,.4,0.,0.],credit_out=[0.,.05,.4,0.]))
    c['profit'] = c.revenue+c.sold-c.bought-c.fines-c.auction+c.credit_in-c.credit_out-c.electricity
    return dict(jobs=j,centers=c,grid=pd.DataFrame(meter.rows),hw=hw,cpu_caps=cpu_capacity(hw[2]),
                orders=o,bids=b,config=cfg,offset=288,hours=1,source=s,
                ledger_events=pd.DataFrame(events,columns=['time','dc','item','job_id','amount']))


def test_both_contracts(path):
    checks = verify(**path)
    assert checks['verified_jobs']==3 and checks['verified_trades']==2
    assert checks['verified_firm']==checks['verified_soft']==1
    assert checks['verified_credit_aud']==pytest.approx(.45)
    assert checks['verified_events']==len(path['ledger_events'])
    assert checks['max_profit_error']<1e-9


@pytest.mark.parametrize('table,row,field,value',[
    ('jobs',2,'b2b_due',.2), ('jobs',2,'credit',.07),
    ('jobs',3,'credit',0.), ('jobs',3,'booking','firm'), ('jobs',3,'payment',.8),
    ('jobs',1,'credit',.01),('jobs',3,'fine',1.7),('jobs',2,'cpu',2000),
    ('orders',3,'route','rescue'), ('orders',2,'cutoff',1.2),
    ('orders',2,'feasible_start',.05), ('orders',3,'valid',0),
    ('bids',1,'won',True), ('bids',0,'booking','soft'), ('bids',1,'bidder',1),
    ('bids',1,'all_in',.01), ('bids',1,'finish',1.), ('bids',0,'status','pass'),
    ('ledger_events',7,'dc',0),('ledger_events',10,'time',.74),('ledger_events',9,'amount',-.05),
    ('ledger_events',14,'amount',0.), ('centers',0,'credit_in',0.), ('grid',2,'price2',0.)
])
def test_reject_tampering(path, table, row, field, value):
    path[table].at[row,field]=value
    with pytest.raises(ValueError):
        verify(**path)


def test_no_duplicate_event_or_hidden_lower_offer(path):
    e=path['ledger_events']
    with pytest.raises(ValueError,match='duplicate contract event'):
        verify(**{**path,'ledger_events':pd.concat([e,e.iloc[[8]]])})
    path['bids'].loc[1,['unit_price','all_in']]=[1.,1.1]
    with pytest.raises(ValueError,match='nonminimum'):
        verify(**path)
