"""Deterministic diagnostic fixtures. Never load a real user's contract."""
from types import SimpleNamespace
import pandas as pd
import numpy as np
from tradeaudit import reprice, audit

C={'offer_prices':[.05,.1,.12,.20],'delivery_hazard':.05,'transfer_aud_GB':[0.,0.,0.,0.]}

def row(fallback=.25):
    return dict(id='1',time=0,owner=0,participants=[1,2],request={'input_gb':1.,'output_gb':0.},
                costs={1:.035,2:.2},fallback=fallback,extra={1:0.,2:0.},
                bids=[dict(bidder=k,price=p,start=0.,finish=1.,gpu=1,hours=1.) for k,p in [(1,.10),(2,.12)]])

def test_price_suppression_and_ties():
    x=row()
    a,b=reprice(x,105,C)
    assert a['competitive'] and not b['competitive']
    assert a['solo_grid_max']==.2 and a['competitive_grid_max'] in [.1,.12]
    assert a['competitive_price_sup']==.12 and b['competitive_price_sup']==.1
    assert a['positive_min']==.05 and a['seller_switch']
    assert a['margin_loss']>0 and b['margin_loss']==0
    assert reprice(x,105,C)==[a,b] or reprice(x,105,C)[0]['executors']==a['executors']
    assert x['bids'][0]['price']==.1

def test_owner_equality_is_no_trade():
    a,b=reprice(row(.05),105,C)
    assert not a['positive'] and not a['switch'] and not a['competitive']
    assert a['executors']=='0|0|0|0' and np.isnan(a['solo_grid_max'])

def test_retries_and_warmup(tmp_path):
    x=row()
    y={**x,'bids':[],'participants':[]}
    a=SimpleNamespace(seed=105,c=C,rounds=[y,x,{**x,'id':'warm'}])
    j=pd.DataFrame([dict(job_id='1',owner=0,executor=1,transferable=True,actual=2.,gpu=1,
                         outsourced=True,service=.1,success=True,on_time=True,arrival=0.,
                         worked_h=2.,start=0.,locked_price=.1)])
    q=audit(a,j,tmp_path)
    assert q['trade_call_n']==1 and q['trade_calls']==2 and q['trade_mean_bids']==1
    assert q['trade_competitive_pct']==100 and q['trade_deal_n']==1
    assert q['trade_success_given_deal_pct']==100 and q['trade_multi_work_pct']==100
    flows=pd.read_csv(tmp_path/'trade_flows.csv')
    assert flows.paid.sum()==.1 and flows.jobs.sum()==1 and len(flows)==16
    q=audit(SimpleNamespace(seed=105,c=C,rounds=[]),j.assign(executor=0,service=0.,outsourced=False),tmp_path)
    assert np.isnan(q['trade_mean_bids']) and q['trade_deal_n']==0
