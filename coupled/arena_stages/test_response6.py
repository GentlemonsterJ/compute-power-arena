"""Synthetic two-slot sanity checks for offline response analysis."""
from dataclasses import asdict
from copy import deepcopy
import numpy as np
from types import SimpleNamespace
from planning import Request,Slot,View
from response6 import study,capture
from market import Bid

class TestGrid:
    def prices(self,mw,demand,rrp):
        return np.broadcast_to(np.where(mw.sum(axis=-1)>.00175,180.,rrp)[...,None],mw.shape).copy()

def row():
    r=Request('j',1,'A',1,1.,1.,0.,2.,3.,0.,0.,(0,1),(0,2),1.)
    l=SimpleNamespace(id='l',gpu_type='A',gpu=1,est=1.,earliest=0.,due=2.,hard=3.,reserve=1.)
    history=[(-24,100.,60.,[60.]*4),(-23,100.,80.,[80.]*4)]
    vs={i:View(i,0.,i,2,2,'A',.00025,.0005,0.,(),(),(),tuple(history),(),(),0.) for i in range(4)}
    vs[2]=View(2,0.,2,2,2,'A',.00025,.0005,0.,(Slot('l',1,0.,1.,False,False,0.),),(l,),(),tuple(history),(),(),0.)
    c=dict(transfer_aud_GB=[0]*4,bandwidth_Mbps=1000,rtt_s=0,budget_hours=24,
        cold_price=90,cold_demand=100,forecast_other_mw={'A':.00025},forecast_increment_mw={'A':.0005},
        offer_times=['earliest','cheapest','latest'],offer_prices=[.05,.08,.12,.20],delivery_hazard=0.,
        opportunity_aud_per_hour=0)
    return dict(snapshot6=capture(vs,vs[1]),id='j',request=asdict(r),owner=1,executor=0,
        reservation=0.,decisions={},fallback=1.,bids=[asdict(Bid(0,.08,1.,2.,1,1.)),asdict(Bid(2,.2,1.,2.,1,1.))]),c

def test_shift_and_rival_reprice_do_not_modify_snapshot():
    trial,c=row()
    saved=deepcopy(trial)
    item,scores,profiles=study(trial,c,101,TestGrid())
    assert item['opponent_local'] and saved==trial
    orig,early,late,cheapest,*_=scores
    assert orig['schedule_if_run']==1 and late['schedule_if_run']==0
    assert early['gain_if_reoptimized']==0 and late['schedule_regret']>0
    assert not early['schedule_changed'] and late['schedule_changed']
    assert late['price_fixed_max_delta']==100
    assert np.isclose(cheapest['opponent_intervention_price'],.05) and cheapest['best_quote_changed']
    assert cheapest['gain_if_reoptimized']>=0 and len(profiles)==6

def test_no_evidence_is_not_a_counterfactual():
    trial,c=row()
    trial['snapshot6']['sites'][2]['slots'][0]['running']=True
    trial['bids'].pop()
    item,scores,profiles=study(trial,c,101,TestGrid())
    assert not item['opponent_local'] and item['opponent_bid'] is None and not scores and not profiles

def test_rotated_and_weighted_summary(tmp_path,monkeypatch):
    import response6 as r6
    trial,c=row()
    k,res,tables=study(trial,c,101,TestGrid(),focal=2,other=0)
    assert k['opponent_bid']==.08
    assert k['focal_price']==.20
    monkeypatch.setattr(r6,'OUT',tmp_path)
    key=dict(tag='V6_D',dataset='mock',offset=0,seed=101,ref_h=1.0)
    summed=r6.report_agg([key],[dict(**key,**k)],[dict(**key,**x) for x in res],tables)
    assert len(summed)==1 and summed.iloc[0].n==1
    assert summed.iloc[0].panel=='all_pairs'
