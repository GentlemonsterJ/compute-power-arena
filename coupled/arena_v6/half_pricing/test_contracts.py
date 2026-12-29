"""Buyer price cap, prebid information, proportional SLA and isolation at settlement."""
from dataclasses import replace,FrozenInstanceError
import numpy as np
import pandas as pd
import pytest
from arena_v5.protocol import Task, Terms
from arena_v6.half_market.runner import run_path as legacy
from .runner import alternatives,run_path,check,v
from .terms import CustomerRequest, Rules, Site
from .market import award

def job():
    return Task('16985',0,0.,'H100',1,1,9.2772,15.9,14.,18.,42.,14.,14./24,17.5,'Standard',True,0.,0.)

def terms(rate=.064,dc=2):
    return Terms('16985',dc,rate,0.,9.2772,14.,0.,0.,'firm')

def test_budget_is_not_the_invoice():
    src=job()
    w,_=award([terms(.2,0),terms()],src.customer,101,src.id,9)
    s=Rules.from_budget(src).sign(src,w)
    assert (s.owner,s.mobile,s.customer)==(2,False,.896)
    assert src.customer==14 and src.penalty(19.585)==pytest.approx(.92458333333333)
    assert s.penalty(18)==0 and s.penalty(19.585)==pytest.approx(.0591733333333)
    assert s.penalty(42)==pytest.approx(.896) and s.penalty(42.0001)==pytest.approx(1.12)
    assert s.termination==pytest.approx(1.12)
    assert award([terms(1.01)],src.customer,101,src.id,9)[0] is None
    assert Rules.from_budget(src).sign(src,terms(0.)).termination==0

def test_change_of_cap_without_change_of_rates():
    j=job()
    x=replace(j,customer=28.,late_rate=28./24,termination=35.)
    assert Rules.from_budget(j).sign(j,terms())==Rules.from_budget(x).sign(x,terms())
    with pytest.raises(ValueError): Rules.from_budget(replace(j,termination=1.))
    with pytest.raises(ValueError): Rules.from_budget(replace(j,customer=0.))

def test_disclosure_and_risk_are_available_before_registration(monkeypatch):
    seen=[]
    orig=Site.register
    def observe(self,v,r):
        if r.owner==-1:
            assert isinstance(r,CustomerRequest) and r.rules.late_per_hour>0 and r.rules.termination>0
            assert not any(hasattr(r,key) for key in ('customer','budget','actual','finish','bids','winner'))
            assert r.id not in self.pending and r.id not in self.provisional
            with pytest.raises(FrozenInstanceError):r.rules.termination=0.
            seen.append((r.id,self.dc))
        else:
            assert not isinstance(r,CustomerRequest)
        return orig(self,v,r)
    monkeypatch.setattr(Site,'register',observe)
    layout=next(k for k,t in alternatives('kestrel',288).items() if t['balanced'])
    x,sim,y=run_path('kestrel',288,101,layout,'ewa',24,'full')
    cert,tabs,_=check(sim,x,y,288)
    assert len(seen)==len(set(seen))==4*len(sim.public_ids)>0
    assert all(m.owner==-1 for m in sim.customer_tape)
    assert all(m.owner!=-1 for m in sim.tape)
    for dc in sim.agents:
        assert dc.public.learning is not dc.learning
        assert dc.c['prior_price']==v.CFG['prior_price'] and dc.public.c['prior_price']==1.
        assert not any(k['job_id'] in sim.public_ids for k in dc.feedback)
        assert all(k['job_id'] in sim.public_ids for k in dc.public.feedback)
        assert not dc.public.pending and not dc.pending
    q=tabs['quotes'].query('public')
    assert len(q) and q.retention.gt(0).all()
    np.testing.assert_allclose(q.cost_aud*q.retention,q.forecast_cost)
    np.testing.assert_allclose(q.unit_price*q.hours-q.expected_fine-q.forecast_cost,q.expected_margin)
    i=y['jobs'].query('public and owner>=0').index[0]
    y['jobs'].at[i,'termination_penalty']+=.1
    with pytest.raises(ValueError,match='signed public termination_penalty'):check(sim,x,y,288)

def test_mean_penalty_matches_hand_and_hard_limit():
    # Four equally weighted histories: on time, 12 h late, exactly hard, failed.
    risk=Rules.from_budget(job())
    assert risk.retention([0],(16.,30.,42.,43.),18.,42.)[0]==pytest.approx(1.-(0.+.5+1.+1.25)/4)
    assert risk.retention([0],(43.,),18.,42.)[0]<0
    with pytest.raises(ValueError):risk.retention([0],(),18.,42.)

@pytest.mark.parametrize('arm',['park','fp'])
def test_stateless_settlement_only_preserves_previous_decisions(arm):
    layout=next(k for k,t in alternatives('kestrel',288).items() if t['balanced'])
    args=('kestrel',288,101,layout,arm,24)
    x0,_,old=legacy(*args)
    x,sim,y=run_path(*args,'settle')
    check(sim,x,y,288)
    pd.testing.assert_frame_equal(x,x0)
    for name in ['bids','orders','schedule','grid']:
        pd.testing.assert_frame_equal(y[name],old[name],check_exact=True)
    j=y['jobs']; prev=old['jobs']
    pd.testing.assert_frame_equal(j[~j.public],prev[~prev.public])
    assert (j.fine<=prev.fine+1e-9).all() and (j.fine<prev.fine-1e-7).any()
