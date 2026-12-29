"""Integration checks for forecasts, action selection and restricted event feedback."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from agents import Agent
from beliefs import Statistical, StructuredPredictor, World, optimize, predict_outcome, update, validate
from environment import Platform
from market import Bid
from planning import RULES, Slot, View, broadcast, forecasts, publish
from power import Power
from stream import Job


def sample(**mods):
    rules=deepcopy(RULES)
    rules.update(cold_price=40.,delivery_hazard=0.,offer_prices=[.07,.08,.09],
                 prior_price=.08,belief_prior=[.7,.3],transfer_aud_GB=[0.]*4)
    rules.update(mods)
    job=Job("J",3,0.,'H100',1,1.,0.,2.,3.,200.,2.,10.,0.,0.,True)
    v=View(0,0.,4,4,4,'H100',.010,.0005,0.,(),(),(),(),(),(),0.)
    return rules,job,v


def rival(k,price,start=0.):
    return Bid(k,price,start,start+1.,1,1.)


def test_joint_support_and_marginal_prediction():
    c,j,v=sample()
    r=broadcast(j)
    names=(0,1,2)
    z=Statistical().scenarios(v,r,names,c)
    validate(z,c["belief_prior"],names,v,r,c)
    # Two models x 3^2 rival actions x two owner reserve states.
    assert len(z)==36
    for model in range(2):
        subset=[w for w in z if w.model==model]
        assert sum(w.probability for w in subset)==pytest.approx(1)
        assert sum(w.probability for w in subset if not w.offers)==pytest.approx(c["withdraw"]**2)
        assert sum(w.probability for w in subset if len(w.offers)==2)==pytest.approx((1-c["withdraw"])**2)
    ev=predict_outcome(z,c["belief_prior"],None,c,r)
    assert all(award is None or award.bidder in (1,2) for _,_,award in ev)
    assert any(award is None and p>0 for _,p,award in ev)
    rejected=publish(r,names,None,c)
    _,likelihood=update(c["belief_prior"],ev,rejected,r)
    # Low ceiling rejects all, high ceiling accepts any rival still in the auction.
    p=c["high_reserve_prob"]
    np.testing.assert_allclose(likelihood,1-p+p*c["withdraw"]**2)


def test_production_update_reverses_price_and_preserves_market_rng():
    c,j,v=sample()
    r=broadcast(j)
    names=(0,1,2)
    # A second rival participates but abstains in each conditional world.
    z=tuple(World(k,p,(rival(1,price),),1.,1.) for k,q in enumerate((.12,.42))
            for p,price in ((q,.07),(1-q,.09)))
    model=StructuredPredictor(lambda view,request,participants:z)
    a=Agent(0,"adaptive","fixed",c,101,predictor=model)
    opts=a.participation(v,r)
    snapshot=deepcopy((v,r,z,c,opts,a.rng.bit_generator.state))
    first,log=a.bid(v,r,names,opts)
    assert (v,r,z,c,opts,a.rng.bit_generator.state)==snapshot
    assert a.weights.tolist()==[.7,.3] and first.price==.08
    assert log["chosen_gain"]==pytest.approx(.0474)
    notice=publish(r,names,rival(1,.07),c)
    result=a.observe(notice,first,False)
    np.testing.assert_allclose(result["likelihood"],[.12,.42])
    np.testing.assert_allclose(result["posterior"],[.4,.6])
    assert not a.events
    second,log2=a.bid(v,replace(r,id="J2"),names,opts)
    assert second.price==.07 and log2["chosen_gain"]==pytest.approx(.0425)
    assert a.rng.bit_generator.state==snapshot[-1]
    assert log2["index"]!=log2["prior_index"]


def test_externality_and_pass_bills_in_real_solver():
    c,j,v=sample()
    # One committed task makes our own draw asymmetric. Rivals always beat us.
    v=replace(v,free=1,slots=(Slot("ours",3,0.,1.,True,False,0.),))
    a=Agent(0,"adaptive","hybrid",c,101)
    r=broadcast(j)
    opts=a.participation(v,r)
    assert opts
    worlds=tuple(World(m,1.,(rival(1,.01,start=m),),1.,1.) for m in (0,1))
    frozen=deepcopy((v,worlds,r,opts,c))
    h,d,p,x=forecasts(v,c,25)
    assert np.all(x[:,2:]>0)  # Even the nonparticipating DC and the owner consume power.
    _,index,gain,prob,values,weight=optimize(v,r,(0,1),opts,worlds,a.weights,c,a.grid)
    assert (v,worlds,r,opts,c)==frozen
    assert index==0 and np.all(gain==0) and np.all(prob==0)
    assert (values<0).all() and values[0,0]<values[1,0]
    # Check against two independently cleared, nonzero losing bills.
    for m in range(2):
        y=x.copy()
        y[m,1]+=c["forecast_increment_mw"]["H100"]
        price=Power("hybrid").clear(y,d,p)["price"][:,0]
        np.testing.assert_allclose(values[m],-np.dot(y[:,0],price),atol=1e-11,rtol=0.)
    np.testing.assert_allclose(weight,a.weights)


def test_hidden_winner_signal_uses_only_own_award():
    # In model zero the rival beats us; in model one our quote wins.
    c,j,v=sample(disclose=dict(registered=False,price=False,winner=False,window=False))
    r=broadcast(j)
    worlds=tuple(World(m,1.,(rival(1,p),),1.,1.) for m,p in enumerate((.07,.09)))
    own=rival(0,.08)
    ev=predict_outcome(worlds,c["belief_prior"],own,c,r)
    notices=[publish(r,(0,1),b,c) for b in (rival(1,.07),own)]
    assert notices[0]==notices[1] and notices[0].names==()
    outsider,_=update(c["belief_prior"],ev,notices[0],r)
    np.testing.assert_allclose(outsider,c["belief_prior"])
    for won,expected in ((False,[1.,0.]),(True,[0.,1.])):
        a=Agent(0,"adaptive","fixed",c,101)
        a.events[j.id]=(ev,r)
        record=a.observe(notices[0],own,won)
        np.testing.assert_allclose(record["posterior"],expected)


def test_winner_identity_likelihood_sums_ties_and_hidden_losers():
    c,j,v=sample(disclose=dict(registered=True,price=False,winner=True,window=False))
    r=broadcast(j)
    worlds=(World(0,.75,(rival(1,.07),rival(2,.08)),1.,1.),
            World(0,.25,(rival(1,.08),rival(2,.08)),1.,1.),
            World(1,.50,(rival(1,.09),rival(2,.09)),1.,1.),
            World(1,.50,(rival(1,.07),rival(2,.07)),1.,1.))
    p=c["belief_prior"]
    own=rival(0,.08)
    ev=predict_outcome(worlds,p,own,c,r)
    notice=publish(r,(0,1,2),rival(1,.07),c)
    posterior,lk=update(p,ev,notice,r,0,False)
    expected=np.array([.75+.25/3,.5/2])
    np.testing.assert_allclose(lk,expected)
    np.testing.assert_allclose(posterior,expected*p/np.dot(p,expected))
    assert notice.price is None and notice.start is None


@pytest.mark.parametrize("policy",["adaptive","no_cf"])
def test_reject_malformed_forecast_from_external_adapter(policy):
    c,j,v=sample()
    r=broadcast(j)
    for bids in [(rival(1,.07),rival(1,.08)),(rival(0,.07),),(rival(2,.08,2.),),
                 (replace(rival(1,.07),finish=.5),),(rival(3,.07),)]:
        z=tuple(World(m,1.,bids,1.,1.) for m in (0,1))
        a=Agent(0,policy,"fixed",c,101,predictor=StructuredPredictor(lambda *_:z))
        with pytest.raises(ValueError):
            a.bid(v,r,(0,1,2),a.participation(v,r))
        assert not a.events


def test_total_withdrawal_no_division_by_zero():
    c,j,v=sample(withdraw=1.)
    r=broadcast(j)
    a=Agent(0,"no_cf","fixed",c,101)
    with np.errstate(all="raise"):
        offer,_=a.bid(v,r,(0,1,2),a.participation(v,r))
    assert offer.price==.07


def test_registrations_before_sealing_and_hidden_owner_contract():
    c,j,v=sample()
    phases=[]
    class Spy:
        def participation(self,own,request):
            assert not any(hasattr(request,k) for k in ("revenue","penalty_rate","actual","termination","bids","reserve"))
            assert len(own.contracts)==0
            with pytest.raises(FrozenInstanceError):
                request.est=1.
            phases.append(("register",own.dc))
            return (True,) if own.dc!=2 else ()
        def bid(self,own,request,names,opts):
            assert names==(0,1)
            assert len([x for x in phases if x[0]=="register"])==3
            phases.append(("quote",own.dc))
            return rival(own.dc,.08),{}
    bidders=[Spy() for _ in range(4)]
    views={i:replace(v,dc=i) for i in (0,1,2)}
    platform=Platform(c,101)
    req,names,envelopes,_=platform.solicit(j,views,bidders)
    assert names==(0,1) and len(envelopes)==2 and req==broadcast(j)
    assert broadcast(replace(j,revenue=999.,termination=1.))==req
    assert phases==[("register",0),("register",1),("register",2),("quote",0),("quote",1)]
    with pytest.raises(ValueError):
        platform.solicit(j,views,bidders)
