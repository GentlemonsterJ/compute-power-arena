"""Numerical and adversarial tests for the public market primitives."""
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from exact import (Fixture, LoadWorld, bid, checks, decision, evidence, register, run)
from market import Bid, bayes, choose, eligible_costs, expected_values


def _quote(i, p):
    return Bid(i, p, 14, 15, 1000, 1000)


def test_reference_and_numeric_isolation():
    r=run()
    checks_failed=[row for row in checks(r) if not row["ok"]]
    assert not checks_failed
    assert r==run()
    assert r["public"]=={"bidder":1,"price":.07,"start":14}
    assert r["DC3"]["profits"][0][0]==-78
    assert r["DC1"]["profits"][0][0]==-35
    # With all mass on the second rival model, the pre-update best ask changes.
    same_costs=run(replace(Fixture(),prior=(0.,1.)))
    assert same_costs["DC3"]["chosen"]["action"]["price"]==.07


def test_empty_sole_tie_and_signed_fallback():
    rng=np.random.default_rng(77)
    old=rng.bit_generator.state
    b=_quote(4,.07)
    for bids,cost in [([],100),([b],74),([b],73.99),([b],-5)]:
        assert choose(eligible_costs(bids,cost,lambda _:4.),rng) is None
    winner=choose(eligible_costs([b],74.001,lambda _:4.),rng)
    assert winner==b and winner.payment==70
    assert rng.bit_generator.state==old


def test_transfer_cost_changes_the_winner_and_payment_stays_locked():
    bids=[_quote(1,.07),_quote(3,.08)]
    best=eligible_costs(bids,150,lambda x:20 if x.bidder==1 else 5)
    assert best==(bids[1],)
    assert best[0].payment==80
    with pytest.raises(FrozenInstanceError):
        best[0].price=.05


def test_ties_repeat_and_are_symmetric_under_posting_order():
    bids=[_quote(3,.07),_quote(2,.07),_quote(1,.07)]
    def sample(items):
        rng=np.random.default_rng(105)
        best=eligible_costs(items,100,lambda _:4)
        return [choose(best,rng).bidder for _ in range(9000)]
    draws=sample(bids)
    assert draws==sample(reversed(bids))
    counts=np.bincount(draws)[1:]
    assert len(counts)==3 and np.max(abs(counts-3000))<200


def test_duplicate_or_invalid_bid():
    x=_quote(1,.07)
    with pytest.raises(ValueError):
        eligible_costs([x,replace(x,price=.08)],140,lambda _:4)
    for key,value in [("price",float("nan")),("hours",float("inf")),("price",-.01),("start",15),("gpu",0)]:
        with pytest.raises(ValueError):
            replace(x,**{key:value})
    for fee in (-1,float("nan"),float("inf")):
        with pytest.raises(ValueError):
            eligible_costs([x],140,lambda _:fee)


def test_bayes_marginalizes_censored_bids_and_ties():
    # Rival and own price can coincide. Only winner identity is observed.
    possible=[_quote(1,x) for x in (.07,.08,.09)]
    own=_quote(3,.08)
    probs=np.array([[.1,.2,.7],[.4,.5,.1]])
    p=evidence(own,possible,probs,{"bidder":1})
    np.testing.assert_allclose(p,[.2,.65])
    np.testing.assert_allclose(p+evidence(own,possible,probs,{"bidder":3}),[1.,1.])
    # Private losing bid not supplied or required.
    np.testing.assert_allclose(bayes([.5,.5],p),np.array([.2,.65])/.85)
    np.testing.assert_allclose(bayes([.3,.7],[0,0]),[.3,.7])
    np.testing.assert_allclose(bayes([.5,.5],[1e-311,2e-311]),[1/3,2/3])
    with pytest.raises(ValueError):
        bayes([.5,.5],[.1,-.2])


def test_incremental_value_keeps_the_pass_bill():
    costs=np.array([[-10.,-8.,-11.],[-20.,-21.,-10.]])
    before=costs.copy()
    np.testing.assert_allclose(expected_values([.2,.8],costs),[0.,-.4,7.8])
    np.testing.assert_array_equal(before,costs)
    with pytest.raises(ValueError):
        expected_values([1.],costs)


def test_pass_and_inventory_screen():
    c=Fixture()
    assert register(c,4,LoadWorld())==()
    assert register(replace(c,installed=(999,1000,2000,1000)),1,LoadWorld())==()
    assert register(replace(c,due=14),3,LoadWorld())==()
    opponent=bid(c,3,.001,15)
    winner,trace=decision(c,1,c.slots,[opponent],[1.],LoadWorld())
    assert winner is None and trace["chosen"]["increment"]==0
