"""Independent four-seller enumeration plus compatibility and feedback checks."""
from itertools import product
from math import prod
from types import SimpleNamespace as Obj

import numpy as np
import pytest
from arena_v5.recent.adapter import parameters
from arena_v5.recent.fp import solve_fp
from arena_v5.recent.test_fp import brute_force
from arena_v5.protocol import Notice
from arena_v6.rights import Manager
from arena_v6.half_market.four_fp import FourManager, solve_four, win_against_three, quote_four


def test_all_four_tie_and_reserve():
    game = solve_four(rounds=2, bids=[.8], costs=[.25])
    np.testing.assert_allclose(game.win, np.full((4,1), .7/4))
    assert game.residual == 0.
    # The archived solver is untouched.
    with pytest.raises(ValueError):
        solve_fp(4)


def test_three_rivals_exact_enumeration():
    rivals = ((.1,.2,.5,.2),(.4,.2,.15,.25),(.45,.2,.25,.1))
    reserve = (1.,.8,.6,.5)
    expected = np.zeros(4)
    for r in product(range(4), repeat=3):
        p = prod(x[a] for x,a in zip(rivals,r))
        for a in range(4):
            if min(r)>=a:
                expected[a] += reserve[a]*p/(1+r.count(a))
    np.testing.assert_allclose(win_against_three(rivals,reserve),expected,rtol=1.e-13)


def test_full_sequential_solver_against_brute_force():
    args = dict(rounds=9,bids=[.4,.7,1.1],costs=[.1,.75],reserve=[.5,1.5])
    policies, gap = brute_force(4, **args)
    p = solve_four(**args)
    np.testing.assert_allclose(p.policy,policies,atol=1.e-14)
    assert abs(p.residual-gap)<1.e-13


def sample(cls, method, roster):
    c = dict(prior_price=.08,tick_aud_per_gpu_h=.0001,markup=.25)
    a = cls(0, method, c, 101, parameters())
    a.provisional['x'] = (1., .075, 'firm')
    v = Obj(dc=0,capacity=5,slots=(),now=.1,beta=.0005)
    r = Obj(id='x',owner=-1,hours=2.,est=1.5,gpu=1)
    return a,a.quote(v,r,roster)


@pytest.mark.parametrize('method,roster',[
    ('fp',(0,)),('fp',(0,2)),('fp',(0,1,3)),('park',(0,1,2,3)),
    ('ewa',(0,1,2,3)),('markup',(0,1,2,3))])
def test_legacy_profiles_identical(method,roster):
    old,off = sample(Manager,method,roster)
    new,offer = sample(FourManager,method,roster)
    assert offer==off and old.decisions==new.decisions and old.pending==new.pending


def test_quote_and_feedback():
    four=(0,1,2,3)
    a,o=sample(FourManager,'fp',four)
    b,_=sample(Manager,'fp',(0,1,2))
    assert a.decisions[0].keys()==b.decisions[0].keys()
    assert o.unit in (.064,.072,.08,.088)
    assert 'x' not in a.provisional and 'x' in a.pending
    a.notice(Notice('x',.1,-1,four,1,.07,1.),o)
    assert not a.pending and len(a.feedback)==1 and a.feedback[0]['reward']==0
    a,o=sample(FourManager,'fp',four)
    a.notice(Notice('x',.1,-1,four,0,o.unit,1.),o)
    assert not a.feedback and 'x' in a.pending
    a.receive('x',3.,3.,True,2*o.unit,.02,.05)
    assert a.feedback[0]['reward']==pytest.approx(2*o.unit-.07) and not a.pending
    with pytest.raises(ValueError):
        quote_four(dc=0,registered=(0,1,2,2),cost=.04,ref=.08,draw=.5)
