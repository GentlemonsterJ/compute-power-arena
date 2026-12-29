"""The seller searches before registration. A bid and a signed sale remain separate."""
from dataclasses import replace

import pytest
from arena_v5.calendar_ops import Calendar
from arena_v5.protocol import Request, View
from arena_v5.recent.adapter import parameters
from arena_v5.stages import stages
from .reslot import ReslotScreen, alternative
from .rights import Account, Limit, Manager, Plan


def case(price=70., capacity_guard=True, quota=False):
    c = dict(stages()['risk'], block_h=4)
    seller = Manager(1, 'markup', c, 101, parameters())
    seller.rights = frozenset({'reserve', 'quota'})
    v = View(dc=1, bus=5, model='H100', now=0., quarter=0, capacity=1, cpu_capacity=2,
             idle=.0001, beta=.001, free_gpu=1, free_cpu=2, slots=(), work=(),
             prices=(20.,)*16 + (price,)*80, published=(), notices=(), own_ledger=(),
             recent_demand=0., recent_outcomes=(), firm_guard=())
    r = Request('J', 0, 'H100', 1, 1, 1., 1., 1., 0., 0., 6., 6., 8., 0., 0., 0., (1.,))
    book = Account(1, 4, quota)
    book.publish(0., Plan(0, (Limit(int(capacity_guard), 4.), Limit(0, 4.))))
    if quota:
        book.sold[0] = 4.
    return ReslotScreen(seller, book, Calendar(1, 2), [], []), v, r


@pytest.mark.parametrize('reserve,quota', [(True, False), (False, True), (True, True)])
def test_alternative_before_first_bid(reserve, quota):
    gate, v, r = case(capacity_guard=reserve, quota=quota)
    before = gate.book.sold.copy()
    assert gate.register(v, r)
    assert gate.audit == [(0., 1, 'J', 0., reserve, quota), (0., 1, 'J', 4., False, False)]
    assert gate.alternatives == [dict(time=0., dc=1, job_id='J', first_start=0.,
         reserve_block=reserve, quota_block=quota, alt_start=4., alt_cost=pytest.approx(.07), eligible=True)]
    assert gate.agent.decisions == [] and gate.book.sold == before
    quote = gate.quote(v, r, (1, 2))
    assert quote.start == 4. and quote.unit == pytest.approx(.0875)
    assert not gate.agent.provisional and gate.book.sold == before
    assert len(gate.agent.decisions) == 1
    gate.book.commit(gate.cal, r, quote.start)
    assert gate.book.sold == {**before, 1: 1.}


def test_cheapest_admissible_not_just_first_and_no_live_state_write():
    gate, v, r = case(price=90., quota=True)
    v = replace(v, prices=(20.,)*16 + (90.,)*4 + (50.,)*76)
    before = gate.book.sold.copy()
    t, cost, _ = alternative(v, r, gate.agent.c, gate.book.plan, gate.book.sold, True)
    assert t == 5. and cost == pytest.approx(.05)
    assert gate.book.sold == before and not gate.book.signed
    assert not gate.agent.provisional and not gate.audit


@pytest.mark.parametrize('end,alt', [(4., None), (6., 4.)])
def test_missing_or_too_costly_never_registers(end, alt):
    gate, v, r = case(price=250.)
    assert not gate.register(v, replace(r, cutoff=end))
    assert len(gate.audit) == 1 and not gate.agent.provisional
    assert not gate.alternatives[0]['eligible']
    assert gate.alternatives[0]['alt_start'] == alt
    assert not gate.book.sold


def test_first_choice_unchanged_and_platform_rechecks_quote():
    gate, v, r = case(capacity_guard=False)
    assert gate.register(v, r) and gate.agent.candidate_start(r) == 0.
    assert not gate.alternatives and len(gate.audit) == 1
    gate.book.publish(0., Plan(0, (Limit(1, 4.),)))
    with pytest.raises(ValueError, match='breached'):
        gate.quote(v, r, (1,))
    assert not gate.book.sold
