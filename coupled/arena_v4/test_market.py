"""Economic authority and information-boundary tests of the actual V4 exchange."""
from dataclasses import FrozenInstanceError, fields, replace
import json
from math import inf, nan
from pathlib import Path

import pytest

from arena_v4.calendar_ops import Calendar, Span
from arena_v4.market import Market
from arena_v4.protocol import Dispatch, Notice, Offer, Request, Task, View


def configure():
    c = json.loads(Path(__file__).with_name("config.json").read_text())
    c.update(network_mbps=[80.] * 4, rtt_s=[0.] * 4,
             transfer_per_gb=[.01] * 4, public_prices=True, public_start=True)
    return c


def make_job(**changes):
    # Ready at 0.25 h. Execution time estimate 0.5 h, release after 1 h.
    # Transfer back takes 0.25 h. The contract bills 2 * 2 = 4 card-hours.
    return replace(Task(id="fixture", owner=1, arrival=0., model="H100",
                        gpu=2, cpu=5, est=.5, reserve=1., contract=2., due=2.,
                        hard=4., customer=1., late_rate=.5, termination=1.5,
                        tier="Standard", mobile=True, input_gb=9., output_gb=9.),
                   **changes)


class Probe:
    """A scripted policy that deliberately ignores the environment's economic model."""
    def __init__(self, dc, register, price, accept, events):
        self.dc, self.register_answer, self.offer = dc, register, price
        self.accept_answer = accept
        self.events, self.private = events, []

    def register(self, view, request):
        self.events.append(("register", self.dc))
        self.private.append(("register", view, request))
        return self.register_answer

    def quote(self, view, request, registered):
        self.events.append(("quote", self.dc))
        self.private.append(("quote", view, request, registered))
        return self.offer

    def accept(self, view, job, choice, valid, best):
        self.events.append(("accept", self.dc))
        self.private.append(("accept", view, job, choice, valid, best))
        return self.accept_answer

    def notice(self, public, own):
        self.events.append(("notice", self.dc))
        self.private.append(("notice", public, own))


def exchange(offers=None, *, job=None, choice=None, accepted=True,
             model=None, calendars=None, seed=101, config=None,
             market=None, link=None):
    models = model or ["H100"] * 4
    config = config or configure()
    job = make_job() if job is None else job
    choice = Dispatch(.0, True, .002, .001) if choice is None else choice
    offers = {} if offers is None else offers
    events = []
    agents = [Probe(i, i in offers, offers.get(i), accepted, events)
              for i in range(4)]
    calendars = calendars or [Calendar(4, 16) for _ in range(4)]
    frozen = tuple(cal.snapshot() for cal in calendars)
    views = tuple(View(dc=i, bus=config["buses"][i], model=models[i], now=0.,
                       quarter=0, capacity=cal.gpus, cpu_capacity=cal.cpus,
                       idle=.003, beta=.0006, free_gpu=cal.gpus-cal.at(0)[0],
                       free_cpu=cal.cpus-cal.at(0)[1], slots=frozen[i], work=(),
                       prices=(100.+i,) * 96, published=(), notices=(),
                       own_ledger=(("self-only", i),), recent_demand=i,
                       recent_outcomes=()) for i, cal in enumerate(calendars))
    lines = [[0.] * 4 for _ in range(4)]
    if link is not None:
        lines[job.owner][link[0]] = link[1]
    x = (market or Market(config, seed)).clear(job, choice, views, agents, calendars, lines)
    # Conditional offers and the pure allocation step cannot mutate site calendars.
    assert frozen == tuple(cal.snapshot() for cal in calendars)
    assert sum(e[0] == "notice" for e in events) == 4
    return x, agents, events


def test_accepting_a_deliberate_loss_is_valid_and_first_price_is_locked():
    job = make_job()
    a, b = Offer(.25, .25), Offer(.28, .25)
    result, agents, _ = exchange({0: a, 2: b}, job=job, accepted=True)
    terms = result.winner
    assert terms.seller == 0 and terms.unit == a.unit
    assert terms.hours == 4 and terms.payment == 1.
    assert terms.cost == pytest.approx(1.18)
    assert result.best_cost == terms.cost > job.customer
    assert terms.finish == 1.
    assert result.reason == "sold"
    assert result.notice.price == .25
    assert agents[job.owner].private[0][0] == "accept"


def test_deliberate_rejection_of_cheap_offer_is_respected():
    result, agents, _ = exchange({2: Offer(0., .25)}, accepted=False,
                                  choice=Dispatch(.0, True, 10., .001))
    assert result.winner is None and result.reason == "owner_declined"
    assert result.best_cost == pytest.approx(.18)
    assert result.request is None
    assert result.notice.registered == (2,)
    assert result.notice.price is result.notice.winner is result.notice.start is None
    assert all(a.private[-1][1] == result.notice for a in agents)


def test_only_one_valid_bid_and_private_switches():
    config = configure()
    config.update(public_prices=False, public_start=False)
    result, agents, _ = exchange({3:Offer(.2, .25)}, config=config)
    assert result.winner.seller == 3
    assert result.winner.payment == pytest.approx(.8)
    assert result.notice == Notice("fixture",0.,1,(3,),3,None,None)
    assert [a.private[-1][2] for a in agents] == [None, Offer(.2,.25), None, Offer(.2,.25)]


def test_no_bids_and_withdrawal():
    no, agents, _ = exchange()
    assert no.reason == "no_registration" and no.notice.registered == ()
    assert no.winner is no.best_cost is None
    assert len(agents[1].private) == 1
    result, _, _ = exchange({0: None})
    assert result.reason == "no_bids" and result.notice.registered == (0,)
    assert result.private[0] == (0, "withdraw", None)
    assert result.winner is None


def test_transfer_fee_affects_ranking():
    config = configure()
    config["transfer_per_gb"][0] = .04
    result, agents, _ = exchange({0: Offer(.05,.25), 3: Offer(.12,.25)}, config=config)
    assert result.winner.seller == 3
    assert result.winner.payment == pytest.approx(.48)
    assert result.winner.cost == pytest.approx(.66)
    assert len(agents[1].private[0][-2]) == 2


def test_equal_ties_are_tied_to_seed_and_id_not_prior_calls():
    offers = {0: Offer(.1,.25), 3: Offer(.1,.25)}
    wins = []
    for seed in range(256):
        market = Market(configure(),seed)
        exchange(offers, market=market, job=make_job(id="previous"))
        x, _, _ = exchange(offers, market=market)
        y, _, _ = exchange(offers, seed=seed)
        assert x.winner == y.winner
        wins.append(x.winner.seller)
    assert set(wins) == {0,3}
    assert 95 <= wins.count(0) <= 161


def test_no_rebid_no_involuntary_invitation_and_no_reassigning_nonmobile():
    m = Market(configure(),101)
    exchange({2:Offer(.2,.25)}, accepted=False, market=m)
    with pytest.raises(ValueError):
        exchange({2:Offer(.1,.25)}, market=m)
    with pytest.raises(ValueError):
        exchange(job=make_job(mobile=False))
    with pytest.raises(ValueError):
        exchange(choice=Dispatch(.25,False))


@pytest.mark.parametrize("bad,why",[
    (Offer(-1.,.25),"invalid"), (Offer(.1,-1.),"window"),
    (Offer(inf,.25),"invalid"), (Offer(.1,nan),"invalid"),
    (Offer(.10001,.25),"precision"), (Offer(True,.25),"invalid"),
    (Offer(.1,.249),"window"), (Offer(.1,1.25001),"window"),
    (("offer", .1, .25),"invalid"),
])
def test_invalid_bid_cannot_win_or_block_another_valid_bid(bad,why):
    result, agents, _ = exchange({0:bad, 3:Offer(.2,1.25)})
    assert result.winner.seller == 3 and result.winner.finish == 2
    assert result.private[0] == (0,why,None)
    assert [i.seller for i in agents[1].private[0][-2]] == [3]


def test_legally_reserved_cpu_gpu_and_type_are_checked_before_award():
    # Both requests would finish computation before the existing commitment
    # starts, but each violates the full reserve duration.
    calendars = [Calendar(4,16) for _ in range(4)]
    calendars[0].reserve(Span("cpu",.875,1.125,1,12))
    calendars[2].reserve(Span("gpu",.875,1.125,3,1))
    result, _, _ = exchange({i:Offer(.2,.25) for i in (0,2,3)},
                             calendars=calendars,model=["H100","H100","H100","A100"])
    assert result.notice.registered == (0,2)
    assert [x[1] for x in result.private] == ["resource","resource","pass"]
    assert result.winner is None


def test_rescue_includes_transit_and_late_penalty_in_comparison():
    late = Offer(.01,2.)
    normal, _, _ = exchange({0:late})
    assert normal.winner is None
    rescued, _, _ = exchange({0:late}, choice=Dispatch(None,True))
    t = rescued.winner
    assert t.finish == 2.75 and t.late == pytest.approx(.375)
    assert t.payment == pytest.approx(.04)
    assert t.cost == pytest.approx(.595)
    better, _, _ = exchange({0:late,2:Offer(.08,.25)}, choice=Dispatch(1.75,True))
    assert better.winner.seller == 2 and better.winner.late == 0
    expired, _, _ = exchange({0:Offer(.1,3.251)}, choice=Dispatch(None,True))
    assert expired.winner is None
    blocked, _, _ = exchange({0:Offer(.1,.25)}, link=(0,.125))
    assert blocked.winner is None


def test_registration_barrier_and_visibility_of_loss_information():
    a, b = Offer(.2,.25), Offer(.19,.5)
    result, agents, events = exchange({0:a, 2:b})
    assert events == [("register",i) for i in (0,2,3)] + [
        ("quote",0),("quote",2),("accept",1)] + [("notice",i) for i in range(4)]
    for i, agent in enumerate(agents):
        for obs in agent.private:
            if obs[0] == "notice":
                assert obs[1] == result.notice
                continue
            assert obs[1].dc == i and obs[1].own_ledger == (("self-only",i),)
            if i == 1:
                assert obs[0] == "accept"
                continue
            request = obs[2]
            assert isinstance(request,Request)
            assert not {"customer","late_rate","termination","actual","tier",
                        "fallback","registered","private","expected"} & {x.name for x in fields(request)}
            assert obs[0] in ("register","quote")
            if obs[0] == "quote":
                assert obs[3] == (0,2)
            with pytest.raises(FrozenInstanceError):
                request.est = 0
    assert [v.private[-1][2] for v in agents] == [a,b,b,None]
    assert not {"private","bids","offers","losers","cost","best_cost","transfer"} & {
        x.name for x in fields(result.notice)}
    # Changing a losing quote that stays a loss does not affect any other
    # non-owner observations. The owner sees all valid terms at acceptance.
    result2, agents2, _ = exchange({0: Offer(.21,.25), 2:b})
    assert result2.notice == result.notice
    assert agents[2].private == agents2[2].private
    assert agents[3].private == agents2[3].private
    assert agents[1].private != agents2[1].private


@pytest.mark.parametrize("overflow",[1e308,10**402])
def test_nonrepresentable_price_does_not_abort_valid_allocation(overflow):
    result, _, _ = exchange({0:Offer(overflow,.25),2:Offer(.2,.25)})
    assert result.private[0] == (0,"invalid",None)
    assert result.winner.seller == 2


def test_truthy_invalid_policy_outputs_cannot_approve_a_sale(monkeypatch):
    with pytest.raises(ValueError):
        exchange({0:Offer(.2,.25)}, accepted="False")
    monkeypatch.setattr(Probe, "register", lambda *args: "pass")
    with pytest.raises(ValueError):
        exchange({0:Offer(.2,.25)})


def test_agent_specific_willingness_does_not_become_a_market_price_cap():
    config = configure()
    config["max_offer_price"] = .1
    sale, _, _ = exchange({0:Offer(.8,.25)},config=config)
    assert sale.winner.unit == .8


def test_peer_draw_changes_rule_dispatch_and_quote_via_public_prices_only(monkeypatch):
    """Mechanism test using a controlled flat baseline, never a trace result."""
    import numpy as np
    from arena_v4 import supply
    from arena_v4.inputs import hardware
    from arena_v4.market import invite
    from arena_v4.policies import Rule

    cfg = configure()
    hw = hardware("kestrel",288)
    tape = np.tile([7000.,100.], (98,1))
    monkeypatch.setattr(supply,"power_data",lambda: tape)
    _, probes, _ = exchange()
    sample = probes[0].private[0][1]
    job = make_job(owner=0,arrival=.25,input_gb=0.,output_gb=0.)
    request = invite(replace(job,owner=1),0,.25,0.,2.,cfg)

    def outcome(mode,rival_fraction):
        network = supply.Supply(hw,24,mode)
        loads = hw[2] * .25 * .59
        loads[2] = hw[2][2] * .25 * rival_fraction
        network.settle(0,loads)
        v = replace(sample,now=.25,quarter=1,prices=network.forecast(1)[0],
                    published=network.history())
        dispatch = Rule(0,"local",cfg).dispatch(v,job)
        agent = Rule(0,"markup",cfg)
        assert agent.register(v,request)
        return dispatch.start, agent.quote(v,request,(0,))

    low, high = outcome("live",.59), outcome("live",.78)
    assert low[0] == .25 and high[0] > low[0]
    assert high[1].start > low[1].start
    assert high[1].unit > low[1].unit
    assert outcome("blind",.59) == outcome("blind",.78) == low
