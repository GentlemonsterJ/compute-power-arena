"""Small, independent contract/calendar fixtures with physical hourly IEEE 30 metering."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pytest

from agents import Agent
from environment import Arena
from market import Bid
from planning import RULES, Option, calendar, feasible, options, penalty
from stream import Job


def order(id="J", owner=1, arrival=0., est=.5, due=2.5, hard=3.5,
          remote=True, gpu=1, gb=9.):
    # With 80 Mbit/s and no RTT, 9 GB requires exactly a quarter hour each way.
    return Job(str(id),owner,arrival,"H100",gpu,est,arrival,due,hard,20.,
               1.,5.,gb,gb,remote)


class Participant(Agent):
    """Deterministic fixture. Supply explicit intentions; use unmodified platform and meter."""
    def __init__(self, dc, config, rates):
        super().__init__(dc,"cost","fixed",deepcopy(config),41)
        self.rate=rates.get(dc)
        self.views=[]
        self.results=[]
        self.submitted=[]
        self.move_once=None

    def outsource(self,v,j):
        self.views.append((j.id,v))
        local=Option(v.now,v.now+j.est,0.,0.,0.)
        return local,j.mobile,dict(fallback=8.)

    def participation(self,v,r):
        self.views.append((r.id,v))
        if self.rate is None:
            return ()
        return tuple(options(v,r,self.c,self.grid,remote=True))

    def bid(self,v,r,names,opts):
        first=min(opts,key=lambda o:o.start)
        self.submitted.append((r,names,v))
        return Bid(v.dc,self.rate,first.start,first.finish,r.gpu,r.hours),{}

    def observe(self,notice,own_bid,won):
        self.results.append((notice,own_bid,won))
        return super().observe(notice,own_bid,won)

    def reschedule(self,v):
        if self.move_once is not None:
            moves=self.move_once
            self.move_once=None
            return moves
        return []


def fixture(jobs, actual, rates=None, cap=1, T=6, rules=None, real_agents=False):
    c=deepcopy(RULES)
    c.update(bandwidth_Mbps=80.,rtt_s=0.,auction_cost=.01,
             transfer_aud_GB=[.015]*4)
    c.update(rules or {})
    s=SimpleNamespace(jobs=tuple(jobs), actual=actual, T=T, cap=np.full(4,cap,int),
                      beta=np.array([.001,.002,.003,.004]), idle=np.full(4,.01), gpu_type="H100",
                      demand=np.full(T,8000.),rrp=np.arange(T,dtype=float)*10+60.,
                      meta={"seed":41})
    agents=None if real_agents else [Participant(k,c,rates or {}) for k in range(4)]
    return Arena(s,mode="fixed",rules=c,agents=agents)


@pytest.mark.parametrize("actual,delivery,loss,completed", [
    (2.,2.5,0.,True),           # exact soft deadline
    (2.5,3.,.5,True),           # half an hour of delay
    (3.,3.5,1.,True),           # exact hard deadline
    (3.125,None,5.,False),      # computation ready, result still in transit
    (4.,None,5.,False),         # hard deadline while card is occupied
    (8.,None,5.,False),         # window closes before processing ends
])
def test_delivery_boundaries_metering_and_no_double_fee(actual,delivery,loss,completed):
    j=order()
    a=fixture([j],{"J":actual},{0:.10,2:.15})
    summary,c,df,h=a.run()
    x=df.iloc[0]
    assert len(df)==1 and x.executor==0 and x.owner==1
    assert x.start==.25 and x.ready==.25
    assert x.success==completed and x.fine==loss
    assert x.on_time==(actual==2.)
    assert x.settled==(delivery if completed else j.hard)
    assert x.delivered==delivery if completed else np.isnan(x.delivered)
    assert x.committed_hours==.5 and x.locked_price==.10
    assert x.service==(.05 if completed else 0.)
    assert x.transfer==pytest.approx(.27)
    assert c.auction.sum()==c.auction.iloc[1]==.01
    assert c.customer.sum()==c.customer.iloc[1]==20.
    assert c.sold.sum()==c.bought.sum()==c.bought.iloc[1]==c.sold.iloc[0]==x.service
    assert c.fines.sum()==c.fines.iloc[1]==loss
    assert summary["total_profit"]==pytest.approx(20.-loss-.01-.27-c.electricity.sum())
    assert c.profit.iloc[0]==pytest.approx(x.service-c.electricity.iloc[0])
    # Integrate physical runtime independent of billing and contractual termination.
    t=np.arange(a.s.T)
    used=np.clip(np.minimum(t+1,.25+actual)-np.maximum(t,.25),0,1)
    np.testing.assert_allclose(h["busy"][:,0],used)
    np.testing.assert_allclose(h["busy"][:,1:],0.)
    assert x.worked_h==pytest.approx(min(actual,a.s.T-.25))
    assert c.electricity.iloc[0]==pytest.approx((a.s.rrp*(.01+.001*used)).sum())
    assert len(a.metered)==a.s.T and len(a.hour_log)==4*a.s.T
    assert [f[0] for f in a.players[0].feedback]==[x.settled]
    assert [f[0] for f in a.players[1].feedback]==[x.settled]
    with pytest.raises(RuntimeError):
        a.settle(a.orders["J"],True)
    with pytest.raises(ValueError):
        a.platform.solicit(j,{},a.players)


def test_auction_failure_fallback_fees_charged_once():
    for rates in ({},{0:20.}):
        a=fixture([order()],{"J":.5},rates)
        s,c,df,h=a.run()
        j=df.iloc[0]
        assert j.asked and not j.outsourced
        assert j.owner==j.executor==1 and j.start==0 and j.delivered==.5
        assert s["auction"]==.01 and not s["transfer"] and not s["bought"]
        assert s["bids"]==len(rates)
        assert len(a.platform.seen)==1 and not a.history[0].sold


def test_no_second_sale_same_arrival_or_overlapping_local_launch():
    orders=[order("a",est=1.,due=1.5,hard=4.,gb=0.),
            order("b",est=1.,due=1.5,hard=4.,gb=0.),
            order("c",owner=0,est=.5,remote=False)]
    a=fixture(orders,{"a":1.5,"b":.5,"c":.75},{0:.1})
    s,c,df,h=a.run()
    rows=df.set_index("job_id")
    assert df.job_id.tolist()==["a","b","c"]
    assert a.rounds[0]["participants"]==(0,) and not a.rounds[1]["participants"]
    assert s["wins"]==1 and len(a.platform.seen)==2
    assert rows.loc["a","executor"]==0 and rows.loc["b","executor"]==1
    assert rows.loc["b","start"]==0 and rows.loc["c","start"]==1.5
    assert rows.loc["a","finish"]==rows.loc["c","start"]
    assert np.max(h["busy"]-a.s.cap)<=1e-12
    np.testing.assert_allclose(h["busy"][:3,0],[1.,1.,.25])
    # A second simultaneous invitation sees the accepted obligation, not the actual end.
    v=next(v for k,v in a.players[0].views if k=="b")
    assert v.free==0 and v.slots[0].firm and v.slots[0].stop==1.
    assert not hasattr(v.contracts[0],"revenue")
    assert not feasible(.25,.5,calendar(v.slots,1,1))


def test_waiting_local_cannot_displace_confirmed_inbound():
    a=fixture([order(),order("local",owner=0,est=1.,remote=False)],{"J":.5,"local":1.},{0:.1})
    _,_,df,_=a.run()
    starts=df.set_index("job_id").start
    assert starts["J"]==.25 and starts["local"]==.75
    assert a.orders["J"].first==a.orders["J"].start


def test_simultaneous_gpu_allocation_and_release_after_underestimated_runtime():
    orders=[order("a",owner=0,gpu=2,remote=False),order("b",owner=0,gpu=2,remote=False)]
    a=fixture(orders,{"a":1.25,"b":.25},cap=3)
    _,_,df,h=a.run()
    assert df.start.tolist()==[0.,1.25]
    np.testing.assert_allclose(h["busy"][:,0],[2.,1.,0.,0.,0.,0.])
    assert a.usage.sum()==0
    bad=fixture([order(gpu=4)],{"J":.25},{0:.2},cap=3,real_agents=True)
    s,_,j,h=bad.run()
    assert not s["wins"] and s["fines"]==5 and j.start.isna().all() and h["busy"].sum()==0


def test_stale_wake_does_not_start_twice():
    j=order("move",owner=2,est=.5,remote=False)
    a=fixture([j],{"move":.5})
    a.players[2].outsource=lambda v,j:(Option(2.,2.5,0.,0.,0.),False,dict(fallback=0.))
    a.players[2].move_once=[("move",3.,.01)]
    _,c,df,h=a.run()
    assert df.start.iloc[0]==3. and df.finish.iloc[0]==3.5
    assert c.customer.sum()==20 and len(a.changes)==1 and h["busy"][2].sum()==0.


def test_private_information_immutable_feedback_and_hour_clock():
    orders=[order(),order("later",owner=0,arrival=1.,remote=False),
            order("post",owner=3,arrival=2.,remote=False)]
    a=fixture(orders,{"J":.5,"later":.5,"post":.25},{0:.1,2:.2})
    a.run()
    request,names,pre=a.players[0].submitted[0]
    assert names==(0,2)
    assert not any(hasattr(request,k) for k in ("actual","revenue","termination","fallback","penalty_rate"))
    assert not pre.grid_history and not pre.public_history and not pre.contracts and not pre.own_feedback
    assert not hasattr(pre,"actual") and not hasattr(pre,"orders")
    w=a.players[0].results[0]
    losing=a.players[2].results[0]
    observer=a.players[3].results[0]
    assert w[0]==losing[0]==observer[0] and observer[0].price==.1 and observer[1] is None
    assert w[1].price==.1 and losing[1].price==.2
    assert not hasattr(w[0],"bids")
    with pytest.raises(FrozenInstanceError):
        request.est=999.
    with pytest.raises(FrozenInstanceError):
        observer[0].price=0.
    when=next(v for key,v in a.players[0].views if key=="later")
    assert len(when.grid_history)==1 and when.grid_history[0][0]==0
    assert when.grid_history[0][2]==60. and when.grid_history[0][3]==(60.,)*4
    assert len(when.own_feedback)==1 and when.own_feedback[0][0]==1.
    assert not pre.own_feedback
    with pytest.raises(TypeError):
        when.own_feedback[0][1]="dirty"


def test_actual_outcomes_future_arrivals_and_prices_do_not_change_first_decision():
    j=order(owner=0,gb=0.,est=.5)
    more=order("extra",arrival=1.)
    a=fixture([j],{"J":.25},real_agents=True)
    b=fixture([j,more],{"J":4.,"extra":.5},real_agents=True)
    b.s.rrp[:]=500.
    a.run()
    b.run()
    assert a.rounds[0]==b.rounds[0]
    assert a.orders["J"].first==b.orders["J"].first
    assert a.orders["J"].success and not b.orders["J"].success
    assert a.book[0]["electricity"]!=b.book[0]["electricity"]


def test_penalty_curve_is_monotone():
    j=order()
    x=[penalty(j,t) for t in (0.,2.5,2.6,3.4,3.5,3.500001,4.)]
    assert x==sorted(x) and x[1]==0. and x[-2:]==[5.,5.]


def test_rollover_stale_local_slot_recovered_after_early_completion():
    # A pessimistic plan occupies the first four hours. First job actually ends after 0.5 h.
    a=fixture([order("first",owner=1,est=4.,due=4.,hard=6.,remote=False),
               order("second",owner=1,est=1.,due=2.,hard=3.,remote=False)],
               {"first":.5,"second":1.},real_agents=True)
    _,_,j,_=a.run()
    x=j.set_index("job_id").loc["second"]
    assert np.isnan(x.first_plan)
    assert x.success and 0.5<=x.start<=1.0


def test_ewa_waits_for_meter_and_accounts_across_hour_boundary():
    # Replace one script-only bidder with an actual EWA seller.
    a=fixture([order()],{"J":1.5})
    k=Agent(0,"ewa","fixed",deepcopy(a.c),41)
    a.players[0]=k
    observed=[]
    original=k.reward
    def observed_reward(jid,value):
        observed.append((jid,value,len(a.metered),a.now))
        original(jid,value)
    k.reward=observed_reward
    _,_,df,h=a.run()
    j=df.iloc[0]
    assert j.executor==0 and j.start==.25 and j.finish==1.75 and j.delivered==2.
    assert len(observed)==1 and observed[0][0]=="J" and observed[0][2:]==(2,2.)
    assert observed[0][1]==pytest.approx(j.service-.001*(.75*60+.75*70))
    assert k.N==1 and not k.chosen and not a.ewa_pending


def test_sealed_registration_barrier_and_disclosure_switch():
    j=order()
    cfg=dict(disclose=dict(winner=False,price=False,window=False,registered=False))
    a=fixture([j],{"J":.5},{0:.11,2:.10},rules=cfg)
    calls=[]
    for p in a.players:
        def wrap(method,name,dc):
            def traced(*args):
                calls.append((name,dc))
                return method(*args)
            return traced
        p.participation=wrap(p.participation,"register",p.dc)
        p.bid=wrap(p.bid,"bid",p.dc)
    a.run()
    assert [k for k,_ in calls]==["register"]*3+["bid"]*2
    assert all(a.players[i].submitted[0][1]==(0,2) for i in (0,2))
    notice=a.history[0]
    assert notice.sold and not notice.names
    assert notice.winner is notice.price is notice.start is None
    assert a.players[0].results[0][1].price==.11
    assert a.players[2].results[0][1].price==.10
    assert a.players[2].results[0][2] and not a.players[0].results[0][2]
    assert a.players[3].results[0][1] is None
    assert a.orders["J"].service==.05


def test_counterfactual_does_not_mutate_engine_or_rng():
    from beliefs import optimize
    from planning import broadcast
    from environment import allocation_rng
    a=fixture([order(gb=0.)],{"J":.75},real_agents=True)
    k=a.players[0]
    r=broadcast(a.s.jobs[0])
    v=a.view(0)
    opts=k.participation(v,r)
    assert opts
    registered=(0,2,3)
    world=k.predictor.scenarios(v,r,registered,k.c)
    real_rng=allocation_rng(a.seed,r.id)
    state=deepcopy(real_rng.bit_generator.state)
    agent_state=deepcopy(k.rng.bit_generator.state)
    before=(deepcopy(a.book),deepcopy(a.events),deepcopy(a.orders),deepcopy(a.pending),
            deepcopy(a.active),deepcopy(a.metered),deepcopy(a.history),deepcopy(a.closed))
    empty=a.busy.copy()
    first=optimize(v,r,registered,opts,world,k.weights,k.c,k.grid)
    second=optimize(v,r,registered,opts,world,k.weights,k.c,k.grid)
    assert first[0:2]==second[0:2]
    for x,y in zip(first[2:],second[2:]):
        np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(a.busy,empty)
    assert (a.book,a.events,a.orders,a.pending,a.active,a.metered,a.history,a.closed)==before
    assert a.view(0)==v and k.rng.bit_generator.state==agent_state
    assert real_rng.bit_generator.state==state and not a.platform.seen
    assert np.all(first[4][:,0]<0.)  # Losing work does not erase the seller's idle electricity bill.
