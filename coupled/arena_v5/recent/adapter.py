"""Only replace the quote decision. The market keeps its original one-price rule."""
from __future__ import annotations
import json
from hashlib import blake2b
from math import ceil, floor, isfinite
from pathlib import Path

from ..engine import Engine
from ..policies import Rule
from ..protocol import Offer
from .fp import quote_fp
from .pricing import EWA, park_price


def parameters():
    return json.loads(Path(__file__).with_name('params.json').read_text())


def draw_for(seed, dc, jid):
    """Exogenous, method-independent uniform, unaffected by skipped orders."""
    key = f'{seed}/{dc}/{jid}'.encode()
    bits = blake2b(key, digest_size=8, person=b'v5-seller-draw').digest()
    return (int.from_bytes(bits, 'big') >> 11) / 2**53


def to_tick(price, tick):
    if not isfinite(price):
        raise ValueError("invalid quote")
    return round(ceil(max(0.,price)/tick)*tick,12)


def project(unit, grid):
    # Diagnostic only. Distances rounded to remove floating error, lower wins ties.
    return min(grid, key=lambda b: (round(abs(unit-b),12), b))


def method_for(arm, dc):
    method, sep, target = arm.partition('_dc')
    return 'markup' if sep and int(target) != dc+1 else method


class Seller(Rule):
    """V5 registration, choice of slot, acceptance and local scheduling are inherited."""

    def __init__(self, dc, method, c, seed, settings):
        super().__init__(dc, 'cost' if method.removeprefix('common_') == 'cost' else 'markup', c)
        self.method = method
        self.seed = seed
        self.settings = settings
        self.grid = tuple(settings['grid'])
        self.learning = EWA(len(self.grid), **settings['ewa']) if method=='ewa' else None
        self.pending = {}
        self.decisions = []
        self.feedback = []

    def ewa_state(self):
        model = self.learning
        if model is None:
            return {}
        return dict(N=model.N, attraction=json.dumps(model.A.tolist()),
                    probabilities=json.dumps(model.probs().tolist()))

    def quote(self, v, r, registered):
        assert self.dc==v.dc and self.dc in registered and r.id not in self.pending
        start,cost,booking = self.provisional[r.id]
        kind = self.method.removeprefix('common_')
        tick = self.c['tick_aud_per_gpu_h']
        base = self.c['prior_price']
        busy = sum(s.gpu for s in v.slots if s.start<=start<s.end)
        assert 0 <= busy <= v.capacity-r.gpu
        u = draw_for(self.seed,self.dc,r.id)
        row = dict(job_id=r.id,dc=self.dc,method=self.method,owner=r.owner,time=v.now,
                   roster=json.dumps(registered),n_registered=len(registered),
                   booking=booking,start=start,capacity=v.capacity,busy=busy,
                   est=r.est,hours=r.hours,cost_aud=cost,unit_cost=cost/r.hours,
                   draw=u,decision_no=len(self.decisions)+1,updates=len(self.feedback))
        action = None
        if kind in ('markup','cost'):
            # Execute the original code, including tick rounding.
            price = super().quote(v,r,registered).unit
        else:
            self.provisional.pop(r.id)
            if kind=='ewa':
                action = self.learning.choose(u)
                row.update(self.ewa_state())
                price = self.grid[action]
            elif kind=='uniform':
                action = int(u*len(self.grid))
                price = self.grid[action]
            elif kind in ('park','park_idle'):
                p = self.settings['park']
                kappa = p['base_aud_per_mwh']*v.beta*p['idle_markup']
                alpha = p['full_load_uplift']/v.capacity if kind=='park' else 0.
                price = park_price(cost,busy,r.gpu,r.est,r.hours,kappa,alpha)
                row.update(kappa=kappa,alpha=alpha,premium=kappa*r.gpu*(1+alpha*busy)*r.est)
            elif kind in ('fp','solo_fp','prior_fp'):
                fp = dict(self.settings['fp'])
                if kind=='prior_fp':
                    fp['costs']=self.settings['prior_costs']
                if self.method=='common_fp':
                    fp['bids']=[b/base for b in self.grid]
                price, info = quote_fp(dc=self.dc,registered=(self.dc,) if kind=='solo_fp' else registered,
                                       cost=cost/r.hours,ref=base,draw=u,**fp)
                row.update(info)
                action = info['fp_action']
            else:
                raise ValueError(kind)
        if self.method.startswith('common_'):
            unit = project(price,self.grid)
        elif kind in ('cost','markup','ewa','uniform'):
            unit = price
        elif kind in ('fp','solo_fp','prior_fp'):
            # These are exact integer ticks, despite binary floating point multiplication.
            unit = round(price,12)
            assert abs(unit/tick-round(unit/tick))<1e-7
        else:
            unit = to_tick(price,tick)
        row.update(unit_price=unit,raw_price=price,action=action)
        self.decisions.append(row)
        self.pending[r.id] = (action, v.now)
        return Offer(unit,start,booking)

    def notice(self, outcome, own):
        super().notice(outcome,own)
        if own is not None and outcome.owner!=self.dc and outcome.winner!=self.dc:
            self.receive(outcome.id,outcome.now,outcome.now,False,0.,0.,0.)

    def receive(self, jid, settled, now, won, payment, credit, energy):
        # Only own service receipts are delivered. No access to any other agent.
        action,submitted = self.pending.pop(jid)
        assert submitted<=settled<=now
        reward = payment-credit-energy
        if self.learning is not None:
            self.learning.update(action,reward)
        self.feedback.append(dict(job_id=jid,dc=self.dc,method=self.method,submitted=submitted,
            settled=settled,time=now,action=action,won=won,paid=payment,credit=credit,
            energy_cost=energy,reward=reward,feedback_no=len(self.feedback)+1,**self.ewa_state()))


class FeedbackEngine(Engine):
    """Attach realized receipts after both contract settlement and meter closure."""

    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.waiting_receipts=[]

    def settle_job(self,s,ok):
        super().settle_job(s,ok)
        if s.firm:
            # At a quarter boundary handle() follows the previous meter close.
            if s.end is None or (self.supply.rows and s.end <= self.supply.rows[-1]['closed_h']):
                self.deliver(s)
            else:
                self.waiting_receipts.append(s)

    def flow_check(self):
        # Called after settlement of this quarter and before subsequent decisions.
        super().flow_check()
        for s in self.waiting_receipts:
            self.deliver(s)
        self.waiting_receipts.clear()

    def deliver(self,s):
        energy = 0.
        if s.start is not None:
            assert s.end<=self.now and s.end<=self.supply.rows[-1]['closed_h']
            for q in range(floor(4*s.start),ceil(4*s.end)):
                meter=self.supply.rows[q-int(4*self.lo)]
                assert meter['q']==q and meter['closed_h']<=self.now
                hours=min(s.end,(q+1)/4)-max(s.start,q/4)
                energy += hours*s.j.gpu*self.hw[1][s.ex]*meter['price'+str(s.ex+1)]
        self.agents[s.ex].receive(s.j.id,s.settled,self.now,True,s.payment,s.credit,float(energy))
