"""Public contract and bidding interface. Monetary units are AUD, times are hours."""
from dataclasses import dataclass,replace
from copy import deepcopy
from pathlib import Path
import json
import math
import numpy as np
from arena_v5.protocol import Request,Offer
from arena_v5.policies import menu
from arena_v5.recent.adapter import to_tick
from arena_v5.recent.pricing import park_price
from arena_v6.half_market.four_fp import FourManager

CONFIG=json.loads(Path(__file__).with_name('pricing.json').read_text())

@dataclass(frozen=True,slots=True)
class Rules:
    late_per_hour:float
    termination:float

    @classmethod
    def from_budget(cls,j):
        if j.customer<=0: raise ValueError('nonpositive customer budget')
        rates=cls(j.late_rate/j.customer,j.termination/j.customer)
        if not (0<=rates.late_per_hour*(j.hard-j.due)<=rates.termination+1e-9
                and math.isfinite(rates.termination)):
            raise ValueError('non-monotone penalty')
        return rates

    def sign(self,j,w):
        return replace(j,owner=w.seller,customer=w.payment,mobile=False,
                       late_rate=w.payment*self.late_per_hour,termination=w.payment*self.termination)

    def retention(self,starts,samples,due,hard):
        if not samples:raise ValueError('missing historical samples')
        finish=np.asarray(starts)[:,None]+np.asarray(samples)[None,:]
        fractions=np.where(finish>hard,self.termination,np.maximum(0.,finish-due)*self.late_per_hour)
        return 1.-fractions.mean(axis=1)

@dataclass(frozen=True,slots=True,kw_only=True)
class CustomerRequest(Request):
    rules:Rules

def public_config(c,parameters):
    conf=deepcopy(c)
    settings=deepcopy(parameters)
    if c['retail']:
        base=CONFIG['public_reference_aud_gpu_h']
        ratios=CONFIG['public_grid_ratios']
        settings['grid']=[round(base*q,12) for q in ratios]
        settings['fp']['bids']=list(ratios)
        conf.update(prior_price=base,max_offer_price=max(settings['grid']))
    return conf,settings

class Site(FourManager):
    """V6 agent; separate public quote state when split. Physical reservations stay at the DC."""
    def __init__(self,dc,method,config,seed,params,*,retail_channel=False):
        super().__init__(dc,method,config,seed,params)
        self.retail_channel=retail_channel
        self.public=None
        self.assessments=[]
        self.risk_pending={}
        if not retail_channel and config['split']:
            c,s=public_config(config,params)
            self.public=Site(dc,method,c,seed,s,retail_channel=True)

    def receive(self,jid,settled,now,won,payment,credit,energy):
        if self.public is not None and jid in self.public.pending:
            return self.public.receive(jid,settled,now,won,payment,credit,energy)
        super().receive(jid,settled,now,won,payment,credit,energy)

    def register(self,v,r):
        if not isinstance(r,CustomerRequest):
            return super().register(v,r)
        assert r.owner==-1 and v.dc==self.dc
        # Retain the exact V5 candidate calendar and marginal electricity/opportunity cost.
        # Switch off its B2B credit adjustment, since a raw customer contract has different terms.
        slots=menu(v,r,dict(self.c,risk_mode='off'),remote=True,booking='firm')
        row=dict(job_id=r.id,dc=self.dc,time=v.now,due=r.due,hard=r.hard,
                 late_per_hour=r.rules.late_per_hour,termination=r.rules.termination,
                 n_slots=len(slots),n_samples=len(r.samples),reason='no_slot')
        self.assessments.append(row)
        if not slots:return False
        starts,raw=map(np.asarray,zip(*slots))
        retain=r.rules.retention(starts,r.samples,r.due,r.hard)
        costs=np.divide(raw,retain,out=np.full(len(raw),np.inf),where=retain>1e-9)
        # Same tie rule as best_choice; menu orders candidates by start.
        best=int(np.argmin(np.round(costs,10)))
        if not np.isfinite(costs[best]):
            row['reason']='nonpositive_retention'
            return False
        t,base,net,cost=map(float,(starts[best],raw[best],retain[best],costs[best]))
        old=[m for m in v.notices if m.owner!=self.dc]
        rivals=sum(len(set(m.registered)-{self.dc}) for m in old)/(len(old) or 1)
        prints=[m.price for m in old if m.price is not None]
        prior=self.c['prior_trials']
        ref=(prior*self.c['prior_price']+sum(prints))/(prior+len(prints))
        willingness=min(self.c['max_offer_price'],ref*(1+1/(1+rivals)))
        row.update(start=t,forecast_cost=base,retention=net,break_even=cost/r.hours,
                   willingness=willingness,history=len(old),reason='too_costly')
        if cost>=willingness*r.hours:return False
        row['reason']='submitted_to_screen'
        self.provisional[r.id]=(t,cost,'firm')
        self.risk_pending[r.id]=row
        return True

    def decline(self,r):
        if isinstance(r,CustomerRequest):self.risk_pending.pop(r.id)['reason']='reserve_or_quota'
        super().decline(r)

    def quote(self,v,r,registered):
        offer=super().quote(v,r,registered)
        if not isinstance(r,CustomerRequest):return offer
        row=self.risk_pending.pop(r.id)
        decision=self.decisions[-1]
        assert decision['job_id']==r.id and offer.start==row['start']
        if self.c['retail'] and self.method=='park':
            # Keep Park's load-sensitive premium, with a service-tariff rather than an energy anchor.
            kappa=self.c['prior_price']*CONFIG['park_service_premium_fraction']
            raw=park_price(decision['cost_aud'],decision['busy'],r.gpu,r.est,r.hours,kappa,decision['alpha'])
            offer=Offer(to_tick(raw,self.c['tick_aud_per_gpu_h']),offer.start,offer.booking)
            decision.update(unit_price=offer.unit,kappa=kappa,raw_price=raw,premium=raw*r.hours-decision['cost_aud'])
        row.update(reason='quoted',unit_price=offer.unit)
        decision.update(late_per_hour=r.rules.late_per_hour,termination=r.rules.termination,
            retention=row['retention'],forecast_cost=row['forecast_cost'],reference=self.c['prior_price'],
            expected_fine=(1-row['retention'])*r.hours*offer.unit,
            expected_margin=row['retention']*r.hours*offer.unit-row['forecast_cost'])
        return offer
