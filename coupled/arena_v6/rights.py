"""V6 seller actions and separate, binding market checks. Time in hours."""
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, floor, isfinite
from numbers import Integral

from arena_v5.market import Market
from arena_v5.recent.adapter import Seller
from arena_v5.recent.meter import MeterReplay
from .batch import propose_batch, apply_batch


@dataclass(frozen=True, slots=True)
class Limit:
    keep: int        # additional free cards left after an external booking
    sell_h: float    # gross forecast service GPU hours sold in this block


@dataclass(frozen=True, slots=True)
class Plan:
    first: int
    limits: tuple[Limit, ...]

    def at(self, k):
        if k < self.first:
            raise ValueError('sale in a past block')
        # A declared terminal limit also applies beyond the forecast horizon.
        return self.limits[min(k - self.first, len(self.limits)-1)]


def split(start, end, width):
    """Half-open service intervals; never charge a whole job to its arrival bin."""
    if not 0 <= start < end or width <= 0:
        raise ValueError('invalid interval')
    for k in range(floor(start/width), ceil(end/width)):
        yield k, max(start,k*width), min(end,(k+1)*width)


class Manager(Seller):
    """One common, explicitly replaceable decision rule across all pricing arms."""
    def propose_plan(self, v, sold):
        if self.dc!=v.dc:
            raise ValueError('not my view')
        c=self.c
        width=c['block_h']
        first=floor(v.now/width)
        last=ceil((v.now+c['forecast_h'])/width)
        # Forecast arrivals using our own preceding 24 hours only. A new external
        # sale may not consume the whole headroom needed for the next review.
        forecast=v.recent_demand/24.
        keep=min(v.capacity, floor(c['keep_fraction']*forecast+.5)) if 'reserve' in self.rights else 0
        local=defaultdict(float)
        if 'quota' in self.rights:
            ids={w.id for w in v.work if not w.firm}
            for s in v.slots:
                if s.jid in ids and s.end>v.now:
                    for k,a,b in split(max(v.now,s.start),s.end,width):
                        local[k]+=(b-a)*s.gpu
        def limit(k):
            cap=v.capacity*width
            if 'quota' in self.rights:
                # Avoid claiming the same local demand twice; protect the larger
                # of the historical forecast and known local reservations.
                cap=max(sold.get(k,0.),cap-max(forecast*width,local[k]),0.)
            return Limit(keep,cap)
        return Plan(first,tuple(limit(k) for k in range(first,last+1)))

    def candidate_start(self,request):
        return self.provisional[request.id][0]

    def decline(self,request):
        self.provisional.pop(request.id)

    def revise_many(self,v):
        return propose_batch(v,self.c)


class Account:
    """Per-seller platform ledger; only a signed sale consumes the gross quota."""
    def __init__(self,capacity,width,quota_active=True):
        if not isinstance(width,Integral) or width<=0:
            raise ValueError('non-positive block')
        self.capacity=capacity
        self.quota_active=quota_active
        self.width=width
        self.plan=None
        self.sold={}
        self.signed=set()

    def publish(self,now,plan):
        if (not isinstance(plan,Plan) or plan.first!=floor(now/self.width)
                or not isinstance(plan.limits,tuple) or not plan.limits):
            raise ValueError('missing or stale plan')
        for l in plan.limits:
            if (not isinstance(l,Limit) or not isinstance(l.keep,Integral)
                    or isinstance(l.keep,bool) or not 0<=l.keep<=self.capacity
                    or not isfinite(l.sell_h) or not 0<=l.sell_h<=self.capacity*self.width+1e-9):
                raise ValueError('invalid sales plan')
        self.plan=plan

    def evaluate(self,cal,r,start):
        if self.plan is None:
            raise ValueError('no declared plan')
        reserve=quota=False
        charges=[]
        for k,a,b in split(start,min(start+r.reserve,r.hard),self.width):
            lim=self.plan.at(k)
            if lim.keep and not cal.fits(a,b,r.gpu+lim.keep,r.cpu):
                reserve=True
            h=r.gpu*max(0.,min(b,start+r.est)-a)
            if h>0:
                old=self.sold.get(k,0.)
                quota |= self.quota_active and old+h > lim.sell_h+1e-9
                charges.append((k,h,old,lim.sell_h))
        return reserve,quota,charges

    def commit(self,cal,r,start):
        reserve,quota,pieces=self.evaluate(cal,r,start)
        if reserve or quota or r.id in self.signed:
            raise ValueError('unauthorized or duplicate sale')
        self.signed.add(r.id)
        for k,h,old,limit in pieces:
            self.sold[k]=old+h
        return pieces


class Screen:
    """Market-facing adapter. Policies never receive this object or the calendar."""
    def __init__(self,agent,account,cal,audit):
        self.agent=agent
        self.book=account
        self.cal=cal
        self.audit=audit

    def register(self,v,r):
        if not self.agent.register(v,r):
            return False
        start=self.agent.candidate_start(r)
        keep,quota,_=self.book.evaluate(self.cal,r,start)
        self.audit.append((v.now,v.dc,r.id,start,keep,quota))
        if keep or quota:
            self.agent.decline(r)
            return False
        return True

    def quote(self,v,r,names):
        o=self.agent.quote(v,r,names)
        if o is not None and any(self.book.evaluate(self.cal,r,o.start)[:2]):
            raise ValueError('submitted offer breached declared rights')
        return o

    def accept(self,*args):
        return self.agent.accept(*args)

    def notice(self,*args):
        self.agent.notice(*args)


class RightsMarket(Market):
    def __init__(self,c,seed,caps):
        super().__init__(c,seed)
        self.books=[Account(int(n),c['block_h']) for n in caps]
        self.screens=[]
        self.sales=[]
        self.plans=[]

    def refresh(self,agent,v):
        book=self.books[v.dc]
        book.quota_active="quota" in agent.rights
        # The seller receives a copy, not a handle to the authoritative ledger.
        plan=agent.propose_plan(v,{k:h for k,h in book.sold.items() if k>=floor(v.now/book.width)})
        book.publish(v.now,plan)
        for k,l in enumerate(plan.limits,plan.first):
            self.plans.append((v.now,v.dc,k,v.recent_demand,l.keep,l.sell_h,book.sold.get(k,0.)))

    def clear(self,job,choice,views,agents,calendars,lines):
        wrapped=[Screen(a,self.books[i],calendars[i],self.screens) if a.rights & {'reserve','quota'} else a
                 for i,a in enumerate(agents)]
        result=super().clear(job,choice,views,wrapped,calendars,lines)
        w=result.winner
        if w and wrapped[w.seller] is not agents[w.seller]:
            for p in self.books[w.seller].commit(calendars[w.seller],result.request,w.start):
                self.sales.append((views[w.seller].now,w.seller,job.id,*p))
        return result


class Replay(MeterReplay):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.market=RightsMarket(self.c,self.market.seed,self.hw[2])
        self.batch_counts=[]

    def review(self):
        # Use the V5 single-job path for every station without a batch action.
        if not any('batch' in a.rights for a in self.agents):
            super().review()
        else:
            for i,a in enumerate(self.agents):
                if not self.pending[i]:
                    continue
                v=self.view(i)
                if 'batch' in a.rights:
                    n=apply_batch(self,i,a.revise_many(v))
                    self.batch_counts.append((self.now,i,n))
                else:
                    self.review_single(i,v)
        for i,a in enumerate(self.agents):
            if a.rights & {'quota','reserve'}:
                self.market.refresh(a,self.view(i))

    def review_single(self,i,v):
        # Same V5 clock and validation for a non-enabled site in a mixed replay.
        from arena_v5.calendar_ops import Calendar
        action=self.agents[i].revise(v)
        if action is None:
            return
        jid,t=action
        s=self.pending[i].get(jid)
        if s is None or s.firm or not self.now<=t<s.j.hard:
            raise ValueError('invalid local revision')
        old=s.booked
        if old==t:
            return
        cal=Calendar(self.cal[i].gpus,self.cal[i].cpus,(x for x in v.slots if x.jid!=jid))
        if not cal.fits(t,min(t+s.j.reserve,s.j.hard),s.j.gpu,s.j.cpu):
            raise ValueError('revision conflicts with commitments')
        self.cal[i]=cal
        s.target=t
        self.put(s,t)
        s.shifts+=1
        self.movement(s,'revision',old)
        if t==self.now:
            self.start(s)
        self.standby(i)
