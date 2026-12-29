"""Examples only. Local, cost and fixed-markup adapters share an owner rule.
No environment imports and no model training. All economic decisions are here.
"""
import math
import numpy as np
from .calendar_ops import Calendar
from .protocol import Dispatch, Offer
from .risk import buyer_cost,cost_schedule

def menu(v,job,c,remote=False,exclude=None,booking="firm"):
    early=job.earliest if remote else v.now
    back=job.return_h if remote else 0.
    limit=job.cutoff if remote else job.hard
    stop=min(v.now+c['forecast_h'],limit-job.est-back)
    if early>stop or job.model!=v.model: return ()
    if job.gpu>v.capacity or job.cpu>v.cpu_capacity:return ()
    cal=Calendar(v.capacity,v.cpu_capacity,(s for s in v.slots if s.jid!=exclude))
    # Sample the price grid, both sides of each available interval, and the
    # latest on-time start. A hold is cut off at hard termination.
    step=c['price_candidate_minutes']/60.
    pts=set()
    for a,b in cal.gaps(early,job.hard,job.gpu,job.cpu):
        if a>stop:break
        hi=stop if b==job.hard else min(stop,b-job.reserve)
        if hi+job.reserve>b and b!=job.hard:hi=math.nextafter(hi,-math.inf)
        if hi<a:continue
        pts.update((a,hi))
        due=job.due-back-job.est
        if a<=due<=hi:pts.add(due)
        for d in (0.,job.est):
            for k in range(math.ceil((a+d)/step),math.floor((hi+d)/step)+1):
                x=k*step-d
                if a<=x<=hi:pts.add(x)
    guard=None
    if v.firm_guard is not None:
        if (remote and booking=="firm") or any(s.booking=="firm" and s.start is None for s in v.work):
            guard=Calendar(v.capacity,v.cpu_capacity,v.firm_guard)
            pts.update(s.end for s in v.firm_guard if early<=s.end<=stop)
    if not pts:return ()
    power=v.beta*job.gpu
    def feasible(t):
        if guard is not None and not guard.fits(t,job.hard,job.gpu,job.cpu):return False
        return t+job.est+back<=limit and cal.fits(t,min(job.hard,t+job.reserve),job.gpu,job.cpu)
    a=np.array([t for t in sorted(pts) if feasible(t)])
    if not len(a):return ()
    # Integrate forecast prices using exact fractions of the first and final bins.
    # Only the incremental IT and cooling load of this task is added to the cost.
    pr=np.asarray(v.prices)
    if remote:
        pressure=v.recent_demand/(24*v.capacity)
        if pressure>0:
            usage=np.array([g for g,cpu in cal.profile(v.quarter/4,.25,len(pr))])*4/v.capacity
            pr=pr+c['opportunity_aud_per_hour']*np.maximum(0.,usage+pressure-1.)/v.beta
    repeat=math.ceil((4*(a[-1]+job.est)-v.quarter)/len(pr))+1
    pr=np.tile(pr,repeat)
    cum=np.r_[0.,pr.cumsum()]*.25
    def bill(t):
        u=np.maximum(0.,t*4-v.quarter)
        idx=u.astype(int)
        return cum[idx]+(u-idx)*.25*pr[idx]
    cost=power*(bill(a+job.est)-bill(a))
    if c["risk_mode"]=="risk" or (c["risk_mode"]=="timing" and not remote):
        cost=cost_schedule(job,a,cost,c,remote)
    elif not remote:cost+=np.maximum(0.,a+job.est-job.due)*job.late_rate
    return tuple(zip(a.tolist(),cost.tolist()))

def best_choice(opts):
    return min(opts,key=lambda s:(round(s[1],10),s[0]),default=None)

class Rule:
    """Independent Arena-style owner, participation and cost/markup rules."""
    def __init__(self,dc,kind,c):
        if kind not in ('cost','markup','local','standby'):raise ValueError(kind)
        self.dc=dc
        self.kind=kind
        self.c=c
        self.success=0
        self.queries=0
        self.total=0.
        self.provisional={}
        self.lags=[]
        self.pending_eta={}

    def dispatch(self,v,job):
        if self.dc!=job.owner or v.dc!=self.dc:raise ValueError('wrong owner')
        if self.kind=='standby':return Dispatch(None,False)
        opt=best_choice(menu(v,job,self.c))
        start,cost=opt or (None,job.termination)
        if start is None or start+job.est>job.due:cost=min(cost,job.termination)
        c=self.c;b=c['prior_trials']
        prob=(b*c['prior_success']+self.success)/(b+self.queries)
        unit=(b*c['prior_price']+self.total)/(b+self.success)
        gb=job.input_gb+job.output_gb
        transfer=gb*sum(x for i,x in enumerate(c['transfer_per_gb']) if i!=self.dc)/3
        gross=unit*job.hours
        risk=c.get('ask_hazard',c['delivery_hazard'])*job.termination
        failure=None
        deal=gross+transfer+risk
        if c['risk_mode']=='risk':
            # Previous own signed lags, not hidden queues or current sellers.
            possible=[i for i in range(4) if i!=self.dc]
            transit=sum((gb*8000/c['network_mbps'][i]+c['rtt_s'][i])/3600
                        for i in possible)/len(possible)
            lag=sum(self.lags[-64:]) / (min(64,len(self.lags))+b)
            eta=v.now+job.est+max(lag,transit)
            deal,risk,failure=buyer_cost(job,eta,gross,transfer,c)
        expected=c['auction_cost']+prob*deal+(1-prob)*cost
        return Dispatch(start,bool(job.mobile and self.kind!='local' and expected<cost),cost,expected,risk,gross,failure)

    def register(self,v,r):
        if self.kind in ('local','standby'):return False
        mode=self.c['booking_mode']
        legal=('firm','soft') if mode=='choice' else (mode,)
        options=[]
        for booking in legal:
            result=best_choice(menu(v,r,self.c,True,booking=booking))
            if result and math.isfinite(result[1]):
                options.append((*result,booking))
        opt=min(options,key=lambda x:(round(x[1],10),x[2]!='firm',x[0]),default=None)
        if not opt:return False
        old=[p for p in v.notices if p.owner!=self.dc]
        rivals=sum(len(set(p.registered)-{self.dc}) for p in old)/(len(old) or 1)
        prints=[p.price for p in old if p.price is not None]
        b=self.c['prior_trials']
        ref=(b*self.c['prior_price']+sum(prints))/(b+len(prints))
        willingness=min(self.c['max_offer_price'],ref*(1+1/(1+rivals)))
        hazard=0 if self.c['risk_mode']=='risk' else self.c['delivery_hazard']
        if opt[1]>=willingness*r.hours*(1-hazard):return False
        self.provisional[r.id]=opt
        return True

    def quote(self,v,r,registered):
        assert self.dc in registered
        start,cost,booking=self.provisional.pop(r.id)
        add=self.c['markup'] if self.kind=='markup' else 0.
        tick=self.c['tick_aud_per_gpu_h']
        pr=max(0.,cost)*(1+add)/r.hours
        return Offer(round(math.ceil(pr/tick)*tick,12),start,booking)

    def accept(self,v,job,fallback,proposals,best):
        n=self.c['tie_decimals_aud']
        net=best.cost
        if self.c['risk_mode']=='risk':
            net,_,_=buyer_cost(job,best.finish,best.payment,best.transfer,self.c)
        agreed=round(net,n)<round(fallback.fallback,n)
        if agreed:self.pending_eta[job.id]=best.finish-v.now-job.est
        return agreed

    def notice(self,outcome,own):
        if outcome.owner==self.dc:
            self.queries+=1
            if own is not None:
                if outcome.id in self.pending_eta:self.lags.append(self.pending_eta.pop(outcome.id))
                self.success+=1
                self.total+=own.unit

    def revise(self,v):
        # One discretionary change per review. Keep the current booking on ties.
        if self.kind=='standby':return None
        pending=[s for s in v.work if not s.firm and s.start is None and
                 s.booked is not None and s.booked>v.now]
        if not pending:return None
        w=min(pending,key=lambda x:(x.due,x.id))
        opts=menu(v,w.local_contract,self.c,exclude=w.id)
        preferred=best_choice(opts)
        if preferred is not None:
            at_old=best_choice([a for a in opts if abs(a[0]-w.booked)<1e-8])
            if at_old and preferred[1]+1e-8<at_old[1]:return w.id,preferred[0]
        return None
