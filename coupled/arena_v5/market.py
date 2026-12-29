"""Atomic invitation, registration, sealed offers, ranking and owner choice."""
from dataclasses import dataclass
from math import isfinite
from hashlib import blake2b
import numpy as np
from arena_v1.market import choose
from .calendar_ops import Calendar
from .protocol import Dispatch, Offer, Terms, Request, Notice

@dataclass(frozen=True, slots=True)
class Result:
    winner: Terms|None
    request: Request|None
    notice: Notice
    private: tuple
    reason: str
    best_cost: float|None
    route: str
    cutoff: float

def keyed_rng(seed, uid):
    key=blake2b(str(uid).encode(),digest_size=16,person=b'v4-owner-tie').digest()
    return np.random.default_rng([seed,int.from_bytes(key,'big')])

def duration(gb,seller,c):
    return (gb*8000/c['network_mbps'][seller]+c['rtt_s'][seller]/2)/3600 if gb else 0.

def invite(j, i, now, line, cutoff, c):
    return Request(j.id,j.owner,j.model,j.gpu,j.cpu,j.est,j.reserve,j.hours,
                   max(now,line)+duration(j.input_gb,i,c),duration(j.output_gb,i,c),
                   j.due,cutoff,j.hard,(j.input_gb+j.output_gb)*c['transfer_per_gb'][i],
                   j.input_gb,j.output_gb,j.samples)

def valid_offer(o,r,i,j,calendar,c):
    try:
        return _valid_offer(o,r,i,j,calendar,c)
    except (OverflowError, TypeError, ValueError):
        return None,'invalid'

def answer(x):
    if not isinstance(x,(bool,np.bool_)):raise ValueError("explicit boolean required")
    return bool(x)

def _valid_offer(o,r,i,j,calendar,c):
    if o is None: return None,'withdraw'
    if not isinstance(o,Offer) or any(isinstance(x,bool) or not isinstance(x,(int,float)) or
            not isfinite(x) for x in (o.start,o.unit)) or o.unit<0: return None,'invalid'
    if o.booking not in ('firm','soft') or c['booking_mode'] not in ('choice',o.booking):
        return None,'booking'
    tick=c['tick_aud_per_gpu_h']
    if abs(o.unit/tick-round(o.unit/tick))>1e-7: return None,'precision'
    finish=o.start+r.est+r.return_h
    if o.start<r.earliest or finish>r.cutoff or o.start>=j.hard: return None,'window'
    if not calendar.fits(o.start,min(o.start+r.reserve,j.hard),j.gpu,j.cpu): return None,'resource'
    unit=round(round(o.unit/tick)*tick,12)
    if not isfinite(unit*r.hours): return None,'invalid'
    return Terms(j.id,i,unit,o.start,finish,r.hours,r.transfer,j.penalty(finish),o.booking),'valid'

def earliest_local(v,j):
    """Price-independent witness of a local slot. Only the owner's current calendar is used."""
    if v.model!=j.model or v.now+j.est>j.due:return None
    cal=Calendar(v.capacity,v.cpu_capacity,v.slots)
    guard=None
    if v.firm_guard is not None and any(w.booking=='firm' and w.start is None for w in v.work):
        guard=Calendar(v.capacity,v.cpu_capacity,v.firm_guard)
    for a,b in cal.gaps(v.now,j.hard,j.gpu,j.cpu):
        if a+j.est>j.due:break
        candidates=[a]
        if guard:
            candidates+=sorted({s.end for s in v.firm_guard if a<s.end<b and s.end+j.est<=j.due})
        for t in candidates:
            if min(t+j.reserve,j.hard)>b:break
            if not guard or guard.fits(t,j.hard,j.gpu,j.cpu):
                return t
    return None

class Market:
    def __init__(self,config,seed):
        self.config=config
        self.seed=seed
        self.seen=set()

    def clear(self,job,choice,views,agents,calendars,lines):
        if job.id in self.seen or not (job.mobile and answer(choice.ask)): raise ValueError('inadmissible invitation')
        self.seen.add(job.id)
        c=self.config
        dc=job.owner
        now=views[dc].now
        if c['route_rule']=='legacy':
            rescue=choice.start is None or choice.start+job.est>job.due
        elif c['route_rule']=='proof':
            rescue=earliest_local(views[dc],job) is None
        elif c['route_rule']=='normal_only':
            rescue=False
        else:raise ValueError('route rule')
        cutoff=min(job.hard,job.due+(c['rescue_grace_h'] if rescue else 0.))
        req={i:invite(job,i,now,lines[dc][i],cutoff,c) for i in range(4) if i!=dc}
        # All pass/bid choices are collected before the roster becomes available.
        names=tuple(i for i,r in req.items() if views[i].model==r.model and
                    answer(agents[i].register(views[i],r)))
        sealed={i:agents[i].quote(views[i],req[i],names) for i in names}
        valid=[]; detail=[]
        for i,r in req.items():
            o=sealed.get(i)
            t,why=valid_offer(o,r,i,job,calendars[i],c) if i in names else (None,'pass')
            if t and t.booking=="firm" and views[i].firm_guard is not None:
                safe=Calendar(views[i].capacity,views[i].cpu_capacity,views[i].firm_guard)
                if not safe.fits(t.start,job.hard,job.gpu,job.cpu):
                    t,why=None,'firm_conflict'
            if t:valid.append(t)
            detail.append((i,why,t))
        # Primary score includes known transmission and predicted contractual lateness.
        def score(a): return round(a.cost,c['tie_decimals_aud'])
        best=None;winner=None;reason='no_bids' if names else 'no_registration'
        if valid:
            low=min(map(score,valid))
            best=choose(tuple(t for t in valid if score(t)==low),keyed_rng(self.seed,job.id))
            if answer(agents[dc].accept(views[dc],job,choice,tuple(valid),best)):
                winner=best
                reason='sold'
            else: reason='owner_declined'
        pub=Notice(job.id,now,dc,names,winner.seller if winner else None,
                   winner.unit if winner and c['public_prices'] else None,
                   winner.start if winner and c['public_start'] else None)
        for i,agent in enumerate(agents):
            own=Offer(winner.unit,winner.start,winner.booking) if i==dc and winner else sealed.get(i)
            agent.notice(pub,own)
        return Result(winner,req[winner.seller] if winner else None,pub,
                      tuple(detail),reason,best.cost if best else None,"rescue" if rescue else "normal",cutoff)
