"""Process-local speedup for the V5 scheduling menu used by the V6 trainer.

Install after importing the training runner. Only the candidate feasibility
test and forecast occupancy integration are changed. Unit prices, SLA formulas,
ordering and Calendar.reserve remain the original implementation.
"""
from math import ceil, floor, inf, isfinite, nextafter
import numpy as np
from arena_v5.calendar_ops import Calendar
from arena_v5.policies import menu as original
from arena_v5.risk import cost_schedule


def _profile(cal, start, n):
    """GPU component of Calendar.profile at quarter hours in the same sum order."""
    stop = start + n * .25
    values = [0.] * n
    for a,b,(g,_) in cal._segments(start,stop):
        if not g:
            continue
        i = int((a-start)*4)
        while i < n:
            end = start+(i+1)*.25
            values[i] += (min(b,end)-a)*g
            if b <= end:
                break
            a = end
            i += 1
    return np.asarray(values)


def menu(v,job,c,remote=False,exclude=None,booking="firm"):
    early=job.earliest if remote else v.now
    back=job.return_h if remote else 0.
    limit=job.cutoff if remote else job.hard
    stop=min(v.now+c['forecast_h'],limit-job.est-back)
    if early>stop or job.model!=v.model: return ()
    if job.gpu>v.capacity or job.cpu>v.cpu_capacity:return ()
    step=c['price_candidate_minutes']/60.
    if not (job.est>0 and job.reserve>0 and step>0 and early<=stop<job.hard and
            isfinite(job.hard) and isfinite(early) and isfinite(job.reserve) and
            early+job.reserve>early and stop+job.reserve>stop):
        return original(v,job,c,remote,exclude,booking)
    cal=Calendar(v.capacity,v.cpu_capacity,(s for s in v.slots if s.jid!=exclude))
    # The guard requires continuity to hard, so only its final available
    # interval can admit a candidate. Never turn its boundary into a grid point.
    threshold=early
    guard_points=()
    if v.firm_guard is not None and ((remote and booking=="firm") or
            any(s.booking=="firm" and s.start is None for s in v.work)):
        guard=Calendar(v.capacity,v.cpu_capacity,v.firm_guard)
        threshold=inf
        for lo,hi in guard.gaps(early,job.hard,job.gpu,job.cpu):
            if hi==job.hard:
                threshold=lo
        if threshold>stop:
            return ()
        guard_points=(s.end for s in v.firm_guard if threshold<=s.end<=stop)

    pts=set()
    due=job.due-back-job.est
    for a,b in cal.gaps(early,job.hard,job.gpu,job.cpu):
        if a>stop:break
        hi=stop if b==job.hard else min(stop,b-job.reserve)
        if hi+job.reserve>b and b!=job.hard:hi=nextafter(hi,-inf)
        if hi<a or hi<threshold:continue
        if b!=job.hard and hi+job.reserve>b:
            return original(v,job,c,remote,exclude,booking)
        # Every original grid point in [a,hi] fits by monotonicity of
        # t -> min(hard,t+reserve). Extra guard edges need the ordinary check.
        if a>=threshold:pts.add(a)
        pts.add(hi)
        lo=max(a,threshold)
        if lo<=due<=hi:pts.add(due)
        for d in (0.,job.est):
            for k in range(ceil((a+d)/step),floor((hi+d)/step)+1):
                x=k*step-d
                if lo<=x<=hi:pts.add(x)
    for t in guard_points:
        if t not in pts and cal.fits(t,min(job.hard,t+job.reserve),job.gpu,job.cpu):
            pts.add(t)
    if not pts:return ()
    a=np.array([t for t in sorted(pts) if t+job.est+back<=limit])
    if not len(a):return ()
    power=v.beta*job.gpu
    pr=np.asarray(v.prices)
    if remote:
        pressure=v.recent_demand/(24*v.capacity)
        if pressure>0:
            usage=_profile(cal,v.quarter/4,len(pr))*4/v.capacity
            pr=pr+c['opportunity_aud_per_hour']*np.maximum(0.,usage+pressure-1.)/v.beta
    repeat=ceil((4*(a[-1]+job.est)-v.quarter)/len(pr))+1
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


def _public_pair():
    """The registration and MAHRL alternative search use the same frozen view."""
    last=None
    def candidate(v,job,c,remote=False,exclude=None,booking="firm"):
        nonlocal last
        if not remote or booking!='firm' or exclude is not None or c['risk_mode']!='off':
            return menu(v,job,c,remote,exclude,booking)
        args=(c['forecast_h'],c['price_candidate_minutes'],c['opportunity_aud_per_hour'])
        if last and v is last[0] and job is last[1] and args==last[2]:
            return last[3]
        value=menu(v,job,c,remote,exclude,booking)
        last=(v,job,args,value)
        return value
    return candidate


def install():
    """Return a restore function. Scope is this trainer process, never the repo."""
    from arena_v5 import policies
    from arena_v6 import batch
    from arena_v6.half_pricing import terms
    from arena_v6.paper_adaptations import policy
    modules=(policies,batch,terms,policy)
    previous=tuple(m.menu for m in modules)
    def restore():
        for m,old in zip(modules,previous):
            m.menu=old
    policies.menu=batch.menu=menu
    terms.menu=policy.menu=_public_pair()
    return restore
