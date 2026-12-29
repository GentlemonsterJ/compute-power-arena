"""Global event calendar and private accounting. No callbacks receive a reference to this object."""
from dataclasses import dataclass,asdict,replace
from collections import deque
from heapq import heappush,heappop
from copy import deepcopy
import math,time,hashlib
import numpy as np
import pandas as pd
from agents import Agent
from market import eligible_costs, choose
from power import Power
from planning import (RULES,View,Slot,EPS,calendar,feasible,transit,penalty,fees,broadcast,publish)
import meter


@dataclass(slots=True)
class State:
    job:object
    executor:int
    first:float
    plan:float
    ready:float
    asked:bool
    award:object=None
    start:float=math.inf
    finish:float=math.inf
    delivered:float=math.inf
    settled:float=math.inf
    fine:float=0.
    service:float=0.
    transfer:float=0.
    fee:float=0.
    success:bool=False
    @property
    def firm(self):return self.award is not None


def profit(c):
    return c['customer']+c['sold']-c['bought']-c['electricity']-c['transfer']-c['fines']-c['auction']


def allocation_rng(seed,key):
    salt=int.from_bytes(hashlib.blake2b(key.encode(),digest_size=8).digest(),'little')
    return np.random.default_rng([seed,salt])


def valid(b,r,v,c):
    if b is None:return True
    lead,out=transit(r,c)
    return (b.bidder==v.dc and v.dc!=r.owner and b.gpu==r.gpu and b.hours==r.hours
            and b.start>=max(v.now,r.earliest+lead)-EPS and v.gpu_type==r.gpu_type
            and abs(b.start+r.est+out-b.finish)<EPS and b.finish<=r.due
            and feasible(b.start,r.est,calendar(v.slots,v.capacity,r.gpu)))


class Platform:
    """Registration closes before any quote. Seller views are captured before registration."""
    def __init__(self,rules,seed):
        self.c=rules;self.seed=seed
        self.seen=set()

    def solicit(self,job,views,players):
        if job.id in self.seen:raise ValueError("An invitation cannot be reopened")
        self.seen.add(job.id)
        r=broadcast(job)
        provisional={}; self.cost={}
        for k,v in views.items():
            timer=time.perf_counter()
            provisional[k]=players[k].participation(v,r)
            self.cost[k]=time.perf_counter()-timer
        names=tuple(k for k,options in provisional.items() if options)
        bids=[];private={}
        for k in names:
            timer=time.perf_counter()
            action,report=players[k].bid(views[k],r,names,provisional[k])
            self.cost[k]+=time.perf_counter()-timer
            if not valid(action,r,views[k],self.c):raise ValueError("Infeasible sealed quote")
            if action is not None:bids.append(action)
            private[k]=report
        return r,names,tuple(bids),private

    def award(self,j,bids,fallback,owner):
        extra=lambda b:fees(j,b.bidder,self.c)+penalty(j,b.finish)
        ties=owner.accept(j,bids,fallback)
        return choose(ties,allocation_rng(self.seed,j.id))


class Arena:
    def __init__(self,s,policies="adaptive",mode="hybrid",rules=None,agents=None,detail=True):
        self.s=s; self.c=deepcopy(rules or RULES);self.seed=s.meta["seed"]
        if isinstance(policies,str):policies=[policies]*4
        self.players=agents or [Agent(i,k,mode,deepcopy(self.c),self.seed) for i,k in enumerate(policies)]
        assert len(set(map(id,self.players)))==4 and all(a.dc==i for i,a in enumerate(self.players))
        self.power=Power(mode)
        self.platform=Platform(self.c,self.seed)
        self.detail=detail
        self.events=[];self.seq=0
        self.history=deque(maxlen=64);self.closed=deque(maxlen=24)
        self.busy=np.zeros((s.T,4))
        self.usage=np.zeros(4,int)
        self.now=0.
        self.active=[{} for _ in range(4)]
        self.pending=[{} for _ in range(4)]
        self.recent=[deque() for _ in range(4)]
        self.book=[dict(dc=i,customer=0.,sold=0.,bought=0.,electricity=0.,transfer=0.,fines=0.,
                        auction=0.,registered=0,bids=0,wins=0) for i in range(4)]
        self.orders={};self.metered=[];self.changes=[];self.rounds=[]
        self.hour_log=[];self.trace={};self.effort=np.zeros(4)
        self.evaluations=[0]*4
        self.ewa_pending=set()
        self.requests=[]
        for h in range(1,s.T+1):self.push(h,3,"close",h-1)
        for j in s.jobs:self.push(j.arrival,5,"new",j)

    def push(self,t,priority,kind,value):
        assert t>=self.now-EPS
        if not np.isfinite(t) or t>self.s.T:return
        self.seq+=1
        heappush(self.events,(max(t,self.now),priority,self.seq,kind,value))

    def view(self,i):
        t=self.now;s=self.s
        slots=[];contracts=[]
        for queue,run in [(self.active[i],True),(self.pending[i],False)]:
            for k,state in queue.items():
                j=state.job
                contracts.append(broadcast(j) if state.firm else j)
                start=state.start if run else state.plan
                if not np.isfinite(start):
                    slots.append(Slot(k,j.gpu,math.inf,math.inf,False,False,math.inf))
                    continue
                expected=start+j.est
                if run and expected<=t:expected=t+self.c["residual_floor"]
                if not run and start<t: start=t;expected=t+j.est
                slots.append(Slot(k,j.gpu,start,expected,run,state.firm,state.first))
        recent=self.recent[i]
        while recent and recent[0][0]<t-24:recent.popleft()
        used=self.busy[int(t),i] if t<s.T else 0.
        return View(i,t,int(self.power.b[i]+1),int(s.cap[i]),int(s.cap[i]-self.usage[i]),s.gpu_type,
                 float(s.idle[i]),float(s.beta[i]),float(used),tuple(slots),tuple(contracts),
                 tuple(self.book[i].items()),tuple(self.closed),tuple(self.history),
                 tuple(self.players[i].feedback),sum(x[1] for x in recent))

    def timed(self,k,call,*args):
        tick=time.perf_counter()
        r=call(*args)
        self.effort[k]+=time.perf_counter()-tick
        return r

    def arrive(self,j):
        assert j.id not in self.orders and self.now==j.arrival
        i=j.owner
        v=self.view(i)
        local,ask,decision=self.timed(i,self.players[i].outsource,v,j)
        self.recent[i].append((self.now,j.gpu*j.est))
        row=dict(id=j.id,time=self.now,owner=i,owner_action="Outsource" if ask else
              ("RunNow" if local and local.start<=self.now+EPS else "RunLater"),**decision)
        winner=None
        # Atomic sequence: fallback is held on the snapshot. No other order can be processed until release.
        if ask:
            if local is None or not feasible(local.start,j.est,calendar(v.slots,v.capacity,j.gpu)) or local.finish>j.hard:
                raise ValueError("Auction requires a reserved feasible fallback")
            self.book[i]["auction"]+=self.c["auction_cost"]
            views={k:self.view(k) for k in range(4) if k!=i}
            r,names,bids,private=self.platform.solicit(j,views,self.players)
            winner=self.platform.award(j,bids,decision["fallback"],self.players[i])
            notice=publish(r,names,winner,self.c)
            self.history.append(notice)
            envelopes={b.bidder:b for b in bids}
            for k,a in enumerate(self.players):
                if k in names:self.book[k]["registered"]+=1
                if k in envelopes:self.book[k]["bids"]+=1
                won=bool(winner and k==winner.bidder)
                if won:self.book[k]["wins"]+=1
                info=a.observe(notice,winner if k==i else envelopes.get(k),won)
                if k in private:private[k].update(info)
                if won and a.kind=="ewa":self.ewa_pending.add(j.id)
            row.update(request=asdict(r),participants=names,bids=[asdict(b) for b in bids],
                       public=asdict(notice),decisions=private,
                       ranking=[(b.bidder,b.payment+fees(j,b.bidder,self.c)+penalty(j,b.finish)) for b in bids])
            for k,seconds in self.platform.cost.items(): self.effort[k]+=seconds
            if self.detail and (not self.trace or (winner and "winner" not in self.trace)):
                self.trace.update(owner_before=asdict(v),private_views={k:asdict(q) for k,q in views.items()},
                                  request=asdict(r),round=row,owner_contract=asdict(j))
                if winner:self.trace["winner"]=winner.bidder
        dest=winner.bidder if winner else i
        ready=j.earliest+(transit(j,self.c)[0] if winner else 0.)
        target=winner.start if winner else (local.start if local else math.inf)
        st=State(j,dest,target,target,ready,ask,winner)
        if winner:
            st.transfer=fees(j,dest,self.c)
            self.book[i]["transfer"]+=st.transfer
        if ask:st.fee=self.c["auction_cost"]
        self.orders[j.id]=st
        self.pending[dest][j.id]=st
        self.push(j.hard,2,"expire",j.id)
        if target>self.now:self.push(target,4,"wake",j.id)
        row.update(executor=dest,planned=target if np.isfinite(target) else None,fee=st.fee)
        self.rounds.append(row)
        if ask:
            self.replan("auction",j.id)
        self.start_ready()

    def replan(self,reason,event_id=None):
        for k,agent in enumerate(self.players):
            self.evaluations[k]+=1
            if not self.pending[k]:continue
            v=self.view(k)
            moves=self.timed(k,agent.reschedule,v)
            for jid,target,saving in moves:
                st=self.pending[k][jid]
                assert not st.firm and st.start==math.inf and target>=self.now
                self.move(st,target,reason,event_id,saving)

    def move(self,st,t,reason,event,saving):
        if st.plan==t:return
        self.changes.append(dict(job_id=st.job.id,dc=st.executor,time=self.now,old=st.plan,new=t,
                              reason=reason,event=event,expected_saving=saving))
        st.plan=t
        if t>self.now:self.push(t,4,"wake",st.job.id)

    def start_ready(self):
        for i in range(4):
            if not self.pending[i] or self.usage[i]>=self.s.cap[i]:continue
            due=[st for st in self.pending[i].values() if st.plan<=self.now and st.ready<=self.now]
            for st in sorted(due,key=lambda x:(not x.firm,x.first,x.job.due,x.job.id)):
                j=st.job
                if self.usage[i]+j.gpu>self.s.cap[i] or self.now>=j.hard:continue
                # If an earlier job overran, do not let a local start crowd out a future commitment.
                if not st.firm:
                    protected=[s for s in self.view(i).slots if s.running or s.firm]
                    if not feasible(self.now,j.est,calendar(protected,self.s.cap[i],j.gpu)):continue
                self.usage[i]+=j.gpu
                assert st.start==math.inf and self.now>=st.ready and self.usage[i]<=self.s.cap[i]
                st.start=self.now
                self.active[i][j.id]=self.pending[i].pop(j.id)
                # Only the event calendar reads the hidden duration at launch.
                self.push(self.now+self.s.actual[j.id],0,"finish",j.id)

    def complete(self,jid):
        st=self.orders[jid];j=st.job
        self.active[st.executor].pop(jid)
        self.usage[st.executor]-=j.gpu
        st.finish=self.now
        if not np.isfinite(st.settled):
            delivery=self.now+(transit(j,self.c)[1] if st.firm else 0.)
            if delivery<=j.hard:self.push(delivery,1,"deliver",jid)

    def settle(self,st,delivered):
        if np.isfinite(st.settled):raise RuntimeError("Duplicate settlement")
        j=st.job; i=j.owner; k=st.executor
        st.settled=self.now
        if delivered:st.delivered=self.now
        st.success=delivered and self.now<=j.hard
        st.fine=penalty(j,self.now) if st.success else j.termination
        self.book[i]["customer"]+=j.revenue
        self.book[i]["fines"]+=st.fine
        if st.firm and st.success:
            st.service=st.award.payment
            self.book[k]["sold"]+=st.service
            self.book[i]["bought"]+=st.service
        self.pending[k].pop(j.id,None)
        self.players[i].feedback.append((self.now,j.id,"customer",j.revenue-st.fine-st.fee-st.transfer-st.service,
                                         st.success,st.fine))
        if st.firm:self.players[k].feedback.append((self.now,j.id,"service",st.service,st.success))

    def close(self,h):
        assert h==len(self.metered)
        mw=self.s.idle+self.s.beta*self.busy[h]
        r=self.power.clear(mw[None,:],self.s.demand[h:h+1],self.s.rrp[h:h+1])
        self.metered.append(r)
        self.closed.append((h,float(self.s.demand[h]),float(self.s.rrp[h]),tuple(r["price"][0])))
        for k,c in enumerate(self.book):
            c["electricity"]+=mw[k]*r["price"][0,k]
            self.hour_log.append(dict(hour=h,**c,profit=profit(c)))
        # Delayed EWA cash flow only after all relevant electricity bills are observable.
        for key in tuple(sorted(self.ewa_pending)):
            st=self.orders[key]
            if not np.isfinite(st.settled) or (key in self.active[st.executor] and self.now<self.s.T):continue
            k=st.executor; expense=0.
            if np.isfinite(st.start):
                for u in range(int(st.start),int(math.ceil(min(st.finish,self.s.T)))):
                    duration=min(st.finish,u+1)-max(st.start,u)
                    expense+=duration*self.s.beta[k]*st.job.gpu*self.metered[u]["price"][0,k]
            self.players[k].reward(key,st.service-expense)
            self.ewa_pending.remove(key)

    def run(self):
        while self.events:
            t,priority,_,kind,key=heappop(self.events)
            if t>self.now:
                assert t<=math.floor(self.now)+1+EPS
                self.busy[int(self.now)]+=(t-self.now)*self.usage
                self.now=t
            if kind=="new":
                self.arrive(key)
                continue
            if kind=="finish":self.complete(key)
            elif kind=="deliver":self.settle(self.orders[key],True)
            elif kind=="expire":
                st=self.orders[key]
                if not np.isfinite(st.settled):self.settle(st,False)
            elif kind=="close":
                if self.now==self.s.T:
                    for st in self.orders.values():
                        if not np.isfinite(st.settled):self.settle(st,False)
                self.close(key)
                if self.now<self.s.T:self.replan("hour")
            if self.now<self.s.T and (not self.events or self.events[0][0]>t or self.events[0][1]>=5):
                self.start_ready()
        return self.output()

    def output(self):
        s=self.s
        assert len(self.orders)==len(s.jobs) and len(self.metered)==s.T
        assert all(np.isfinite(st.settled) for st in self.orders.values())
        hours={k:np.concatenate([h[k] for h in self.metered]) for k in self.metered[0]}
        hours.update(busy=self.busy,mw=s.idle+self.busy*s.beta,rrp=s.rrp,demand=s.demand)
        rows=[]
        for st in self.orders.values():
            j=st.job
            duration=min(s.T,st.finish)-min(s.T,st.start)
            rows.append(dict(job_id=j.id,owner=j.owner,executor=st.executor,arrival=j.arrival,
                gpu_type=j.gpu_type,gpu=j.gpu,earliest=j.earliest,est=j.est,actual=s.actual[j.id],
                due=j.due,hard=j.hard,customer=j.revenue,delay_penalty_rate=j.penalty_rate,
                termination_penalty=j.termination,input_data_size=j.input_gb,output_data_size=j.output_gb,
                transferable=j.mobile,asked=st.asked,outsourced=st.firm,first_plan=st.first,last_plan=st.plan,
                ready=st.ready,start=st.start,finish=st.finish,delivered=st.delivered,settled=st.settled,
                on_time=st.delivered<=j.due,success=st.success,deferred=st.first>st.ready+EPS,
                status=("on_time" if st.delivered<=j.due else "late" if st.success else "terminated"),
                committed_hours=st.award.hours if st.firm else 0.,locked_price=st.award.price if st.firm else 0.,
                service=st.service,transfer=st.transfer,fine=st.fine,inquiry=st.fee,
                worked_h=j.gpu*duration,promise_slip=st.firm and st.start>st.first+EPS))
        jobs=pd.DataFrame(rows).replace(np.inf,np.nan)
        assert abs(jobs.worked_h.sum()-self.busy.sum())<1e-6
        centers=pd.DataFrame([dict(**c,profit=profit(c),decision_seconds=self.effort[k],
                                   reevaluations=self.evaluations[k]) for k,c in enumerate(self.book)])
        summary,centers=meter.evaluate(jobs,centers,hours,s.cap,self.power.limits)
        return summary,centers,jobs,hours
