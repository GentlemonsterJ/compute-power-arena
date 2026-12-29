"""One event clock. Physical completion times are private and never used in planning."""
from collections import deque
from dataclasses import dataclass, asdict
from heapq import heappop, heappush
from pathlib import Path
import json
from math import isfinite, inf
import numpy as np
import pandas as pd
from .calendar_ops import Calendar,Span
from .protocol import Task, Dispatch, Work, View
from .market import Market, answer, duration, earliest_local
from .supply import Supply, DT

HERE=Path(__file__).resolve().parent

def settings():
    return json.loads((HERE/'config.json').read_text())

@dataclass(slots=True)
class State:
    j: Task
    ex: int
    earliest: float
    target: float|None
    booked: float|None=None
    start: float|None=None
    end: float|None=None
    settled: float|None=None
    status: str='waiting'
    hold: float=0.
    unit_price: float=0.
    transfer: float=0.
    auction: float=0.
    fine: float=0.
    payment: float=0.
    outbound: float=0.
    booking: str="local"
    b2b_due: float|None=None
    credit: float=0.
    shifts: int=0
    displaced: int=0
    @property
    def firm(self):return self.j.owner!=self.ex

def task(row,expose=False):
    j=Task(str(row.job_id),int(row.owner),float(row.arrival),str(row.gpu_type),
           int(row.gpu_count),int(row.cpu),float(row.est),float(row.reserve),float(row.contract),
           float(row.due),float(row.hard),float(row.customer),float(row.delay_penalty_rate),
           float(row.termination_penalty),str(row.tier),bool(row.transferable),
           float(row.input_data_size),float(row.output_data_size),tuple(json.loads(row.samples_json)) if expose else ())
    if (not 0<j.est<=j.reserve or j.gpu!=row.gpu_count or j.cpu!=row.cpu or j.gpu<=0 or j.cpu<0
        or j.owner not in range(4) or not j.arrival<=j.due<j.hard or j.contract<=0 or
        j.termination+1e-8<j.late_rate*(j.hard-j.due) or
        min(j.late_rate,j.customer,j.input_gb,j.output_gb)<0 or
        not all(isfinite(k) for k in (j.est,j.reserve,j.contract,j.arrival,j.hard,j.termination,j.customer,j.late_rate,j.input_gb,j.output_gb))):
        raise ValueError('invalid task or non-monotone contract')
    return j

class Engine:
    def __init__(self,df,hw,cpu_caps,offset,seed,agents,c=None,signal='live',supply=None):
        self.c=c or settings()
        self.hours=self.c['hours']
        self.lo=-self.c['warm'];self.stop=self.hours+self.c['tail']
        self.now=float(self.lo);self.q=int(self.lo/DT)
        if len(agents)!=4 or len(set(map(id,agents)))!=4:raise ValueError('four independent policies required')
        self.agents=agents
        self.supply=supply or Supply(hw,offset,signal)
        self.signal=signal
        self.market=Market(self.c,seed)
        self.hw=hw
        self.cpu_caps=np.asarray(cpu_caps)
        self.cal=[Calendar(g,cpu) for g,cpu in zip(hw[2],cpu_caps)]
        self.models=(str(df.gpu_type.iat[0]),)*4
        self.lines=np.full((4,4),-inf)
        self.returns=np.full((4,4),-inf)
        self.source=df.copy()
        self.source['job_id']=self.source.job_id.map(str)
        self._truth=dict(zip(self.source.job_id,self.source.actual))
        if len(self._truth)!=len(df) or any(not (isfinite(t) and t>0) for t in self._truth.values()):
            raise ValueError('bad hidden execution data or duplicate id')
        self.orders={}
        self.events=[]
        self.state={}
        self.pending=[dict() for _ in range(4)]
        self.running=[dict() for _ in range(4)]
        self.cash=[dict(revenue=0.,fines=0.,bought=0.,sold=0.,auction=0.,transfer=0.,electricity=0.,credit_in=0.,credit_out=0.) for _ in range(4)]
        self.demand=[deque() for _ in range(4)]
        self.outcomes=[deque(maxlen=64) for _ in range(4)]
        self.tape=deque(maxlen=64)
        self.ledger=[];self.rounds=[];self.bids=[];self.changes=[];self.flows=[]
        self.gpu=np.zeros(4,dtype=int)
        self.cpu=np.zeros(4,dtype=int)
        self.busy=np.zeros(4)
        self.snapshot=None
        self.protect=self.c['booking_mode']!='soft'
        if not (0<=self.c['credit_cap']<=1 and self.c['credit_hours']>0 and
                self.c['booking_mode'] in ('soft','firm','choice')):raise ValueError('contract terms')
        self.deferred_by_guard=set()
        if self.c['overrun_extension_h']<=0 or self.c['review_minutes']<15 or self.c['review_minutes']%15:
            raise ValueError('invalid scheduling clock')
        for r in self.source.drop(columns='actual').itertuples(index=False):
            j=task(r,self.c["expose_prior"] and r.arrival>=0)
            if not(self.lo<=j.arrival<self.hours and j.hard<self.stop and self.models[j.owner]==j.model):
                raise ValueError('out of cohort or incompatible model')
            self.orders[j.id]=j
            self.push(j.arrival,'arrive',j.id)

    def push(self,t,kind,jid):
        if t<self.now:raise ArithmeticError('reversed clock')
        # Completions, returns, hard cut, overruns, committed starts, then new orders.
        rank={'finish':0,'delivered':1,'hard':2,'extend':3,'open':4,'arrive':5}[kind]
        heappush(self.events,(t,rank,jid,kind))

    def book_cash(self,i,key,amount,jid=None):
        if not isfinite(amount):raise ValueError('nonfinite ledger')
        self.cash[i][key]+=amount
        if amount:self.ledger.append((self.now,i,key,jid,amount))

    def protection(self,i):
        # A running task is never interrupted to reclaim a sold slot. Treat it as
        # busy through hard expiry when selling a promise, using no hidden end.
        return tuple(Span(s.j.id,self.now,s.j.hard,s.j.gpu,s.j.cpu)
                     for s in self.running[i].values())+tuple(
            Span(s.j.id,s.target,s.j.hard,s.j.gpu,s.j.cpu)
            for s in self.pending[i].values() if s.booking=="firm")

    def safe_start(self,s):
        if not self.protect or s.booking=="firm":return True
        k=s.ex
        if not any(w.booking=="firm" for w in self.pending[k].values()):return True
        guard=Calendar(self.cal[k].gpus,self.cal[k].cpus,self.protection(k))
        return guard.fits(self.now,s.j.hard,s.j.gpu,s.j.cpu)

    def view(self,i):
        recent=self.demand[i]
        while recent and recent[0][0]<self.now-24:recent.popleft()
        work=tuple(Work(s.j.id,s.j.gpu,s.j.cpu,s.earliest,s.booked,s.start,s.j.est,s.j.reserve,
               s.j.due,s.j.hard,s.firm,None if s.firm else s.j,s.booking)
               for d in (self.running[i],self.pending[i]) for s in d.values())
        fields=tuple((k,v) for k,v in self.cash[i].items() if self.signal=='live' or k!='electricity')
        return View(i,self.c['buses'][i],self.models[i],self.now,self.q,
             self.cal[i].gpus,self.cal[i].cpus,float(self.hw[0][i]),float(self.hw[1][i]),
             int(self.hw[2][i]-self.gpu[i]),int(self.cpu_caps[i]-self.cpu[i]),
             self.cal[i].snapshot(),work,self.supply.forecast(self.q)[i],self.supply.history(),
             tuple(self.tape),fields,sum(k for _,k in recent),tuple(self.outcomes[i]),self.protection(i) if self.protect else None)

    def movement(self,s,action,prev=None):
        self.changes.append((self.now,s.ex,s.j.id,action,prev,s.booked,s.target,s.firm))

    def put(self,s,t):
        j=s.j
        if not (t>=max(self.now,s.earliest) and t<j.hard):raise ValueError('invalid booking')
        hold=min(t+j.reserve,j.hard)
        self.cal[s.ex].reserve(Span(j.id,t,hold,j.gpu,j.cpu))
        s.booked=t;s.hold=hold
        if t>self.now:self.push(t,'open',j.id)

    def start(self,s):
        j=s.j;k=s.ex
        assert s.status=='waiting' and s.booked==self.now and s.start is None
        if s.booking=="firm" and s.target!=self.now:
            raise ArithmeticError('firm start moved')
        if not self.safe_start(s):
            self.cal[k].remove(j.id)
            s.booked=None
            self.deferred_by_guard.add(j.id)
            self.movement(s,'protect_firm',self.now)
            return
        self.pending[k].pop(j.id);self.running[k][j.id]=s
        self.gpu[k]+=j.gpu;self.cpu[k]+=j.cpu
        if self.cpu[k]>self.cpu_caps[k] or self.gpu[k]>self.hw[2][k]:raise ArithmeticError('oversold capacity')
        s.status='running';s.start=self.now
        self.movement(s,'start')
        # The only use of a live reference duration in the event loop.
        finish=self.now+self._truth[j.id]
        if finish<=j.hard:self.push(finish,'finish',j.id)
        if s.hold<j.hard:self.push(s.hold,'extend',j.id)

    def enter(self,j):
        if j.id in self.state:raise ValueError('duplicate request')
        i=j.owner
        warm=j.arrival<0
        v=None if warm else self.view(i)
        d=Dispatch(None,False) if warm else self.agents[i].dispatch(v,j)
        if not isinstance(d,Dispatch) or (answer(d.ask) and not j.mobile):raise ValueError('invalid dispatch')
        if d.start is not None:
            if not (isfinite(d.start) and self.now<=d.start<j.hard and
                    self.cal[i].fits(d.start,min(j.hard,d.start+j.reserve),j.gpu,j.cpu)):
                raise ValueError('infeasible local fallback')
        s=State(j,i,self.now,d.start)
        self.state[j.id]=s
        self.new_orders.append(s)
        if not warm:self.book_cash(i,'revenue',j.customer,j.id)
        self.demand[i].append((self.now,j.est*j.gpu))
        reason='warm' if warm else 'local'
        best=None;registered=valid=0
        witness=None if warm else earliest_local(v,j)
        original=d.start is None or d.start+j.est>j.due
        route='none';cutoff=None
        if d.ask:
            # Synchronous, no intervening arrivals. The validated fallback remains available.
            s.auction=self.c['auction_cost']
            self.book_cash(i,'auction',s.auction,j.id)
            views=tuple(v if k==i else self.view(k) for k in range(4))
            a=self.market.clear(j,d,views,self.agents,self.cal,self.lines)
            self.tape.append(a.notice)
            route=a.route;cutoff=a.cutoff
            reason=a.reason;best=a.best_cost;registered=len(a.notice.registered)
            for k,why,t in a.private:
                valid+=int(t is not None)
                self.bids.append((j.id,i,k,why,t.unit if t else None,t.start if t else None,
                    t.finish if t else None,t.cost if t else None,a.winner==t and t is not None,t.booking if t else None))
            if a.winner:
                win=a.winner
                s.booking=win.booking
                s.b2b_due=max(j.due,win.finish)
                s.target=win.start;s.ex=win.seller
                s.unit_price=win.unit;s.transfer=win.transfer
                s.earliest=a.request.earliest
                self.lines[i,s.ex]=s.earliest
                s.outbound=a.request.return_h
                self.book_cash(i,'transfer',s.transfer,j.id)
            if self.snapshot is None and a.winner:
                self.snapshot=dict(owner_view=asdict(v),task=asdict(j),dispatch=asdict(d),
                   winner_view=asdict(views[s.ex]),seller_request=asdict(a.request),
                   signed=asdict(a.winner),notice=asdict(a.notice))
        self.rounds.append((j.id,self.now,i,d.start,d.ask,d.fallback,d.expected,registered,
             valid,best,s.ex,reason,s.target,s.unit_price,j.hours,s.transfer,
             v.prices[0] if v else None,v.published[-1][0] if v and v.published else None,route,cutoff,witness,original,d.risk_aud,d.service_est,d.predicted_default))
        self.pending[s.ex][j.id]=s
        self.push(j.hard,'hard',j.id)
        if s.target is not None:
            self.put(s,s.target)
            self.movement(s,s.booking)
            if s.booked==self.now:self.start(s)
        else:
            self.movement(s,'standby')
            self.standby(i)

    def standby(self,k):
        # A policy can explicitly request standby. No owner choice is overwritten.
        queue=[s for s in self.pending[k].values() if s.booked is None and
               (s.target is None or s.target<=self.now) and self.now<s.j.hard]
        for s in sorted(queue,key=lambda s:(not s.firm,s.j.due,s.j.arrival,s.j.id)):
            j=s.j
            if self.gpu[k]+j.gpu>self.hw[2][k] or self.cpu[k]+j.cpu>self.cpu_caps[k]:continue
            if self.safe_start(s) and self.cal[k].fits(self.now,min(self.now+j.reserve,j.hard),j.gpu,j.cpu):
                self.put(s,self.now);self.start(s)

    def release(self,s):
        j=s.j;k=s.ex
        if s.booked is not None:self.cal[k].remove(j.id)
        if self.running[k].pop(j.id,None) is not None:
            s.end=self.now
            self.cpu[k]-=j.cpu;self.gpu[k]-=j.gpu
        self.pending[k].pop(j.id,None)

    def settle_job(self,s,ok):
        if s.settled is not None:raise RuntimeError('duplicate settlement')
        j=s.j
        if s.status=='returning':self.returning[s.ex]-=j.gpu*j.est
        self.finished[s.ex]+=j.gpu*j.est
        s.settled=self.now
        s.status=('on_time' if self.now<=j.due else 'late') if ok else 'terminated'
        s.fine=j.penalty(self.now) if ok else j.termination
        s.payment=j.hours*s.unit_price if ok and s.firm else 0.
        if s.firm:
            frac=min(1.,max(0.,self.now-s.b2b_due)/self.c['credit_hours']) if ok else 1.
            s.credit=j.hours*s.unit_price*self.c['credit_cap']*frac
        if j.arrival>=0:
            self.book_cash(j.owner,'credit_in',s.credit,j.id)
            self.book_cash(s.ex,'credit_out',s.credit,j.id)
            self.book_cash(j.owner,'fines',s.fine,j.id)
            self.book_cash(j.owner,'bought',s.payment,j.id)
            self.book_cash(s.ex,'sold',s.payment,j.id)
            self.outcomes[j.owner].append((self.now,j.id,s.status,s.fine,s.payment,'customer',
                  s.start if not s.firm else None,s.end if not s.firm else None,s.credit))
            if s.firm:self.outcomes[s.ex].append((self.now,j.id,s.status,0.,s.payment,'service',s.start,s.end,-s.credit))
        self.movement(s,s.status)

    def extend(self,k):
        # Unseen runtime overrun. First protect all running tasks, then repair
        # only waiting reservations, serving remote commitments before local ones.
        waiting=[s for s in self.pending[k].values() if s.target is not None and s.j.hard>self.now]
        self.cal[k]=Calendar(self.hw[2][k],self.cpu_caps[k])
        for s in self.running[k].values():
            j=s.j
            if s.hold<=self.now:
                s.hold=min(self.now+self.c['overrun_extension_h'],j.hard)
                if s.hold<j.hard:self.push(s.hold,'extend',j.id)
                self.movement(s,'overrun')
            self.cal[k].reserve(Span(j.id,self.now,s.hold,j.gpu,j.cpu))
        for s in sorted(waiting,key=lambda w:(w.booking!="firm",not w.firm,w.target,w.j.due,w.j.id)):
            j=s.j;old=s.booked;s.booked=None
            for a,b in self.cal[k].gaps(max(self.now,s.target),j.hard,j.gpu,j.cpu):
                if a+j.reserve<=b or b==j.hard:
                    self.put(s,a);break
            if s.booked!=old:
                s.displaced+=1
                self.movement(s,'capacity_repair',old)
        for s in waiting:
            if s.booked==self.now:self.start(s)

    def advance(self,t):
        if t<self.now:raise ArithmeticError('clock reversed')
        self.busy+=(t-self.now)*self.gpu
        self.now=t

    def handle(self):
        dirty=set();repair=set()
        while self.events and self.events[0][0]==self.now and self.events[0][1]<4:
            _,_,uid,kind=heappop(self.events)
            s=self.state[uid];j=s.j;k=s.ex
            if s.settled is not None:continue
            if kind=='finish':
                assert s.status=='running'
                self.release(s);dirty.add(k)
                s.status='returning'
                self.returning[k]+=j.gpu*j.est
                if s.firm:
                    end=max(self.now,self.returns[k,j.owner])+s.outbound
                    self.returns[k,j.owner]=max(self.returns[k,j.owner],min(end,j.hard))
                else:end=self.now
                if end<=j.hard:self.push(end,'delivered',j.id)
            elif kind=='delivered':
                assert s.status=='returning'
                self.settle_job(s,True)
            elif kind=='hard':
                if s.status!='returning':
                    self.release(s);dirty.add(k)
                self.settle_job(s,False)
            elif kind=='extend' and s.status=='running' and s.hold==self.now:
                repair.add(k)
        for k in sorted(repair|dirty):
            if k in repair or any(s.displaced and (not s.booked or s.booked>max(self.now,s.target))
                                  for s in self.pending[k].values() if s.target is not None):
                self.extend(k)
        while self.events and self.events[0][:2]==(self.now,4):
            _,_,uid,_=heappop(self.events)
            s=self.state[uid]
            if s.status=='waiting' and s.booked==self.now:self.start(s)
        for k in sorted(dirty|repair):self.standby(k)

    def review(self):
        for i in range(4):
            if not self.pending[i]:continue
            action=self.agents[i].revise(self.view(i))
            if action is None:continue
            jid,t=action
            s=self.pending[i].get(jid)
            if s is None or s.firm or not self.now<=t<s.j.hard:
                raise ValueError('cannot move a running, remote, unknown or expired order')
            old=s.booked
            if old==t:continue
            # Atomic on a local copy. An invalid action aborts the run rather
            # than silently substituting an economically different one.
            cal=Calendar(self.cal[i].gpus,self.cal[i].cpus,
                         (x for x in self.cal[i].snapshot() if x.jid!=jid))
            if not cal.fits(t,min(t+s.j.reserve,s.j.hard),s.j.gpu,s.j.cpu):
                raise ValueError('revision conflicts with commitments')
            self.cal[i]=cal
            s.target=t;self.put(s,t);s.shifts+=1
            self.movement(s,'revision',old)
            if t==self.now:self.start(s)
            self.standby(i)

    def arrivals(self):
        while self.events and self.events[0][0]==self.now:
            _,_,uid,kind=heappop(self.events)
            if kind!='arrive':raise ArithmeticError('unexpected same-time event')
            self.enter(self.orders[uid])

    def flow_check(self):
        # Per-station queue conservation including orders inherited from warm-up.
        by=np.zeros((4,4))
        for s in self.new_orders:
            j=s.j
            by[j.owner,0]+=j.est*j.gpu
            if s.firm:
                by[j.owner,1]+=j.est*j.gpu;by[s.ex,2]+=j.est*j.gpu
        for i in range(4):
            h=sum(s.j.est*s.j.gpu for d in (self.pending[i],self.running[i]) for s in d.values())
            h+=self.returning[i]
            closed=self.finished[i]
            a,out,inc,_=by[i]
            if abs(self.outstanding[i]+a+inc-out-closed-h)>1e-6:
                raise ArithmeticError('unaccounted estimated workload')
            self.flows.append((self.q,i,self.outstanding[i],a,out,inc,closed,h,
                               len(self.pending[i]),len(self.running[i])))
            self.outstanding[i]=h
        self.new_orders.clear();self.finished[:]=0

    def run(self):
        self.outstanding=np.zeros(4);self.finished=np.zeros(4)
        self.returning=np.zeros(4);self.new_orders=[]
        for q in range(int(self.lo/DT),int(self.stop/DT)):
            self.q=q
            self.handle()
            if 0<=q<4*self.hours and q%(self.c['review_minutes']//15)==0:
                self.review()
            self.arrivals()
            right=(q+1)*DT
            while self.events and self.events[0][0]<right:
                self.advance(self.events[0][0])
                self.handle();self.arrivals()
            self.advance(right)
            z=self.supply.settle(q,self.busy)
            if q>=0:
                for k,b in enumerate(z['bill']):self.book_cash(k,'electricity',float(b))
            self.busy.fill(0.)
            self.flow_check()
        if len(self.state)!=len(self.orders) or any(s.settled is None for s in self.state.values()):
            raise ArithmeticError('incomplete cohort, extend the tail')
        if any(c.snapshot() for c in self.cal) or any(self.gpu) or any(self.cpu):
            raise ArithmeticError('leaked reservation')
        if any(s.booking=="firm" and s.start!=s.target for s in self.state.values()):
            raise ArithmeticError('unfulfilled start promise')
        return self.tables()

    def tables(self):
        jobs=self.source.merge(pd.DataFrame([
            dict(job_id=s.j.id,executor=s.ex,earliest=s.earliest,target=s.target,start=s.start,
                 end=s.end,settled=s.settled,status=s.status,held_until=s.hold,
                 payment=s.payment,fine=s.fine,unit_price=s.unit_price,transfer=s.transfer,
                 auction=s.auction,outsourced=s.firm,asked=s.j.id in self.market.seen,
                 b2b_due=s.b2b_due,credit=s.credit,booking=s.booking,
                 revisions=s.shifts,repairs=s.displaced,protected_wait=s.j.id in self.deferred_by_guard)
            for s in self.state.values()]),on='job_id',validate='1:1')
        centers=[]
        for i,b in enumerate(self.cash):
            profit=b['revenue']+b['sold']-b['bought']-b['auction']-b['fines']-b['transfer']-b['electricity']+b['credit_in']-b['credit_out']
            centers.append(dict(dc=i,**b,profit=profit,gpus=self.cal[i].gpus,cpus=self.cal[i].cpus))
        def table(rows,keys):return pd.DataFrame(rows,columns=keys.split())
        return dict(jobs=jobs,centers=pd.DataFrame(centers),grid=pd.DataFrame(self.supply.rows),
             ledger=table(self.ledger,'time dc item job_id amount'),
             orders=table(self.rounds,'job_id time owner fallback_start ask fallback_cost ask_estimate registered valid best_cost executor decision initial_target unit_price hours transfer forecast published_through route cutoff feasible_start originally_rescue risk_estimated service_estimated predicted_default'),
             bids=table(self.bids,'job_id owner bidder status unit_price start finish all_in won booking'),
             schedule=table(self.changes,'time dc job_id action old_start new_start target firm'),
             flow=table(self.flows,'q dc opening arrivals exported imported settled closing waiting running'))
