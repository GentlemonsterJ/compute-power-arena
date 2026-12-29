"""One physical market path. No access to the latent duration except at launch and ex post."""
from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace
from functools import lru_cache
import heapq
import json
import numpy as np
import pandas as pd
from planner import C,ROOT,T,plan,p2p
from legacy.workload import spread
MODEL=json.loads((ROOT/'configs/model.json').read_text())
SITES=json.loads((ROOT/'configs/sites.json').read_text())
def hardware(ds,n):
    weights=np.array(SITES['weights'])*n
    cap=weights.astype(int)
    cap[np.argsort(cap-weights,kind='stable')[:n-cap.sum()]]+=1
    assert cap.min()>0 and sum(cap)==n
    pue=np.array(SITES['pue'])
    hw=MODEL[ds]
    idle=pue*cap*(hw['idle_gpu_kW']+np.array(SITES['fixed_w'])/1000)/1000
    beta=pue*(np.array(SITES['active'])*hw['tdp_kW']-hw['idle_gpu_kW'])/1000
    return idle,beta,cap

@lru_cache(None)
def power_data():
    x=pd.read_csv(ROOT.parent/'arena_time/aemo_5min.csv')[['TOTALDEMAND','RRP']].values
    assert np.isfinite(x).all()
    return x.reshape(-1,3,2).mean(1)

def predict_past(hist,t):
    # Inputs are completed hours only. No data in [t,t+24).
    out=np.zeros((T,4,3)); n=np.zeros(T)
    for j,row in hist.items():
        if t-24*C['max_history_days']<=j<t:
            k=(j-t)%T
            out[k]+=row;n[k]+=1
    return out/np.maximum(1,n[:,None,None])

@dataclass
class State:
    job:object
    executor:int
    ready:float
    outbound:float=0.
    transfer:float=0.
    unit_price:float=0.
    delay:int=0
    start:float=np.nan
    end:float=np.nan
    settled:float=np.nan
    fine:float=0.
    payment:float=0.
    status:str='waiting'
    reason:str='local'
    @property
    def traded(self):return self.job.owner!=self.executor

class Scheduler:
    def __init__(self,df,hw):
        self.hw=hw
        self.cap=hw[2]
        self.inbox=defaultdict(list)
        self.__duration=dict(zip(df.job_id,df.actual))
        assert len(self.__duration)==len(df)
        for j in df.drop(columns='actual').sort_values(['arrival','job_id']).itertuples(index=False):
            self.inbox[int(np.floor(j.arrival))].append(j)
        self.events=[];self.states={}
        self.running=[{} for _ in range(4)]
        self.pending=[{} for _ in range(4)]
        self.wait=[[] for _ in range(4)]
        self.hist={};self.link=np.full((4,4),-np.inf)
        self.max_busy=np.zeros(4)
    def book(self,t):
        """Separate the reservation calendar from predicted energy. Both are based on visible data."""
        bookings=np.zeros((24,4));active=bookings.copy()
        for k in range(4):
            slots=[]; spans=[]
            for st in self.running[k].values():
                j=st.job
                left=j.hard-t
                def rem(z):return min(left,z if z>0 else C['residual_floor_h'])
                dur,hold=rem(j.est+st.start-t),rem(j.reserve+st.start-t)
                hold=max(hold,dur)
                spans.append((0.,hold,dur));slots.append(hold)
            slots.extend([0.]*(self.cap[k]-len(slots)));heapq.heapify(slots)
            for st in sorted(self.pending[k].values(),key=lambda s:(s.job.due,s.job.arrival,s.job.job_id)):
                j=st.job
                a=max(slots[0],st.ready-t)
                if a>=24 or t+a>=j.hard:continue
                h=min(j.hard-t,a+j.reserve)
                e=min(j.hard-t,a+j.est)
                spans.append((a,h,e))
                heapq.heapreplace(slots,h)
            if spans:
                a,h,e=np.array(spans).T
                bookings[:,k]=spread(a,h,24);active[:,k]=spread(a,e,24)
        assert np.all(active<=bookings+1e-7) and np.all(bookings<=self.cap+1e-7)
        return bookings.clip(0,self.cap),active.clip(0,self.cap)
    def new(self,j,credit,prices,shift,claims):
        i=j.owner;t=j.arrival
        assert j.job_id not in self.states
        st=State(j,i,t)
        if j.transferable and credit[i].max()>1e-8:
            st.reason='below_job_size'
            for k in np.argsort(-credit[i],kind='stable'):
                if credit[i,k]+1e-10<j.est:continue
                rt=SITES['rtt_seconds'][k]/7200
                ratio=8000/SITES['network_mbps'][k]/3600
                ready=max(t,self.link[i,k])+j.input_data_size*ratio+rt
                back=j.output_data_size*ratio+rt
                if ready+j.est+back>j.hard:
                    st.reason='transfer_deadline'
                    continue
                st.executor=int(k);st.ready=ready;st.outbound=back
                self.link[i,k]=ready
                st.transfer=(j.input_data_size+j.output_data_size)*MODEL['aud_GB']*SITES['fee_factor'][k]
                st.unit_price=prices[i,k];st.reason='delegated'
                credit[i,k]-=j.est;claims[i,k]+=j.est
                break
        elif not j.transferable:st.reason='not_mobile'
        else:st.reason='no_budget'
        if not st.traded and shift[i]>0 and shift[i]>=C['delay_rounding']*j.est and t+1+j.est<=j.due:
            st.delay=1; st.ready=t+1;shift[i]-=j.est
        self.states[j.job_id]=st
        self.pending[st.executor][j.job_id]=st
        self.push(j.hard,2,j.job_id)
        self.push(st.ready,3,j.job_id)
    def push(self,t,kind,jid):heapq.heappush(self.events,(t,kind,jid))
    def start_ready(self,k,t):
        q=self.wait[k]
        while q and len(self.running[k])<self.cap[k]:
            _,_,jid=heapq.heappop(q)
            if jid not in self.pending[k]:continue
            st=self.pending[k].pop(jid)
            assert t>=st.ready and t<st.job.hard and np.isnan(st.start)
            st.start=t;st.status='running'
            self.running[k][jid]=st
            self.max_busy[k]=max(self.max_busy[k],len(self.running[k]))
            # The execution kernel consumes the hidden reference only after the real start.
            end=t+self.__duration[jid]
            if end<=st.job.hard:self.push(end,0,jid)
    def tick(self,until,inclusive):
        while self.events and (self.events[0][0]<until or (inclusive and self.events[0][0]==until)):
            t=self.events[0][0];touched=set()
            while self.events and self.events[0][0]==t:
                _,kind,jid=heapq.heappop(self.events)
                st=self.states[jid];j=st.job;k=st.executor
                if not np.isnan(st.settled):
                    assert kind in (2,3)
                    continue
                touched.add(k)
                if kind==0:
                    self.running[k].pop(jid);st.end=t;st.status='returning'
                    if t+st.outbound<=j.hard:self.push(t+st.outbound,1,jid)
                elif kind==1:
                    st.settled=t;st.status='on_time' if t<=j.due else 'late'
                    st.fine=max(t-j.due,0)*j.delay_penalty_rate
                    if st.traded:st.payment=st.unit_price*j.contract
                elif kind==2:
                    if self.running[k].pop(jid,None) is not None:st.end=t
                    self.pending[k].pop(jid,None)
                    st.status='terminated';st.settled=t;st.fine=j.termination_penalty
                else:heapq.heappush(self.wait[k],(j.due,j.arrival,jid))
            for k in sorted(touched):self.start_ready(k,t)
    def hour(self,t,action):
        # First-hour quotas expire. No read of arrivals when choosing the plan.
        credit=np.zeros((4,4));prices=np.zeros_like(credit);delay=np.zeros(4)
        if action is not None:
            credit=np.maximum(p2p.matrix(action['w'][:1])[0],0.)
            prices=p2p.matrix(action['price'][:1])[0]
            prices=np.triu(prices)+np.triu(prices).T
            delay=action['shift'][0].copy()
        initial=credit.copy();claims=np.zeros_like(credit)
        hist=np.zeros((4,3))
        for j in self.inbox.get(t,()):
            self.tick(j.arrival,False)
            self.new(j,credit,prices,delay,claims)
            hist[j.owner]+=np.array([j.est,j.est*j.transferable,j.est*(j.arrival+1+j.est<=j.due)])
        self.tick(t+1,False)
        self.hist[t]=hist
        assert (claims<=initial+1e-8).all()
        return claims
    def output(self):
        assert len(self.states)==len(self.__duration) and (self.max_busy<=self.cap).all()
        out=[]
        for jid,st in self.states.items():
            assert st.status in ('on_time','late','terminated')
            j=st.job
            out.append(dict(**j._asdict(),actual=self.__duration[jid],executor=st.executor,ready=st.ready,
                   start=st.start,end=st.end,settled=st.settled,status=st.status,delay=st.delay,
                   outsourced=st.traded,unit_price=st.unit_price,payment=st.payment,outbound=st.outbound,
                   transfer=st.transfer,fine=st.fine,reason=st.reason))
        return pd.DataFrame(out)
