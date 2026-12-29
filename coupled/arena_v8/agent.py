"""Public channel only. The V7 exchange, local customers and DC-to-DC terms stay intact."""
import json
import numpy as np
from arena_v5.calendar_ops import Calendar
from arena_v6.half_pricing import terms
from arena_v6.rights import Account
from arena_v7.pricing import Pricing, GRID
from .demand import CONFIG,CONTROL,ADAPT,LEDGER,POWER,PRICES,estimate,posterior,residual,choose
from .memory import Memory
from .power import PowerModel

assert np.array_equal(GRID,PRICES)

def pack(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False,
                      default=lambda y:y.tolist() if isinstance(y,np.ndarray) else y.item())

def numeric(a):
    return [round(float(x),8) for x in a]

def public_plan(v,req,account,cfg):
    """Use only a detached copy of THIS provider's declared limits and reservations."""
    slots=terms.menu(v,req,dict(cfg,risk_mode='off'),remote=True,booking='firm')
    if not slots:return None, 'no_slot'
    calendar=Calendar(v.capacity,v.cpu_capacity,v.slots)
    legal=[(a,b) for a,b in slots if not any(account.evaluate(calendar,req,a)[:2])]
    if not legal:return None, 'reserve_or_quota'
    starts,raw=np.array(legal).T
    keep=req.rules.retention(starts,req.samples,req.due,req.hard)
    ok=keep>1.e-9
    if not ok.any():return None, 'nonpositive_retention'
    return (starts[ok],raw[ok],keep[ok]),'eligible'

class Bidder(Pricing):
    def __init__(self,root,arm,ds,off,hw,detailed=True):
        super().__init__(root,arm,ds,off,root.seed)
        self.memory=Memory(self.dc,CONFIG['memory'])
        self.power=PowerModel(*hw,CONFIG['power'])
        self.weight=.5
        self.forecasts=[]
        self.examples=[]
        self.detailed=detailed
        self.frame=None
        self.book=None
        self.trace={}
        self.mode=POWER.get(arm,'historical')

    def attach_limit(self,book,quarter):
        a=Account(book.capacity,book.width,book.quota_active)
        a.plan=book.plan
        a.sold={k:h for k,h in book.sold.items() if k>=int(quarter/4/book.width)}
        self.book=a

    def register(self,v,r):
        if self.frame is not None or v.dc!=self.dc:raise RuntimeError('stale invitation')
        self.frame=(v,r)
        if self.method not in CONTROL:
            return super().register(v,r)
        row=dict(job_id=r.id,dc=self.dc,time=v.now,due=r.due,hard=r.hard,
                 late_per_hour=r.rules.late_per_hour,termination=r.rules.termination,
                 n_slots=0,n_samples=len(r.samples),seen=len(self.memory.events))
        self.assessments.append(row)
        options,row['reason']=public_plan(v,r,self.book,self.c)
        if options is None:return False
        starts,raw,keep=options
        self.options=options
        row['n_slots']=len(starts)
        forecast=self.power.predict(v,self.memory.awards,starts,r.est,r.gpu,self.mode)
        self.fc=forecast
        self.bias,self.samples=residual(self.memory.settled) if self.method in LEDGER else (0.,0)
        # The V7 candidate cost already contains a resource opportunity surcharge.
        # Replace its electrical component exactly once, leaving that surcharge in place.
        self.opp=raw-forecast['hist_cost']
        if self.opp.min() < -1e-7:raise ValueError('negative reservation component')
        self.cost=forecast['cost']+self.opp+self.bias*r.hours
        ratio=self.cost/(keep*r.hours)
        j=int(np.argmin(ratio))
        row.update(start=float(starts[j]),forecast_cost=float(self.cost[j]),retention=float(keep[j]),
                   break_even=float(ratio[j]),bias=self.bias,n_receipts=self.samples,
                   willingness=GRID[-1],history=len(self.memory.events))
        # This invitation contains no names yet. All prices have positive prior
        # acceptance probability. No pooling of agents' private slot information.
        if ratio[j]>=GRID[-1]:
            row['reason']='no_positive_action'
            return False
        row['reason']='submitted_to_screen'
        self.risk_pending[r.id]=row
        self.provisional[r.id]=(row['start'],row['forecast_cost'],'firm')
        return True

    def decide(self,state,u):
        if self.method in CONTROL:return self.index,{}
        if self.method in ('low','high','up','down'):
            late=self.frame[0].now>=CONFIG['switch_at']
            high={'low':False,'high':True,'up':late,'down':not late}[self.method]
            return GRID.index(.6 if high else .3),{}
        return super().decide(state,u)

    def _alternative(self,v,r,p,k,t,values,margin,indices):
        """One-decision comparison under identical queues, roster and public history."""
        starts,raw,keep=self.options
        alt=self.power.predict(v,(),starts,r.est,r.gpu,'no_commit')
        cost=alt['cost']+self.opp+self.bias*r.hours
        a,b,val,_,_=choose(starts,keep,cost,r.hours,p)
        would_pass=bool(val[a]<=0)
        forgone=0. if would_pass else p[a]*(r.hours*PRICES[a]*keep[b]-self.cost[b])
        delta=values[k]-forgone
        if delta< -1e-8:raise ArithmeticError('one-step objective')
        return dict(blind_pass=would_pass,blind_price=None if would_pass else float(PRICES[a]),
              blind_start=None if would_pass else float(starts[b]),power_gain=float(delta),
              existing_bill_effect=float(self.fc['cost'][t]-self.fc['direct'][t]),
              rival_mwh=float(self.fc['rival'].sum()*.25),
              repriced_cost=float(self.fc['cost'][t]-alt['cost'][t]),
              signal_mad=float(abs(self.fc['prices'][:,self.dc]-alt['prices'][:,self.dc]).mean()))

    def quote(self,v,r,registered):
        if self.method not in CONTROL:
            bid=super().quote(v,r,registered)
            d=self.decisions[-1]
            self.memory.record(r.id,v.now,bid.unit,bid.start,d['forecast_cost'],d['expected_margin'],r.hours)
            return bid
        p,fast,slow,count=estimate(self.memory.events,self.dc,v.now,r,registered,self.method,self.weight)
        starts,raw,keep=self.options
        k,t,values,margin,indices=choose(starts,keep,self.cost,r.hours,p)
        if values[k]<=0:raise ValueError('registered with no positive choice')
        self.index=k
        start=float(starts[t])
        row=self.risk_pending[r.id]
        row.update(start=start,forecast_cost=float(self.cost[t]),retention=float(keep[t]),
                   break_even=float(self.cost[t]/(keep[t]*r.hours)))
        self.provisional[r.id]=(start,float(self.cost[t]),'firm')
        extras={}
        if self.method=='joint':
            extras=self._alternative(v,r,p,k,t,values,margin,indices)
        bid=super().quote(v,r,registered)
        d=self.decisions[-1]
        d.update(mode=self.mode,market_seen=len(self.memory.events),prior_feedback=len(self.memory.settled),
                 latest_meter=self.power.history[-1][0],quarter=v.quarter,
                 unsettled=len(self.memory.pending),fast_weight=self.weight,fast_p=fast[k],slow_p=slow[k],
                 win_p=p[k],est_value=values[k],evidence=count,adjustment=self.bias*r.hours,won_sample=self.samples,
                 forecast_energy=self.fc['direct'][t],forecast_bill=self.fc['cost'][t],
                 reservation_surcharge=self.opp[t],**extras)
        if self.detailed:
            d.update(price_prob=pack(numeric(p)),value_curve=pack(numeric(values)),
                     start_by_price=pack(numeric(starts[indices])))
        if self.method=='joint' and self.detailed:
            chosen=self.power.chosen(v,self.fc,start,r.est,r.gpu)
            self.forecasts.append(dict(job_id=r.id,dc=self.dc,time=v.now,q=v.quarter,
                before=self.fc['prices'][:,self.dc].tolist(),after=chosen[:,self.dc].tolist(),
                base=self.fc['base'].tolist(),opponent_mw=self.fc['rival'].sum(axis=1).tolist()))
            if (len(self.decisions)-1)%CONFIG['snapshot_every']==0:
                self.examples.append(pack(dict(round=len(self.memory.events)+1,dc=self.dc,
                    invitation=dict(id=r.id,model=r.model,est=r.est,hours=r.hours,due=r.due,hard=r.hard),
                    now=v.now,history=self.memory.snapshot(v.now,r,registered),roster=registered,
                    history_price=[dict(q=q,base=b,nodes=pr) for q,b,pr in self.power.history],
                    own=dict(free=v.free_gpu,capacity=v.capacity,slots=[(s.start,s.end,s.gpu) for s in v.slots]),
                    forecast={a:self.fc[a] for a in ['prices','base','mw','rival']},
                    price_after_award=chosen,price_menu=PRICES,probability=p,
                    starts=starts,estimated_bill=self.fc['cost'],direct=self.fc['direct'],
                    retention=keep,eligible_start_by_price=starts[indices],values=values,
                    bid=bid.unit,start=bid.start)))
        self.memory.record(r.id,v.now,bid.unit,bid.start,d['forecast_energy'],d['expected_margin'],r.hours)
        self.trace[r.id]=d
        return bid

    def notice(self,outcome,own):
        v,r=self.frame
        self.memory.announce(r,outcome)
        if own is not None and self.method in CONTROL:
            d=self.trace.pop(r.id)
            won=outcome.winner==self.dc
            if self.method in ADAPT and len(outcome.registered)>1:
                self.weight=posterior(self.weight,d['fast_p'],d['slow_p'],won)
            d.update(weight_after=self.weight,observed_win=won)
        super().notice(outcome,own)
        self.frame=self.book=self.options=self.fc=None

    def receive(self,jid,settled,now,won,payment,credit,energy):
        self.memory.receive(jid,settled,now,won,payment,credit,energy)
        return super().receive(jid,settled,now,won,payment,credit,energy)
