"""V8.2. The policy receives the V7 personal view and public announcements only."""
import json
from functools import partial
import numpy as np
from arena_v5.protocol import Offer
from arena_v5.recent.adapter import draw_for
from arena_v7.pricing import Pricing,view,encode
from arena_v8.agent import Bidder as V8, public_plan
from arena_v8.demand import residual,posterior
from arena_v8.power import _paint, DT
from .prices import CFG,Prices,estimate,optimize
from .opportunity import opportunity

def other_bill(power,fc,events,v,r,registered):
    """Price effect on own existing business if one rival takes this job instead."""
    effects=[];weights=[];lags=[]
    for i in registered:
        if i==v.dc:continue
        past=[e for e in events[-CFG['memory_rounds']:] if e['winner']==i and e['start'] is not None]
        fractions=[(e['start']-e['now'])/(e['due']-e['est']-e['now']) for e in past[-CFG['opponent_start_max_records']:]
                   if e['due']-e['est']-e['now']>1e-8]
        fraction=float(np.clip(np.median(fractions),0.,1.)) if fractions else CFG['opponent_start_prior_fraction']
        start=r.earliest+fraction*max(r.due-r.est-r.earliest,0.)
        next_mw=fc['mw'].copy()
        _paint(next_mw[:,i],4*start-v.quarter,4*(start+r.est)-v.quarter,power.beta[i]*r.gpu)
        np.minimum(next_mw[:,i],power.grid.full[i],out=next_mw[:,i])
        after=power.grid._shadow(next_mw)[1][:,v.dc]+fc['base']
        effects.append(float(np.dot(after-fc['prices'][:,v.dc],fc['mw'][:,v.dc])*DT))
        weights.append(1+len(past));lags.append([i,start,effects[-1],weights[-1]])
    return (float(np.average(effects,weights=weights)) if effects else 0.),lags

class Bidder(V8):
    def __init__(self,root,arm,ds,off,hw,detailed=True,*,stage,cents):
        # F and the mixed opponents retain their actual V7 price actor.
        self.stat=arm=='model'
        super().__init__(root,'joint' if self.stat else arm,ds,off,hw,detailed)
        self.stage=stage
        self.space=Prices(cents)
        self.new_cost=stage in ('D','E','F','Ehist','Eno')
        self.mode={'Ehist':'historical','Eno':'no_commit'}.get(stage,'full')
        if not self.stat and cents!=10:raise ValueError('native actors require their original price grid')

    def register(self,v,r):
        if self.frame is not None or v.dc!=self.dc:raise RuntimeError('stale invitation')
        self.frame=(v,r)
        row=dict(job_id=r.id,dc=self.dc,time=v.now,due=r.due,hard=r.hard,
                 late_per_hour=r.rules.late_per_hour,termination=r.rules.termination,
                 n_slots=0,n_samples=len(r.samples),seen=len(self.memory.events))
        self.assessments.append(row)
        options,row['reason']=public_plan(v,r,self.book,self.c)
        if options is None:return False
        self.options=options
        starts,raw,keep=options
        self.fc=self.power.predict(v,self.memory.awards,starts,r.est,r.gpu,self.mode)
        self.bias,self.samples=residual(self.memory.settled)
        self.original=raw-self.fc['hist_cost']
        if self.original.min() < -1e-7:raise ValueError('negative resource cost')
        self.opp=opportunity(v,r,starts,self.original,CFG['opportunity']) if self.new_cost else self.original
        self.cost=self.fc['cost']+self.opp+self.bias*r.hours
        ratio=self.cost/(keep*r.hours)
        j=self.ref=int(np.argmin(ratio))
        row.update(n_slots=len(starts),start=float(starts[j]),forecast_cost=float(self.cost[j]),
                   retention=float(keep[j]),break_even=float(ratio[j]),bias=self.bias,n_receipts=self.samples,
                   willingness=1.5,history=len(self.memory.events))
        if ratio[j]>=1.5:
            row['reason']='no_positive_action'
            return False
        row['reason']='submitted_to_screen'
        self.risk_pending[r.id]=row
        self.provisional[r.id]=(row['start'],row['forecast_cost'],'firm')
        return True

    def quote(self,v,r,registered):
        row=self.risk_pending.pop(r.id)
        self.provisional.pop(r.id)
        starts,_,keep=self.options
        state=view(v,r,row,registered)
        u=draw_for(self.seed,self.dc,r.id)
        prices=self.space.grid
        aux={}
        if self.stat:
            belief='C' if self.stage not in ('A','B') else self.stage
            p,f,s,n,bounds=estimate(self.space,belief,self.memory.events,self.dc,v.now,r,registered,self.weight)
            extra=0.;alt=[]
            if self.stage in ('E','F'):
                extra,alt=other_bill(self.power,self.fc,self.memory.events,v,r,registered)
            k,t,val,margin,slots=optimize(prices,keep,self.cost,r.hours,p,extra)
            if not np.isfinite(val[k]) or val[k]<=0.:raise ArithmeticError('no legal positive action')
            aux.update(win_p=p[k],fast_weight=self.weight,fast_p=f[k],slow_p=s[k],est_value=val[k],
                       evidence=n,bounds=bounds,avoided_bill=extra,alternative=json.dumps(alt),
                       price_prob=np.round(p,8).tobytes(),value_curve=np.round(val,8).tobytes())
        else:
            k,aux=Pricing.decide(self,state,u)
            t=int(np.argmax(keep*(prices[k]*r.hours)-self.cost))
        unit=float(prices[k]);start=float(starts[t]);cost=float(self.cost[t])
        row.update(reason='quoted',unit_price=unit,start=start,forecast_cost=cost,retention=keep[t],break_even=cost/(keep[t]*r.hours))
        self.pending[r.id]=(int(k),v.now)
        raw=aux.pop('raw_price',aux.get('actor_price',unit))
        d=dict(job_id=r.id,dc=self.dc,method=self.method if not self.stat else self.stage,owner=r.owner,time=v.now,
            roster=json.dumps(registered),n_registered=len(registered),booking='firm',start=start,
            capacity=v.capacity,busy=sum(s.gpu for s in v.slots if s.start<=start<s.end),
            est=r.est,hours=r.hours,cost_aud=cost,unit_cost=cost/r.hours,draw=u,
            decision_no=len(self.decisions)+1,updates=len(self.feedback),unit_price=unit,raw_price=raw,action=int(k),
            forecast_cost=cost,retention=keep[t],expected_margin=unit*r.hours*keep[t]-cost,
            expected_fine=(1-keep[t])*r.hours*unit,late_per_hour=r.rules.late_per_hour,
            termination=r.rules.termination,observation=encode(state),market_seen=len(self.memory.events),
            latest_meter=self.power.history[-1][0],quarter=v.quarter,ref_start=float(starts[self.ref]),
            forecast_energy=self.fc['direct'][t],forecast_bill=self.fc['cost'][t],
            old_opportunity=self.original[t],opportunity=self.opp[t],bias=self.bias,**aux)
        self.decisions.append(d)
        self.memory.record(r.id,v.now,unit,start,d['forecast_energy'],d['expected_margin'],r.hours)
        self.trace[r.id]=d
        return Offer(unit,start,'firm')

    def notice(self,outcome,own):
        v,r=self.frame
        self.memory.announce(r,outcome)
        if own is not None:
            d=self.trace.pop(r.id)
            won=outcome.winner==self.dc
            if self.stat and len(outcome.registered)>1:
                self.weight=posterior(self.weight,d['fast_p'],d['slow_p'],won)
            d.update(weight_after=self.weight,observed_win=won)
        Pricing.notice(self,outcome,own)
        self.frame=self.book=self.options=self.fc=None
