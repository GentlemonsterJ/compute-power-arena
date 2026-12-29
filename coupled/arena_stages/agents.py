"""Per-center plug-in. Receives only immutable own views, public invitations and notifications."""
from dataclasses import replace
from collections import deque
import numpy as np
from planning import options,candidates,ask_cost,fees,Slot,EPS,forecasts,overlap
from power import Power
from market import Bid,eligible_costs
from beliefs import Statistical,predict_outcome,update,optimize,validate


class Agent:
    methods={"cost","markup","ewa","no_opponent","fixed","history","adaptive","no_cf","local"}
    def __init__(self,dc,policy,mode,rules,seed,predictor=None):
        if policy not in self.methods:raise ValueError(policy)
        self.dc=dc
        self.kind=policy
        self.c=rules
        self.grid=Power(mode)
        self.predictor=predictor or Statistical(policy=="fixed",policy=="no_opponent")
        self.weights=np.array(rules["belief_prior"],float)
        self.events={}
        self.feedback=deque(maxlen=64)
        self.errors=deque(maxlen=64)
        self.success=self.queries=0
        self.rate_total=0.
        self.rng=np.random.default_rng([seed,dc,392])
        self.A=np.full(len(rules["offer_prices"]),float(rules["ewa"]["initial"]))
        self.N=0.
        self.chosen={}
        self.own_bid_history=deque(maxlen=64)

    def outsource(self,v,j):
        assert self.dc==v.dc==j.owner
        opts=options(v,j,self.c,self.grid)
        local=min(opts,key=lambda s:(round(s.cost,10),s.start),default=None)
        immediate=next((x.cost for x in opts if x.start<=v.now+EPS),None)
        later=min((x.cost for x in opts if x.start>v.now+EPS),default=None)
        # A missed deadline is an explicit fallback state, never free infinite capacity.
        fallback=local.cost if local else j.termination
        c=self.c; b=c["prior_trials"]
        opened=c.get("open",False)
        if opened and local is None:
            # Allow bounded waiting beyond the normal decision horizon, without displacing a reservation.
            future=options(v,j,dict(c,budget_hours=max(24.,j.hard-v.now)),self.grid)
            fallback=min([j.termination]+[o.cost for o in future])
        elif opened and local.finish>j.due:
            fallback=min(j.termination,local.cost)
        p=(b*c["prior_success"]+self.success)/(b+self.queries)
        rate=(b*c["prior_price"]+self.rate_total)/(b+self.success)
        trans=np.mean([fees(j,k,c) for k in range(4) if k!=self.dc])
        deal=rate*getattr(j,"contract",j.est)*j.gpu+trans+c["delivery_hazard"]*j.termination
        total=ask_cost(fallback,c["auction_cost"],p,deal)
        ask=(opened or local is not None) and j.mobile and self.kind!="local" and total<fallback
        return local, bool(ask),dict(now=immediate,later=later,fallback=fallback,p_success=p,
               expected_price=rate,expected_deal=deal,ask_expected=float(total),reservation=local.start if local else None)

    def accept(self,job,bids,fallback):
        from planning import penalty
        assert job.owner==self.dc
        return eligible_costs(bids,fallback,lambda b:fees(job,b.bidder,self.c)+penalty(job,b.finish))

    def participation(self,v,r):
        assert v.dc==self.dc!=r.owner
        if self.kind=="local":return ()
        opts=candidates(options(v,r,self.c,self.grid,remote=True),self.c)
        # Estimate participation/competition from historical invitations only.
        other=[p for p in v.public_history if p.owner!=self.dc]
        rivals=sum(len(set(p.names)-{self.dc}) for p in other)/(len(other) or 1)
        historical=[p.price for p in other if p.price is not None]
        b=self.c["prior_trials"]
        reference=(b*self.c["prior_price"]+sum(historical))/(b+len(historical))
        willingness=min(max(self.c["offer_prices"]),reference*(1+1/(1+rivals)))
        if not opts or min(o.cost for o in opts)>=willingness*r.hours*(1-self.c["delivery_hazard"]):return ()
        return tuple(opts)

    def bid(self,v,r,names,opts):
        assert v.dc==self.dc and self.dc in names
        c=self.c; k=self.kind; best=min(opts,key=lambda o:o.cost)
        prices=np.array(c["offer_prices"])
        report={"predictor":None,"weights":self.weights.tolist(),"base_cost":best.cost,
                "candidates":[],"joint":[]}
        if k in ("markup","cost","ewa"):
            if k=="ewa":
                p=np.exp(c["ewa"]["lambda"]*(self.A-self.A.max()))
                n=int(self.rng.choice(len(p),p=p/p.sum()))
                self.chosen[r.id]=n
                price=float(prices[n])
                report.update(probabilities=(p/p.sum()).tolist(),attraction=self.A.tolist())
            else:
                price=max(0.,best.cost/r.hours)*(1+c["markup"] if k=="markup" else 1)
            return Bid(self.dc,price,best.start,best.finish,r.gpu,r.hours),report
        worlds=self.predictor.scenarios(v,r,names,c)
        w=self.weights.copy()
        report["predictor"]=self.predictor.name
        if k=="no_cf":
            validate(worlds,w,names,v,r,c)
            opp=[(min(b.price for b in z.offers),z.probability*w[z.model]) for z in worlds if z.offers]
            mass=sum(p for _,p in opp)
            avg=sum(y*p for y,p in opp)/mass if mass>0 else c["prior_price"]
            price=max((float(p) for p in prices if p<avg), default=float(prices[0]))
            a=Bid(self.dc,price,best.start,best.finish,r.gpu,r.hours) if price*r.hours>best.cost else None
        else:
            menu,index,values,prob,profits,mass=optimize(v,r,names,opts,worlds,w,c,self.grid)
            a=menu[index]
            report["candidates"]=[dict(price=b.price if b else None,start=b.start if b else None,
                    gain=float(y),p_win=float(q)) for b,y,q in zip(menu,values,prob)]
            report["index"]=index
            report["chosen_gain"]=float(values[index])
            report["pass_bill"]=float(-mass@profits[:,0])
            report["prior_index"]=int(np.argmax([sum((profits[i,j]-profits[i,0])*z.probability*
                                    c['belief_prior'][z.model] for i,z in enumerate(worlds)) for j in range(len(menu))]))
        report["joint"]=[dict(model=z.model,prob=z.probability*w[z.model],reserve=z.reserve,
                load_factor=z.demand_multiplier,bids=[[b.bidder,b.price,b.start] for b in z.offers]) for z in worlds]
        ev=predict_outcome(worlds,w,a,c,r)
        self.events[r.id]=(ev,r)
        report["p_sale"]=sum(w[i]*prob for i,prob,b in ev if b is not None)
        return a,report

    def observe(self,notice,own_bid,won):
        if self.dc==notice.owner:
            # Owner has own contractual terms even if not publicly disclosed.
            self.queries+=1
            if own_bid is not None:
                self.success+=1
                self.rate_total+=own_bid.price
        else:
            if self.dc in notice.names or own_bid is not None:
                self.own_bid_history.append((notice.time,notice.id,own_bid,won))
            if own_bid is not None and self.kind=="ewa" and not won:self.reward(notice.id,0.)
        ev=self.events.pop(notice.id,None)
        if ev is None:return {}
        prior=self.weights.copy()
        # Use the announcement and our own award status, never another agent's rejected bid.
        ev,req=ev
        post,lk=update(prior,ev,notice,req,self.dc,won)
        if self.kind in {"adaptive","no_cf"}:self.weights=post
        self.errors.append((notice.id,float(lk@prior)))
        return dict(likelihood=lk.tolist(),predictive_mass=float(lk@prior),posterior=self.weights.tolist())

    def reward(self,jid,value):
        if jid not in self.chosen:return
        i=self.chosen.pop(jid)
        p=self.c["ewa"]
        old=self.N;self.N=p["rho"]*old+1
        self.A*=p["phi"]*old
        self.A[i]+=value
        self.A/=self.N

    def reschedule(self,v):
        """One private Gauss-Seidel sweep over waiting local contracts.
        Hold existing agreements and running jobs fixed. Move only on a strict improvement."""
        tasks={j.id:j for j in v.contracts}
        current={s.id:s for s in v.slots}
        changes=[]
        for old in sorted(v.slots,key=lambda x:x.start):
            if old.running or old.firm:continue
            j=tasks[old.id]
            sub=replace(v,slots=tuple(s for s in current.values() if s.id!=old.id))
            opts=options(sub,j,self.c,self.grid)
            if not opts:continue
            best=min(opts,key=lambda x:x.cost)
            before=next((o for o in opts if abs(o.start-old.start)<EPS),None)
            if before is None:
                # Never reschedule solely because a non-grid-aligned old slot was not sampled.
                from planning import feasible,calendar
                if np.isfinite(old.start) and old.start>=v.now and feasible(old.start,getattr(j,"reserve",j.est),calendar(sub.slots,v.capacity,j.gpu)):
                    continue
            if before is None or best.cost<before.cost-1e-8:
                if abs(best.start-old.start)<=EPS:continue
                current[j.id]=Slot(j.id,j.gpu,best.start,best.start+getattr(j,"reserve",j.est),False,False,best.start)
                changes.append((j.id,best.start,before.cost-best.cost if before else None))
        return changes
