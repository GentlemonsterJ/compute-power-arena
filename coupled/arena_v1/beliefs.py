"""Finite joint forecast and pure counterfactual branch evaluation, no market RNG."""
from dataclasses import dataclass
from itertools import product
from numbers import Integral
from typing import Protocol
import numpy as np
from market import Bid,eligible_costs,bayes,expected_values
from planning import forecasts,fees,overlap,transit,EPS,RULES


@dataclass(frozen=True,slots=True)
class World:
    model:int
    probability:float   # conditional on this model
    offers:tuple         # rivals only, with absent rivals withdrawn
    reserve:float        # predicted owner threshold, AUD
    demand_multiplier:float


class Predictor(Protocol):
    name:str
    def scenarios(self,view,request,participants,rules)->tuple[World,...]: ...


class StructuredPredictor:
    """Future model adapter. Caller supplies a function of filtered inputs, not an engine."""
    name="external_structured"
    def __init__(self,generate):
        self.generate=generate
    def scenarios(self,view,request,participants,rules):
        return tuple(self.generate(view,request,participants))


class Statistical:
    name="history_joint"
    def __init__(self,frozen=False,ignore=False):
        self.frozen=frozen
        self.ignore=ignore
        self.name="no_opponents" if ignore else ("fixed_joint" if frozen else "history_joint")

    def scenarios(self,v,r,participants,c):
        others=[] if self.ignore else [k for k in participants if k!=v.dc]
        prices=c["offer_prices"]
        lead,ret=transit(r,c)
        earliest=max(v.now,r.earliest+lead)
        latest=max(earliest,r.due-r.est-ret)
        alternatives=[]
        for k in others:
            sample=[] if self.frozen else [p.price for p in v.public_history if p.winner==k and p.price is not None]
            center=(c["prior_price"]*c["prior_trials"]+sum(sample))/(c["prior_trials"]+len(sample))
            base=int(np.argmin(abs(np.array(prices)-center)))
            alternatives.append((None,
                Bid(k,prices[max(0,base-1)],earliest,earliest+r.est+ret,r.gpu,r.hours),
                Bid(k,prices[min(len(prices)-1,base+1)],latest,latest+r.est+ret,r.gpu,r.hours)))
        worlds=[]
        for model,q in enumerate(c["model_cheap_prob"]):
            u=c["withdraw"]
            ps=(u,(1-u)*q,(1-u)*(1-q))
            for choices in product(range(3),repeat=len(others)):
                mass=float(np.prod([ps[x] for x in choices]))
                bids=tuple(a[x] for a,x in zip(alternatives,choices) if x)
                high=c["high_reserve_prob"]
                for price,prob in zip(c["accept_ceiling"],(1-high,high)):
                    worlds.append(World(model,mass*prob,bids,price*r.hours,0.9+0.2*model))
        return tuple(worlds)


def validate(worlds,prior,names,v,r,c=RULES):
    """Reject infeasible external model output using only public request terms."""
    p=np.asarray(prior,dtype=float)
    if (p.ndim!=1 or not np.isfinite(p).all() or (p<0).any() or
            not np.isclose(p.sum(),1.,rtol=0.,atol=1e-9)):
        raise ValueError("Invalid model prior")
    if v.dc not in names or r.owner in names or len(set(names))!=len(names):
        raise ValueError("Invalid registration list")
    lead,ret=transit(r,c)
    mass=np.zeros(len(prior))
    for z in worlds:
        if (not isinstance(z.model,Integral) or not 0<=z.model<len(mass) or
                not np.isfinite([z.reserve,z.demand_multiplier,z.probability]).all()):
            raise ValueError("Bad scenario")
        if z.probability<0 or z.demand_multiplier<0: raise ValueError("Negative scenario mass/load")
        seen=set()
        for b in z.offers:
            if b.bidder not in names or b.bidder==v.dc or b.bidder in seen or b.hours!=r.hours or b.gpu!=r.gpu:
                raise ValueError("Invalid predicted bidder or quantity")
            if (b.start<max(v.now,r.earliest+lead)-EPS or abs(b.finish-b.start-r.est-ret)>EPS
                    or b.finish>min(r.due,r.hard)+EPS):
                raise ValueError("Infeasible predicted execution window")
            seen.add(b.bidder)
        mass[z.model]+=z.probability
    if not np.allclose(mass,1.,atol=1e-9,rtol=0.):raise ValueError("Scenario distributions must sum to one per model")


def support(z,a,c,r):
    pool=z.offers+((a,) if a is not None else ())
    best=eligible_costs(pool,z.reserve,lambda b:fees(r,b.bidder,c))
    return best or (None,)


def predict_outcome(worlds,prior,action,c,r):
    """Conditional events from pre-seal beliefs; actual rival envelopes never enter."""
    return [(z.model,z.probability/len(tied),b) for z in worlds
            for tied in [support(z,action,c,r)] for b in tied]


def update(prior,events,notice,r,own_id=None,won=None):
    """Marginalize hidden bids. Even when winner is redacted, a bidder knows its own result."""
    lk=np.zeros(len(prior))
    midpoint=(r.earliest+r.due-r.est)/2
    for model,prob,b in events:
        if notice.sold!=(b is not None):continue
        if own_id is not None and won is not None and (b is not None and b.bidder==own_id)!=won:continue
        if b is not None:
            if notice.winner is not None and b.bidder!=notice.winner:continue
            if notice.price is not None and abs(notice.price-b.price)>1e-9:continue
            if notice.start is not None and (notice.start<=midpoint)!=(b.start<=midpoint):continue
        lk[model]+=prob
    return bayes(prior,lk),lk


def optimize(v,r,names,opts,worlds,prior,c,grid):
    """Enumerate every candidate and Pass. For a given projected schedule, reuse its OPF
    for all price points. Unaffected customer profit cancels in the matched differences."""
    validate(worlds,prior,names,v,r,c)
    actions=[None]+[Bid(v.dc,p,o.start,o.finish,r.gpu,r.hours) for o in opts for p in c['offer_prices']]
    opp={o.start:o.opportunity for o in opts}
    h,d,rrp,x=forecasts(v,c,max(25,int(np.ceil(r.due))-int(v.now)+1))
    keys={};loads=[]
    for z in worlds:
        for b in (None,)+z.offers+tuple(actions[1:]):
            k,t=(r.owner,r.earliest) if b is None else (b.bidder,b.start)
            key=(z.demand_multiplier,k,t)
            if key in keys:continue
            loads.append(x.copy())
            y=loads[-1]
            y[:,[j for j in range(4) if j!=v.dc]]*=z.demand_multiplier
            beta=v.beta if k==v.dc else c['forecast_increment_mw'][r.gpu_type]
            y[:,k]+=beta*r.gpu*overlap(t,t+r.est,h)
            keys[key]=len(loads)-1
    y=np.array(loads)
    pr=grid.prices(y,d,rrp)
    bills=(y[:,:,v.dc]*pr[:,:,v.dc]).sum(1)
    values=np.zeros((len(worlds),len(actions)))
    wins=np.zeros_like(values)
    wt=np.array([prior[z.model]*z.probability for z in worlds])
    for i,z in enumerate(worlds):
        for j,a in enumerate(actions):
            ties=support(z,a,c,r)
            for b in ties:
                k,t=(r.owner,r.earliest) if b is None else (b.bidder,b.start)
                value=-bills[keys[z.demand_multiplier,k,t]]
                if k==v.dc:
                    wins[i,j]+=1/len(ties)
                    value+=b.payment*(1-c["delivery_hazard"])-opp[t]
                values[i,j]+=value/len(ties)
    gain=expected_values(wt,values)
    p=wt@wins
    best=int(np.argmax(gain))
    if gain[best]<=1e-10:best=0
    return actions,best,gain,p,values,wt
