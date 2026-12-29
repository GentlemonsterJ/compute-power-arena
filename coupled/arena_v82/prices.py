"""Public, censored, discrete price histories. No losing values or pending results."""
from functools import lru_cache
import json, math
from pathlib import Path
import numpy as np
from arena_v8 import demand as old
CFG=json.loads(Path(__file__).with_name('settings.json').read_text())
C=old.C

class Prices:
    def __init__(self,cents):
        if cents not in CFG['ticks_cents']:raise ValueError(cents)
        self.cents=cents
        self.grid=np.arange(CFG['min_cents'],CFG['max_cents']+1,cents)/100
        self.anchor=np.arange(0,len(self.grid),10//cents)
        assert np.array_equal(self.grid[self.anchor],old.PRICES)
        self.accept=np.array([sum(m for cap,m in zip(C['class_prices'],C['class_prior']) if b<=cap) for b in self.grid])
        self.mass=np.zeros(len(self.grid))
        self.mass[self.anchor]=1/15
        self.base=np.zeros((4,len(self.grid)))
        for n in range(1,4):self.base[n,self.anchor]=old.prior(n)
    def index(self,price):
        i=(round(price*100)-10)//self.cents
        if not 0<=i<len(self.grid) or abs(self.grid[i]-price)>1.e-9:raise ValueError(price)
        return i

def tail(p):return np.cumsum(p[...,::-1],axis=-1)[...,::-1]

def chance(distributions,exact):
    """P(win | acceptable). Each rival supplies its own price PMF."""
    higher=np.maximum(0.,tail(distributions)-distributions)
    if not exact:
        above=higher.prod(axis=0)
        return .5*(above+(higher+distributions).prod(axis=0))
    poly=[np.ones(distributions.shape[1])]
    for strict,tie in zip(higher,distributions):
        poly=[poly[0]*strict]+[poly[j]*strict+poly[j-1]*tie for j in range(1,len(poly))]+[poly[-1]*tie]
    return sum(v/(j+1) for j,v in enumerate(poly))

def pmf(observed,censored,base):
    """Discrete product-limit distribution. A losing registered rival may tie at the known price."""
    exact=observed+C['prior_count']*base
    risk=tail(exact)+np.maximum(0.,tail(censored)-censored)
    h=np.minimum(1.,exact/risk)
    h[..., -1]=1.
    survival=np.cumprod(1-h,axis=-1)
    return h*np.concatenate([np.ones_like(h[...,:1]),survival[...,:-1]],axis=-1)

def estimate(space,stage,events,dc,now,req,roster,weight):
    opp=sorted(set(roster)-{dc})
    n=len(opp)
    if not n:return space.accept,space.accept,space.accept,0,0
    if stage=='A' and space.cents==10:
        return (*old.estimate(events,dc,now,req,roster,'joint',weight),0)
    seq=events[-C['lookback']:]
    base=space.base[n]
    if stage=='A':
        mass=np.tile(C['prior_count']*base,(2,1))
    else:
        ex=np.zeros((2,n,len(base)))
        cens=np.zeros_like(ex)
    count=bound=0
    os=set(opp)
    for lag,e in enumerate(reversed(seq)):
        if e['now']>now:raise ValueError('unpublished observation')
        if e['price'] is None or len(e['registered'])<2:continue
        rivals=set(e['registered'])-{dc}
        if not os.intersection(rivals):continue
        who=e['winner']
        if stage=='A' and who!=dc and who not in os:continue
        k=space.index(e['price'])
        freq=len(os.intersection(rivals))/len(os.union(rivals))
        sim=freq*(1. if math.isclose(e['termination'],req.rules.termination,abs_tol=1e-7) else .5)
        sim*=min(e['hours'],req.hours)/max(e['hours'],req.hours)
        dt=now-e['now']
        f=sim*2**(-lag/C['fast_rounds']-dt/C['fast_hours'])
        s=sim*2**(-lag/C['slow_rounds']-dt/C['slow_hours'])
        if stage=='A':
            if who==dc:
                dist=base[k:]/base[k:].sum()
                mass[0,k:]+=.5*f*dist;mass[1,k:]+=.5*s*dist
            else:
                mass[0,k]+=f;mass[1,k]+=s
        else:
            for i,rival in enumerate(opp):
                if rival not in rivals:continue
                t=ex if who==rival else cens
                t[0,i,k]+=f;t[1,i,k]+=s
                bound+=who!=rival
        count+=1
    if stage=='A':
        p=mass/mass.sum(axis=1)[:,None]
        fast,slow=space.accept*(tail(p)-.5*p)
    else:
        p=pmf(ex,cens,space.mass)
        fast,slow=[np.minimum(1.,chance(d,stage!='B'))*space.accept for d in p]
    return weight*fast+(1-weight)*slow,fast,slow,count,bound

def optimize(grid,keep,cost,hours,prob,avoided=0.):
    net=keep[:,None]*(grid*hours)-cost[:,None]
    best=net.argmax(axis=0)
    margin=net[best,np.arange(len(grid))]
    value=(margin+avoided)*prob
    k=int(value.argmax())
    return k,int(best[k]),value,margin,best
