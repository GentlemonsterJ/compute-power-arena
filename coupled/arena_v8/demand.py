"""A transparent diagnostic price policy. No simulator references or price peeking."""
from pathlib import Path
import json, math
from functools import lru_cache
import numpy as np

CONFIG=json.loads(Path(__file__).with_name('config.json').read_text())
C=CONFIG['market']
PRICES=np.arange(1,16,dtype=float)/10
ACCEPT=np.array([sum(p for cap,p in zip(C['class_prices'],C['class_prior']) if b<=cap) for b in PRICES])
ADAPT={'adaptive','network','joint'}
LEDGER=ADAPT | {'receipts'}
POWER={'network':'no_commit','joint':'full'}
CONTROL={'prior','mean64','sequence','receipts'} | ADAPT

@lru_cache(None)
def prior(n):
    """Minimum of n unknown rival prices, each with uniform grid prior."""
    if n<1:raise ValueError('need rivals')
    tail=np.linspace(1,0,16)**n
    return tail[:-1]-tail[1:]

def chance(pmf,n):
    if not n:return ACCEPT.copy()
    # Rival threshold is the minimum competing offer. Approximate equal prices
    # by one binding rival. Real simultaneous ties still use the platform lottery.
    return ACCEPT*(np.cumsum(pmf[::-1])[::-1]-.5*pmf)

def estimate(events,dc,now,r,roster,mode,fast_weight):
    opponents=set(roster)-{dc}
    n=len(opponents)
    if not n:
        return ACCEPT.copy(), ACCEPT.copy(), ACCEPT.copy(), 0
    base=prior(n)
    p=chance(base,n)
    if mode=='prior':return p,p,p,0
    if mode=='mean64':
        # Legacy compression control: a point mass for each observed rival's
        # mean winning price. The grid is common. Missing prices fall back to prior.
        means=[]
        for k in sorted(opponents):
            vals=[e['price'] for e in events[-64:] if e['winner']==k and e['price'] is not None]
            if vals:means.append(sum(vals)/len(vals))
        if means:
            idx=int(np.argmin(abs(PRICES-min(means))))
            q=chance((base+len(means)*np.eye(15)[idx])/(1+len(means)),n)
            return q,q,q,len(means)
        return p,p,p,0
    fast=base*C['prior_count']
    slow=fast.copy()
    count=0
    for lag,e in enumerate(reversed(events[-C['lookback']:])):
        if e['now']>now:raise ValueError('future announcement')
        if e['price'] is None or len(e['registered'])<2:continue
        old=set(e['registered'])-{dc}
        if not opponents.intersection(old):continue
        who=e['winner']
        if who!=dc and who not in opponents:continue
        k=int(round(e['price']*10))-1
        shared=len(opponents.intersection(old))/len(opponents.union(old))
        same=math.isclose(e['termination'],r.rules.termination,abs_tol=1e-7)
        sim=shared*(1. if same else .5)*min(e['hours'],r.hours)/max(e['hours'],r.hours)
        dt=now-e['now']
        wf=sim*2**(-lag/C['fast_rounds']-dt/C['fast_hours'])
        ws=sim*2**(-lag/C['slow_rounds']-dt/C['slow_hours'])
        if who==dc:
            # Our win only gives a lower bound on other valid offers.
            # Spread weaker evidence over the conditional prior, never fill
            # in unannounced losing bids with the clearing price.
            dist=base[k:]/base[k:].sum()
            fast[k:]+=.5*wf*dist
            slow[k:]+=.5*ws*dist
        else:
            fast[k]+=wf
            slow[k]+=ws
        count+=1
    a,b=chance(fast/fast.sum(),n),chance(slow/slow.sum(),n)
    w=fast_weight if mode in ADAPT else .5
    return w*a+(1-w)*b,a,b,count

def posterior(weight,fast,slow,won):
    """Likelihood of observing one's own win/loss, with bounded influence."""
    eps=C['likelihood_floor']
    def likelihood(p):
        return min(1-eps,max(eps,p if won else 1-p))
    a=weight*likelihood(fast)
    b=(1-weight)*likelihood(slow)
    return min(1-C['weight_floor'],max(C['weight_floor'],a/(a+b)))

def residual(own):
    # Correct only the new job's electricity component. Neither the contractual
    # fine nor the price effect on existing business is counted a second time.
    total=hours=0.
    n=0
    for f in reversed(own):
        if not f['won']:continue
        total+=f['energy']-f['cost']
        hours+=f['hours']
        n+=1
        if n==C['receipt_lookback']:break
    return total/(C['energy_prior_hours']+hours),n

def choose(starts,retention,cost,hours,prob):
    # Keep the best *feasible start for each price*, then decide on a bid.
    # Registration can be declined if every candidate has nonpositive value.
    net=retention[:,None]*(PRICES*hours)-cost[:,None]
    slots=np.argmax(net,axis=0)
    margin=net[slots,np.arange(len(PRICES))]
    values=margin*prob
    k=int(np.argmax(values))
    return k,int(slots[k]),values,margin,slots
