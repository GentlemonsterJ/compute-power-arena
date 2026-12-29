"""Read-only observations. No import of simulator state, actual durations or order files."""
from dataclasses import dataclass
from pathlib import Path
import math,json
import numpy as np
from market import Bid

HERE=Path(__file__).resolve().parent
RULES=json.loads((HERE/'rules.json').read_text())
EPS=1e-9

@dataclass(frozen=True,slots=True)
class Request:
    id:str
    owner:int
    gpu_type:str
    gpu:int
    est:float
    hours:float
    earliest:float
    due:float
    hard:float
    input_gb:float
    output_gb:float
    register_until:tuple
    quote_until:tuple
    reserve:float=0.
    constraints:str="whole, non-preemptive, no subcontracting"

def broadcast(j):
    return Request(j.id,j.owner,j.gpu_type,j.gpu,j.est,getattr(j,"contract",j.est)*j.gpu,j.earliest,j.due,j.hard,
                   j.input_gb,j.output_gb,(j.earliest,1),(j.earliest,2),getattr(j,"reserve",j.est))

def fees(r,k,c):
    return (r.input_gb+r.output_gb)*c["transfer_aud_GB"][k]

def transit(r,c,k=None):
    if k is not None and c.get("links"):
        mbps,rtt=c["links"][k]
        c=dict(c,bandwidth_Mbps=mbps,rtt_s=rtt)
    return tuple((gb*8000/c["bandwidth_Mbps"]+c["rtt_s"]/2)/3600 if gb else 0.
                 for gb in (r.input_gb,r.output_gb))

def penalty(j,finished):
    return j.termination if finished>j.hard else max(0.,finished-j.due)*j.penalty_rate

@dataclass(frozen=True,slots=True)
class Slot:
    id:str
    gpu:int
    start:float
    stop:float
    running:bool
    firm:bool
    promise:float

@dataclass(frozen=True,slots=True)
class Notice:
    id:str
    time:float
    owner:int
    names:tuple
    sold:bool
    winner:int|None
    price:float|None
    start:float|None
    gpu:int
    est:float

@dataclass(frozen=True,slots=True)
class View:
    dc:int
    now:float
    bus:int
    capacity:int
    free:int
    gpu_type:str
    idle:float
    beta:float
    used_this_hour:float
    slots:tuple
    contracts:tuple
    ledger:tuple
    grid_history:tuple  # (hour, public demand, public base, four published prices)
    public_history:tuple
    own_feedback:tuple
    own_demand_h:float

@dataclass(frozen=True,slots=True)
class Option:
    start:float
    finish:float
    energy:float
    loss:float
    opportunity:float

    @property
    def cost(self):
        return self.energy+self.loss+self.opportunity


def overlap(start,stop,hours,n=1):
    """Fraction of a dispatch interval occupied. Times in physical hours."""
    return np.maximum(0.,np.minimum(np.asarray(stop)[...,None],hours+1/n)-
                      np.maximum(np.asarray(start)[...,None],hours))*n


def calendar(slots,capacity,gpu):
    """Blocked intervals for a request of gpu cards, exact at sub-hour resolution."""
    if gpu>capacity: return [(-math.inf,math.inf)]
    sweep={}
    for s in slots:
        if s.stop>s.start:
            sweep[s.start]=sweep.get(s.start,0)+s.gpu
            sweep[s.stop]=sweep.get(s.stop,0)-s.gpu
    blocks=[]; count=0
    for t in sorted(sweep):
        old=count;count+=sweep[t]
        if old<=capacity-gpu<count: begin=t
        if old>capacity-gpu>=count: blocks.append((begin,t))
    assert count==0
    return blocks


def feasible(t,duration,blocks):
    return not any(t < b-EPS and t+duration > a+EPS for a,b in blocks)


def starts(v,job,c,remote):
    if job.gpu_type!=v.gpu_type or job.gpu>v.capacity:return []
    lead,ret=transit(job,c,v.dc) if remote else (0.,0.)
    early=max(v.now,job.earliest+lead)
    latest=min(v.now+c['budget_hours'],(job.due if remote else job.hard)-job.est-ret)
    if early>latest:return []
    blocks=calendar(v.slots,v.capacity,job.gpu)
    duration=getattr(job,"reserve",job.est) or job.est
    points={early,latest}
    f=c.get('start_n',1)
    points.update(k/f for k in range(math.ceil(early*f),math.floor(latest*f)+1))
    # Include completions and latest starts before a blocked period / price boundary.
    points.update(k/f-job.est for k in range(math.ceil((early+job.est)*f),math.floor((latest+job.est)*f)+1))
    points.update(b for _,b in blocks)
    points.update(a-duration for a,_ in blocks)
    found=sorted(x for x in points if early<=x<=latest and feasible(x,duration,blocks))
    # Voluntary wait relative to the first feasible start. Preserve forced waits.
    if found and not remote and getattr(job,"flex_h",24.) < 24.:
        end=min(latest,found[0]+job.flex_h)
        if feasible(end,duration,blocks):found.append(end)
        found=sorted(set(x for x in found if x<=end))
    return found


def forecasts(v,c,horizon):
    """Only closed intervals. Extend the latest day's shape when a running estimate crosses 24 h."""
    hist=v.grid_history
    n=c.get('dispatch_n',1)
    # History indices count completed intervals; time values always represent hours.
    t=int(hist[-1][0]+1) if hist else math.floor(v.now*n)
    horizon=horizon*n
    hours=np.arange(t,t+horizon)/n
    rrp=np.full(horizon,c['cold_price'],float)
    demand=np.full(horizon,c['cold_demand'],float)
    lookup={row[0]:row for row in hist}
    for u,h in enumerate(hours):
        lag=t-24*n+(u%(24*n))
        if lag in lookup:
            _,d,p,_=lookup[lag]
            rrp[u]=p; demand[u]=d
    # No private per-site data. Baseline demand remains present even for non-bidders.
    load=np.full((horizon,4),c['forecast_other_mw'][v.gpu_type],float)
    for news in v.public_history:
        if news.winner is not None and news.winner!=v.dc and news.start is not None and news.start+news.est>t/n:
            load[:,news.winner]+=c['forecast_increment_mw'][v.gpu_type]*news.gpu*overlap(
                news.start,news.start+news.est,hours,n)
    own=np.zeros(horizon);own[0]=v.used_this_hour
    if v.slots:
        a,b,q=zip(*[(max(v.now,s.start),s.stop,s.gpu) for s in v.slots])
        own+=np.asarray(q)@overlap(a,b,hours,n)
    load[:,v.dc]=v.idle+v.beta*own.clip(0,v.capacity)
    return hours,demand,rrp,load


def options(v,j,c,grid,remote=False,order_by_price=True):
    """Compare increases in the center's whole bill against its no-job bill."""
    times=starts(v,j,c,remote)
    if not times:return []
    horizon=math.ceil(max(times)+j.est)-math.floor(v.now)+1
    h,d,r,load=forecasts(v,c,horizon)
    x=np.broadcast_to(load,(len(times)+1,*load.shape)).copy()
    a=np.array(times)
    n=c.get('dispatch_n',1)
    extra=overlap(a,a+j.est,h,n)*j.gpu
    x[1:,:,v.dc]+=extra*v.beta
    pr=grid.prices(x,d,r)[:,:,v.dc]
    if not order_by_price:pr[:]=0
    bill=(pr*x[:,:,v.dc]).sum(1)/n
    change=bill[1:]-bill[0]
    out=transit(j,c,v.dc)[1] if remote else 0.
    # Estimate displacement only for optional third-party work. Capacity pressure
    # uses the seller's own recent arrival history, plus its own commitments.
    opp=np.zeros(len(times))
    if remote:
        ratio=(load[:,v.dc]-v.idle)/(v.beta*v.capacity)
        expected=v.own_demand_h/(24*v.capacity)
        opp=c['opportunity_aud_per_hour']*(extra@np.maximum(0.,ratio+expected-1.))/n
    return [Option(t,t+j.est+out,float(de),0. if remote else penalty(j,t+j.est),float(oc))
            for t,de,oc in zip(times,change,opp) if t+j.est+out <= (j.due if remote else j.hard)]


def candidates(opts,c):
    if not opts:return []
    possible={'earliest':opts[0],'latest':opts[-1],'cheapest':min(opts,key=lambda o:o.cost)}
    return list(dict.fromkeys(possible[key] for key in c['offer_times']))


def ask_cost(cost,charge,success,deal):
    return charge+success*deal+(1-success)*cost


def publish(r,registered,bid,c):
    flags=c["disclose"]
    return Notice(r.id,r.register_until[0],r.owner,tuple(registered) if flags["registered"] else (),
                  bid is not None,bid.bidder if bid and flags["winner"] else None,
                  bid.price if bid and flags["price"] else None,
                  bid.start if bid and flags["window"] else None,r.gpu,r.est)
