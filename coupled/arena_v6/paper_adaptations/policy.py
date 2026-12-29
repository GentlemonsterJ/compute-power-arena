"""Only public invitations are learned. Agents never receive historical labels or the simulator."""
from math import sin,cos,pi
import json
import numpy as np
from arena_v5.protocol import Offer
from arena_v5.policies import menu
from arena_v5.recent.adapter import to_tick
from arena_v6.half_pricing.terms import Site, public_config, CONFIG
from pathlib import Path
S = len(json.loads(Path(__file__).with_name("config.json").read_text())["selection"])
FEATURES, PASS = 6, S-1

GRID = tuple(CONFIG['public_grid_ratios'])
DIM = 18+12

def features(v,r,row,roster=None):
    # Public tape contains past outcomes only. No bid from this invitation is in it.
    prior = v.notices
    n = len(prior)
    angle = (v.now%24)*pi/12
    x = [r.est/24,r.reserve/24,r.hours/24,r.cpu/v.cpu_capacity,
         (r.due-v.now)/48,(r.hard-v.now)/72,r.rules.late_per_hour,r.rules.termination,
         v.free_gpu/v.capacity,v.free_cpu/v.cpu_capacity,v.recent_demand/(24*v.capacity),
         v.prices[0]/200,v.beta*1000,sin(angle),cos(angle),row['break_even'],row['retention'],
         -1 if roster is None else len(roster)/4]
    for dc in range(4):
        if dc==v.dc: continue
        prints = [m.price for m in prior if m.winner==dc and m.price is not None]
        x.extend([sum(dc in m.registered for m in prior)/max(1,n),
                  sum(m.winner==dc for m in prior)/max(1,n),
                  sum(prints)/len(prints) if prints else 1.,
                  -1 if roster is None else float(dc in roster)])
    z = np.asarray(x,dtype=np.float32)
    if z.shape!=(DIM,) or not np.isfinite(z).all(): raise ValueError('invalid observation')
    return z.clip(-10,10)

def network(kind,seed):
    if kind=='mahrl':
        from .mahrl import Hierarchy
        return Hierarchy(DIM,seed)
    from .opponent import Opponent
    return Opponent(kind,DIM,len(GRID),seed)

def alternatives(v,r,row,c):
    options = np.zeros((S,FEATURES),np.float32)
    mask = np.zeros(S,bool)
    mask[PASS] = True
    options[PASS,-1] = 1
    slots = menu(v,r,dict(c,risk_mode='off'),remote=True,booking='firm')
    starts,base = map(np.asarray,zip(*slots))
    retain = r.rules.retention(starts,r.samples,r.due,r.hard)
    ok = np.flatnonzero((retain>1e-9)&(base<row['willingness']*r.hours*retain))
    first = int(np.argmin(abs(starts-row['start'])))
    assert first in ok
    choices = {}
    for k,ix in enumerate((first,ok[0],ok[-1])):
        t = float(starts[ix])
        if any(abs(t-a['start'])<1e-8 for a in choices.values()):continue
        cost = float(base[ix]/retain[ix])
        choices[k] = dict(start=t,forecast_cost=float(base[ix]),retention=float(retain[ix]),
                          break_even=cost/r.hours)
        busy = sum(s.gpu for s in v.slots if s.start<=t<s.end)
        mask[k] = True
        options[k] = [(t-v.now)/24,(r.due-t-r.est)/48,cost/r.hours,retain[ix],busy/v.capacity,0]
    return choices,options,mask

class LearnedSeller(Site):
    def __init__(self, root, policy, kind, train):
        c,s = public_config(root.c,root.settings)
        super().__init__(root.dc,kind,c,root.seed,s,retail_channel=True)
        self.net,self.training = policy,train
        self.memory = {}

    def register(self,v,r):
        if not super().register(v,r):return False
        if self.method!='mahrl':return True
        row = self.risk_pending[r.id]
        choices,opts,mask = alternatives(v,r,row,self.c)
        obs = features(v,r,row)
        action,logp,probs = self.net.select(obs,opts,mask,self.training)
        self.memory[r.id] = dict(obs=obs,options=opts,mask=mask,action=action,logp=logp)
        row.update(resource_action=action,resource_prob=json.dumps(probs),resource_mask=json.dumps(mask.tolist()))
        if action==PASS:
            self.decline(r)
            row['reason']='policy_pass'
            return False
        row.update(choices[action])
        self.provisional[r.id] = (row['start'],row['break_even']*r.hours,'firm')
        return True

    def quote(self,v,r,registered):
        assert self.dc in registered and r.id not in self.pending
        start,cost,booking = self.provisional.pop(r.id)
        row = self.risk_pending.pop(r.id)
        obs = features(v,r,row,registered)
        aux = {}
        if self.method=='mahrl':
            rec = self.memory[r.id]
            action = rec['action']
            level = self.net.price(obs,rec['options'],action,self.training)
            rec.update(continuous=level,priced_obs=obs)
            raw = GRID[0]+level*(GRID[-1]-GRID[0])
            unit = min(GRID[-1],to_tick(raw,self.c['tick_aud_per_gpu_h']))
            aux['continuous'] = level
        else:
            mask = np.ones(len(GRID),dtype=bool)
            action,aux = self.net.choose(obs,mask,self.training)
            raw = unit = GRID[action]
            self.memory[r.id] = dict(obs=obs,mask=mask,action=action,aux=aux)
        row.update(reason='quoted',unit_price=unit)
        self.pending[r.id] = (action,v.now)
        self.decisions.append(dict(job_id=r.id,dc=self.dc,method=self.method,owner=r.owner,time=v.now,
            roster=json.dumps(registered),n_registered=len(registered),booking=booking,start=start,
            capacity=v.capacity,busy=sum(s.gpu for s in v.slots if s.start<=start<s.end),
            est=r.est,hours=r.hours,cost_aud=cost,unit_cost=cost/r.hours,
            decision_no=len(self.decisions)+1,updates=len(self.feedback),unit_price=unit,
            raw_price=raw,action=action,forecast_cost=row['forecast_cost'],retention=row['retention'],
            expected_margin=unit*r.hours*row['retention']-row['forecast_cost'],
            expected_fine=(1-row['retention'])*r.hours*unit,late_per_hour=r.rules.late_per_hour,
            termination=r.rules.termination,observation=json.dumps(obs.tolist()),**aux))
        return Offer(unit,start,booking)

    def finish(self):
        if self.pending or self.risk_pending or self.provisional:
            raise RuntimeError('unresolved quote')
        pay = {p['job_id']:p['reward'] for p in self.feedback}
        assert len(pay)==len(self.feedback)==len(self.decisions)
        rows = []
        for jid,t in self.memory.items():
            assert (jid in pay)==(self.method!='mahrl' or 'continuous' in t)
            rows.append(dict(t,reward=pay.get(jid,0.)))
        if not self.training: return {}
        if self.method=='mahrl':return self.net.learn(rows)
        pairs = []
        for i,t in enumerate(rows):
            done = i+1==len(rows)
            nxt = rows[i if done else i+1]
            pairs.append((t['obs'],t['mask'],t['action'],t['aux'],t['reward'],nxt['obs'],nxt['mask'],done))
        return self.net.learn(pairs)
