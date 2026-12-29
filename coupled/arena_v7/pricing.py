"""Uniform retail decision. The actor only receives the immutable numeric state."""
import json, math
import numpy as np
from arena_v5.protocol import Offer
from arena_v5.recent.adapter import draw_for, to_tick
from arena_v5.recent.fp import quote_fp
from arena_v6.half_market.four_fp import quote_four
from arena_v6.half_pricing.terms import Site, public_config, CONFIG
from arena_v6.paper_adaptations.policy import features, GRID
from .llm_client import choose

NETWORKS=('mahrl','mahrl_raw','dron','nfsp')
ARMS=('park','ewa','fp','mahrl','dron','nfsp','llm')
def pack(values):
    out=[float(format(float(z),'.6g')) for z in values]
    if not all(map(math.isfinite,out)):raise ValueError('non-finite input')
    return out

def view(v,r,row,roster):
    start=row['start']
    busy=sum(s.gpu for s in v.slots if s.start<=start<s.end)
    slot=pack([(start-v.now)/24,(r.due-start-r.est)/48,row['break_even'],row['retention'],busy/v.capacity,0])
    return dict(dc=int(v.dc),roster=list(map(int,roster)),obs=pack(features(v,r,row,roster)),slot=slot)

def encode(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False,default=lambda z:z.item())

class Pricing(Site):
    def __init__(self,root,kind,ds,offset,model_seed):
        c,s=public_config(root.c,root.settings)
        super().__init__(root.dc,kind,c,root.seed,s,retail_channel=True)
        assert tuple(GRID)==self.grid and len(GRID)==15
        if kind in NETWORKS:
            from .rl import PricePolicy
        self.actor=PricePolicy(kind,ds,model_seed,self.dc,offset) if kind in NETWORKS else None

    def decide(self,state,u):
        obs,opt=state['obs'],state['slot']
        assert state['dc']==self.dc and self.dc in state['roster'] and len(obs)==30 and len(opt)==6
        if self.method in ('park','park_raw'):
            # D cohort contains exclusively one-GPU jobs. Busy is the occupied fraction.
            raw=opt[2]+CONFIG['park_service_premium_fraction']*(1+self.settings['park']['full_load_uplift']*opt[4])*obs[0]/obs[2]
            idx=min(len(GRID)-1,max(0,math.floor(10*raw+.5)-1))
            return idx,dict(raw_price=raw,floor_hit=raw<GRID[0],cap_hit=raw>GRID[-1])
        if self.method=='ewa':
            return int(self.learning.choose(u)),self.ewa_state()
        if self.method=='fp':
            f=quote_four if len(state['roster'])==4 else quote_fp
            price,aux=f(dc=self.dc,registered=tuple(state['roster']),cost=opt[2],ref=self.c['prior_price'],draw=u,**self.settings['fp'])
            assert abs(GRID[aux['fp_action']]-price)<1.e-8
            return aux['fp_action'],aux
        if self.actor is not None:
            return self.actor.choose(obs,opt)
        if self.method!='llm':raise ValueError(self.method)
        ans=choose('public_price',state,list(GRID))
        return ans['index'],dict(llm_response=encode(ans))

    def quote(self,v,r,registered):
        assert r.owner==-1 and self.dc==v.dc and r.id not in self.pending and r.gpu==1
        row=self.risk_pending.pop(r.id)
        start,cost,booking=self.provisional.pop(r.id)
        assert row['start']==start and booking=='firm'
        state=view(v,r,row,registered)
        u=draw_for(self.seed,self.dc,r.id)
        index,aux=self.decide(state,u)
        if not 0<=index<len(GRID):raise ValueError(index)
        unit=GRID[index]
        raw=aux.pop('raw_price',aux.get('actor_price',unit))
        if self.method=='park_raw':
            unit=to_tick(raw,self.c['tick_aud_per_gpu_h'])
        row.update(reason='quoted',unit_price=unit)
        self.pending[r.id]=(index,v.now)
        self.decisions.append(dict(job_id=r.id,dc=self.dc,method=self.method,owner=r.owner,time=v.now,
            roster=json.dumps(registered),n_registered=len(registered),booking=booking,start=start,
            capacity=v.capacity,busy=sum(s.gpu for s in v.slots if s.start<=start<s.end),
            est=r.est,hours=r.hours,cost_aud=cost,unit_cost=cost/r.hours,draw=u,
            decision_no=len(self.decisions)+1,updates=len(self.feedback),unit_price=unit,
            raw_price=raw,action=index,forecast_cost=row['forecast_cost'],retention=row['retention'],
            expected_margin=unit*r.hours*row['retention']-row['forecast_cost'],
            expected_fine=(1-row['retention'])*r.hours*unit,late_per_hour=r.rules.late_per_hour,
            termination=r.rules.termination,observation=encode(state),**aux))
        return Offer(unit,start,booking)
