"""Offline diagnostics only. Never imported by the normal environment or predictive agent."""
from dataclasses import replace
import math,json,os,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from environment import Arena,State
from agents import Agent
from scenarios import Contract,Job,ROOT,PROTO

class ForceCall(Agent):
    def outsource(self,v,j):
        local,ask,f=super().outsource(v,j)
        return local,bool(j.mobile),f

class Diagnostic(Arena):
    def activate(self):
        super().activate()
        cfg=self.s.cfg
        mode=cfg['diagnostic']
        if mode in ('unlimited','zero'):
            # A physical-capacity relaxation only; no extra baseline idle draw.
            self.s.normal_cap=self.s.cap.copy()
            self.s.cap=np.full(4,100000)
        if mode=='free':
            self.test_c.update(transfer_aud_GB=[0.]*4,bandwidth_Mbps=math.inf,rtt_s=0.)
            self.install(self.test_c,self.power)
        if mode=='all':
            for player in self.players:player.__class__=ForceCall
        if mode in ('local','oracle','edf','zero'):
            for player in self.players:player.kind='local'
        self.diag=mode
    def arrive(self,j):
        mode=getattr(self,'diag',None)
        if mode in ('zero','edf'):
            self.orders[j.id]=st=State(j,j.owner,self.now,self.now,j.arrival,False)
            self.pending[j.owner][j.id]=st
            self.push(j.hard,2,"expire",j.id)
            self.rounds.append(dict(id=j.id,owner=j.owner,time=self.now,owner_action=mode,executor=j.owner))
            self.start_ready()
            return
        if mode=='oracle':
            # Strictly isolated diagnostic scheduler with no cross-center sales.
            # Immutable economic terms and duration used for invoicing are unchanged.
            z=self.s.actual[j.id]
            j=Contract(**{k:getattr(j,k) for k in Job.__dataclass_fields__ if k!='est'},
                       est=z,reserve=z,contract=j.est,tier='Original')
        super().arrive(j)
    def replan(self,reason,event_id=None):
        if getattr(self,'diag',None) in ('zero','edf'):return
        return super().replan(reason,event_id)
    def start_ready(self):
        if getattr(self,'diag',None) not in ('edf','zero'):
            return super().start_ready()
        for i in range(4):
            for st in sorted(list(self.pending[i].values()),key=lambda y:(not y.firm,y.job.due,y.job.arrival,y.job.id)):
                j=st.job
                if st.ready>self.now or (st.firm and st.plan>self.now) or self.now>=j.hard:continue
                if self.usage[i]+j.gpu>self.s.cap[i]:continue
                self.usage[i]+=j.gpu
                st.start=self.now
                self.active[i][j.id]=self.pending[i].pop(j.id)
                self.push(self.now+self.s.actual[j.id],0,'finish',j.id)
    def output(self):
        out=super().output()
        if getattr(self,'diag',None)=='zero':
            a=out[2];a=a[a.arrival>=self.s.w]
            assert np.allclose(a.start,a.arrival)
        return out

def configs():
    d={'Reference':{},'Zero':dict(diagnostic='zero'),'Unlimited':dict(diagnostic='unlimited'),
        'Local':dict(diagnostic='local'),'Perfect':dict(diagnostic='oracle'),'EDF':dict(diagnostic='edf'),
        'FreeTransfer':dict(diagnostic='free'),'AllMobile':dict(diagnostic='all',open=True,release_check=False),
        'Entry':dict(open=True,release_check=False)}
    c={}
    for label,v in d.items():
        for ds in PROTO['offsets']:
            c['Diagnostic_'+label+'_'+ds]=dict(v,warm='cold',duration=168 if ds=='kestrel' else 336,tail=48)
        c['Diagnostic_'+label]=v
    for lab,pred in [('Cold','cold'),('Prior','coldprior')]:
        # Original prefixes have no preceding data, so only a prior can change their start.
        if lab=='Prior':
            for ds in PROTO['offsets']:
                c['Diagnostic_Prior_'+ds]=dict(pred='prior',warm='cold',duration=168 if ds=='kestrel' else 336,tail=48)
        c['Diagnostic_'+lab]=dict(warm='cold',pred=pred,freeze=True)
    c['Diagnostic_History']=dict(warm='history')
    return c

def cases(c):
    for tag,cfg in c.items():
        for ds,times in PROTO['offsets'].items():
            if tag.endswith(('_kestrel','_alibaba')):
                if not tag.endswith(ds):continue
                times=[0]
            for offset in times:
                for seed in PROTO['seeds']:yield tag,cfg,ds,offset,seed,False
if __name__=='__main__':
    from evolve import execute
    c=configs()
    (ROOT/'Diagnostic/config.json').write_text(json.dumps(c,indent=2))
    jobs=list(cases(c))
    with ProcessPoolExecutor(int(os.environ.get('WORKERS',16))) as p:
        small={x[0]:x for x in jobs}
        for r in p.map(execute,[(*x[:-1],True) for x in small.values()]):print('smoke',r,flush=True)
        failed=[]
        for f in as_completed([p.submit(execute,x) for x in jobs]):
            try:print(f.result(),flush=True)
            except Exception as exc: failed.append(repr(exc))
        if failed:raise RuntimeError(failed)
