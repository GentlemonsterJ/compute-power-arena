"""V8.2 paired runs. Each worker owns one simulation and its four private bidders."""
import argparse,os,json,traceback
from time import monotonic
from pathlib import Path
from types import SimpleNamespace
from functools import partial
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from arena_v8 import run as v8
from .agent import Bidder
from .prices import CFG
e=v8.e
ROOT=Path(__file__).resolve().parent
def hashes():
    return {k:e.digest(ROOT/k) for k in ('prices.py','agent.py','opportunity.py','settings.json','run.py')}
def play(row,roles,stage,cents,hours):
    p=SimpleNamespace(**row)
    x=e.v.inputs(p.dataset,p.offset_h,p.seed,hours).copy()
    with e.layout_in_worker(p.dataset,p.offset_h,e.alternatives(p.dataset,p.offset_h)[p.layout]) as (hw,cpu):
        with patch.object(v8,'Bidder',partial(Bidder,stage=stage,cents=cents)):
            y,audit,meters,_=v8.play(x,p,hw,cpu,hours,roles,False)
    return y,audit,meters

def execute(task):
    row,stage,tick,arm,target,hours,group=task
    p=SimpleNamespace(**row)
    opp='self' if target==0 else 'mixed'
    roles=[arm]*4
    if target:
        roles=[('park','fp','ewa','model')[(i-target)%4] for i in range(4)]
        roles[target-1]=arm
    name=f'{stage}{tick:02d}' if stage!='F' else 'F_'+arm
    z=dict(window=p.window,layout=p.layout,seed=p.seed,arm=name,target=target,opp=opp)
    loc=ROOT/'runs'/group/f'{p.dataset}_{p.offset_h}'/str(p.seed)/opp/(name+(f'_dc{target}' if target else ''))
    loc.mkdir(parents=True,exist_ok=True)
    ok=loc/'ok.json'
    if ok.exists():
        meta=json.loads(ok.read_text())
        if meta['source']!=hashes() or meta['v8']!=v8.fingerprint() or meta['hours']!=hours:raise RuntimeError('source mismatch, rerun under a different group')
        return f'cached {loc.relative_to(ROOT)}'
    try:
        st=monotonic()
        y,audit,meters=play(row,roles,stage,tick,hours)
        q=y['quotes'].query('public')
        assert np.isclose(q.unit_price,(q.action*tick+10)/100).all()
        assert np.allclose(q.forecast_cost,q.forecast_bill+q.opportunity+q.bias*q.hours)
        assert np.isfinite(q.forecast_cost).all()
        j=y['jobs']
        base=v8.ROOT/'runs'/('smoke' if hours==24 else 'main')/f'{p.dataset}_{p.offset_h}'/str(p.seed)/'self/joint'
        parity=False
        keys=['job_id','arrival','actual','public','budget','frozen_owner','due','hard','contract','est','reserve']
        if (base/'jobs.parquet').exists():
            pd.testing.assert_frame_equal(pd.read_parquet(base/'jobs.parquet',columns=keys),j[keys],check_exact=True,check_dtype=False)
        else:
            from release_inputs import verify_path
            verify_path(j,p.dataset,p.offset_h,p.seed,hours,keys)
        if name=='A10' and not target:
            for k in ('jobs','bids','ledger','grid','centers'):
                pd.testing.assert_frame_equal(pd.read_parquet(base/(k+'.parquet')),y[k],check_exact=True,check_dtype=False)
            parity=True
        m,sites=e.metrics(y,z,hours,audit,meters)
        m['focal_profit']=sites[target-1]['profit'] if target else m['profit']
        m['rival_profit']=(m['profit_total']-m['focal_profit'])/3
        m['multi_pct']=100*m['public_multi']/m['public_n'] if m['public_n'] else None
        m['award_pct']=100*m['awarded']/m['public_n'] if m['public_n'] else None
        m['deal_price']=m['public_rev']/m['public_bid_h'] if m['public_bid_h'] else None
        u=q[q.dc==target-1] if target else q
        if len(u):
            m.update(mean_bid=u.unit_price.mean(),mean_opportunity=u.opportunity.mean(),old_opportunity=u.old_opportunity.mean(),
                     modal_share=100*u.unit_price.value_counts(normalize=True).max(),different_prices=u.unit_price.nunique(),
                     actual_win=u.observed_win.astype(float).mean(),replan_pct=100*((u.start-u.ref_start).abs()>1e-7).mean())
            if arm=='model':
                prob=u.win_p.to_numpy(float)
                assert np.isfinite(prob).all() and min(prob)>=-1e-8 and max(prob)<=1+1e-8
                m.update(win_hat=prob.mean(),win_seen=u.observed_win.astype(float).mean(),brier=((prob-u.observed_win.to_numpy(float))**2).mean(),
                         avoided=u.avoided_bill.mean(),effect_cent_pct=100*(u.avoided_bill.abs()>.01).mean())
            if arm=='llm':
                assert u.llm_response.notna().all()
                m.update(model_calls=len(u))
        for key in ['jobs','quotes','bids','announcements','prebid','centers','feedback','ledger','grid','orders','sales','schedule']:
            y[key].to_parquet(loc/(key+'.parquet'),compression='zstd',index=False)
        e.write(ok,dict(source=hashes(),v8=v8.fingerprint(),stage=stage,tick=tick/100,hours=hours,roles=roles,metrics=m,
            centers=sites,cert=audit,parity=parity,seconds=monotonic()-st,
            checksums={f.name:e.digest(f) for f in loc.glob('*.parquet')}))
        return f'{p.window} {p.seed} {name} dc{target} {m["focal_profit"]:.2f} AUD {monotonic()-st:.1f}s'
    except BaseException:
        (loc/f'failed_{os.getpid()}.log').write_text(traceback.format_exc())
        raise

def jobs(a):
    for row,arm,_,_ in v8.jobs('smoke' if a.smoke else 'main'):
        if arm!='joint':continue
        if a.seeds and row['seed'] not in a.seeds:continue
        if a.windows and row['window'] not in a.windows:continue
        for stage in a.stages:
            for tick in ([10] if stage=='F' else a.ticks):
                for role in (a.actors if stage=='F' else ['model']):
                    for target in (range(1,5) if a.mixed else [0]):
                        assert not target or tick==10
                        yield row,stage,tick,role,target,24 if a.smoke else 168,a.group

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stages',nargs='+',choices=CFG['stages']+['Ehist','Eno'])
    ap.add_argument('--group',default='main')
    ap.add_argument('--ticks',nargs='+',type=int,default=CFG['ticks_cents'])
    ap.add_argument('--actors',nargs='+',choices=CFG['f_arms'],default=CFG['f_arms'])
    ap.add_argument('--mixed',action='store_true');ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--workers',type=int,default=20)
    ap.add_argument('--windows',nargs='+');ap.add_argument('--seeds',nargs='+',type=int)
    a=ap.parse_args()
    if a.smoke and a.group=='main':a.group='smoke'
    work=list(jobs(a));assert work
    path=ROOT/'runs'/a.group
    path.mkdir(parents=True,exist_ok=True)
    e.write(path/f'plan_{os.getpid()}.json',dict(tasks=work,base=v8.fingerprint(),config=CFG,source=hashes()))
    ts=monotonic();nf=0
    with ProcessPoolExecutor(max_workers=min(len(work),a.workers),mp_context=e.mp.get_context('fork')) as pool:
        for i,f in enumerate(as_completed([pool.submit(execute,t) for t in work])):
            try:print(i+1,len(work),round(monotonic()-ts),f.result(),flush=True)
            except Exception:
                nf+=1
                if nf<3:traceback.print_exc()
    if nf:raise RuntimeError(f'{nf} failed paths')
if __name__=='__main__':main()
