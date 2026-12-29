"""Independent replays of the original-clock and synthetic cohorts on the same agents."""
import os,sys,time,traceback,json,gzip
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import replace
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
from engine import build,engine,DESIGN
from scenarios import market,SERV
from sites import SITE
from simulate import facts,save,jsonable
from quality import read as audit_quality
from trial import exogenous
from make_data import C,ROOT,DATA,select
from daily import DAY,stagger

@lru_cache(None)
def frozen(d,off):
    x=pd.read_parquet(DATA/(d+'_full.parquet'))
    f=x[x.original_s.between(off*3600,(off+C['h'])*3600-1)]
    q=pd.read_parquet(DATA/(d+'_snapshot.parquet')).query('offset==@off')
    y=f.merge(q,on='job_id',validate='1:1')
    assert len(y)==len(f)==len(q)
    return y.set_index('job_id')
def construct(a,d,off,k,tiny=False):
    c=C['arms'][DAY[a]['base'] if a in ('K','L') else a]
    s=build(DESIGN['arms'][C['ref']],d,off,k)
    df=frozen(d,off)
    keep=select(df.duration_s,c)
    sample=df.loc[keep]
    if c['capacity']=='target':
        # Offline capacity stress test. Same PUE and per-card power; no per-job truth reaches the agents.
        n=max(4,round(sample.duration_s.sum()/3600/(C['h']*C['load_target'])))
        w=np.array(SITE['weights'])*n
        cap=w.astype(int)
        cap[np.argsort(cap-w,kind='stable')[:n-cap.sum()]]+=1
        assert cap.min()>=1 and cap.sum()==n
        s.idle=(s.idle/s.cap)*cap
        s.cap=cap
    tcol='original_s' if c['time']=='original' else 'uniform_s_'+str(k)
    by_id=sample[['est','reserve','q50','q85',tcol]].to_dict('index')
    warm=[];prepared=[]
    for old in s.jobs:
        if old.arrival<s.w:
            warm.append(old);continue
        if old.id not in by_id:continue
        # Old signed site, mobile flag, traffic, class and service tier stay with the original ID.
        # Overwrite all quantities dependent on old forecasts and all clock readings.
        r=by_id[old.id];t=r[tcol]/3600-s.offset
        i=SERV['names'].index(old.tier);quantum=SERV['billing_quantum_h']
        bill=float(np.ceil((r['q50']+r['q85'])/2/quantum)*quantum)
        due=t+bill+SERV['wait'][i]; grace=SERV['grace'][i]
        amount=bill*SERV['base_aud_per_h']*SERV['price'][i]*old.gpu
        j=replace(old,arrival=t,earliest=t,est=r['est'],reserve=r['reserve'],contract=bill,
           due=due,hard=due+grace,revenue=amount,penalty_rate=amount*SERV['late'][i]/grace,termination=amount*SERV['termination'][i])
        assert s.w<=t<s.w+C['h'] and j.reserve>=j.est>0
        prepared.append(j)
    assert len(prepared)==len(sample)
    prepared.sort(key=lambda j:j.arrival)
    if a in ('K','L'):prepared=stagger(prepared,s.w,k)
    if tiny:prepared=prepared[:38];warm=warm[-8:]
    s.jobs=tuple(warm+prepared)
    s.actual={j.id:s.actual[j.id] for j in s.jobs}
    assert all(abs(s.actual[j.id]*3600-sample.at[j.id,'duration_s'])<1e-7 for j in prepared)
    s.T=s.end=s.w+C['h']+C['tail']
    assert max(j.hard for j in s.jobs)<=s.end
    n=s.rules['dispatch_n']
    ix=market().iloc[s.offset:s.offset+s.T]
    s.demand=ix.TOTALDEMAND.to_numpy();s.rrp=ix.RRP.to_numpy()
    s.series=exogenous(n)[s.offset*n:(s.offset+s.T)*n]
    np.testing.assert_allclose(s.series.reshape(s.T,n,2).mean(1),np.column_stack([s.demand,s.rrp]),rtol=0,atol=1e-8)
    return s
def run(task):
    a,d,off,k,tiny=task
    where=ROOT/('smoke' if tiny else 'runs')/a/f'{d}_{off}'/str(k)
    where.mkdir(parents=True,exist_ok=True)
    settings=dict(C,daily=DAY) if a in ('K','L') else C
    if not tiny and (where/'ok.json').exists():
        assert json.loads((where/'settings.json').read_text())==settings
        return task,'verified cache'
    start=time.monotonic()
    try:
        s=construct(a,d,off,k,tiny)
        sim=engine(s)
        j,h=sim.run()
        info=facts(sim,j,h,where,a,d,off,k,True)
        assert np.all(h['busy']<=s.cap+1e-7) and np.all(h['busy']>=-1e-7)
        z=j[j.arrival>=s.w].copy()
        t=z.arrival-s.w
        assert (t>=0).all() and (t<C['h']).all()
        assert len(z)==len({r['id'] for r in sim.rounds if r['time']>=s.w})
        assert all(abs(sim.orders[r['id']].job.arrival-r['time'])<1e-9 for r in sim.rounds)
        j.to_parquet(where/'jobs.parquet',index=False)
        np.savez_compressed(where/'grid.npz',**h,dt=1/sim.n,limits=sim.power.limits,base_series=s.series[s.w*sim.n:])
        with gzip.open(where/'market.jsonl.gz','wt',compresslevel=1) as writer:
            for r in sim.rounds:
                if r['time']>=s.w:writer.write(json.dumps(jsonable({u:v for u,v in r.items() if u!='decisions'}),separators=(',',':'))+'\n')
        save(where/'metrics.json',info)
        check,rows=audit_quality(where/'metrics.json')
        pd.DataFrame(rows).to_csv(where/'joint.csv',index=False)
        info.update(check)
        f=frozen(d,off)
        hcnt=np.bincount(np.floor(t).astype(int),minlength=C['h'])
        qcnt=np.bincount(np.floor(t*4).astype(int),minlength=C['h']*4)
        whole=f.duration_s.sum()/3600
        info.update(capacity=list(map(int,s.cap)),offered_pct=100*info['reference_h']/(C['h']*sum(s.cap)),
            peak_orders=int(hcnt.max()),peak_15m=int(qcnt.max()),hours_arrivals=int((hcnt>0).sum()),
            hourly_cv=hcnt.std()/hcnt.mean(),hours_calls=int(np.floor(t[z.asked]).nunique()),
            hours_deals=int(np.floor(t[z.outsourced]).nunique()),multi_hours=len({v['active_hour'] for v in rows}),
            original_jobs=len(f),original_work=whole,kept_jobs_pct=100*len(z)/len(f),kept_work_pct=100*info['reference_h']/whole,
            original_ontime_pct=100*info['ontime_h']/whole,delivered_pct=100*info['completed_h']/info['reference_h'],
            positive_joined_per_1k=1000*info['joint']/len(z),competition_per_1k=1000*info['ten_n']/len(z),
            deals_per_1k=1000*z.outsourced.mean(),
            site_profit_per_ref_h=4*info['profit']/info['reference_h'],profit_excl_failed=info['profit']-z.loc[~z.success,'customer'].sum()/4,
            seconds=time.monotonic()-start)
        save(where/'settings.json',settings)
        save(where/'ok.tmp',info);(where/'ok.tmp').replace(where/'ok.json')
        return task,round(info['seconds'],2),int(info['jobs']),int(info['trade_multi_n']),int(info['joint'])
    except Exception:
        (where/f'failure_{time.time_ns()}.txt').write_text(traceback.format_exc()); raise

def main():
    tiny=sys.argv[1]=='smoke'
    arms=sys.argv[2:] or list(C['arms'])
    tasks=[(a,d,o,k,tiny) for a in arms for d,offs in C['windows'].items() for o in (offs[-1:] if tiny else offs) for k in (C['seeds'][:1] if tiny else C['seeds'])]
    tasks.sort(key=lambda x:(x[0] not in ('A','C'), x[2] in (1320,288),x[0] not in ('B','D','E','H','I'), x[1]!='alibaba'))
    with ProcessPoolExecutor(int(os.getenv('WORKERS','28'))) as pool:
        errors=[]
        for future in as_completed([pool.submit(run,x) for x in tasks]):
            try:print(future.result(),flush=True)
            except Exception as e:errors.append(e);traceback.print_exc()
        if errors:raise errors[0]
if __name__=='__main__':main()

