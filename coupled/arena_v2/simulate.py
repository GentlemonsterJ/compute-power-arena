"""Staged paired experiments. metrics.json is the success marker and is written last."""
from engine import ROOT,DESIGN,build,engine
from trial import BASE,CFG,occupation,perf,save,audit,jsonable
import pandas as pd,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip,json,time,traceback,os,sys,hashlib
def facts(a,j,h,path,tag,ds,off,seed,small):
    s=a.s;n=a.n
    expected=occupation(j,s.w,s.T,n)
    np.testing.assert_allclose(expected,h['busy'],atol=1e-8,rtol=0)
    assert j.job_id.is_unique
    np.testing.assert_allclose(j.service,j.success*j.committed_hours*j.locked_price)
    np.testing.assert_allclose(j.fine,np.where(j.success,(j.delivered-j.due).clip(lower=0)*j.delay_penalty_rate,j.termination_penalty))
    j=j[j.arrival>=s.w].copy()
    assert (j.settled<=s.end+1e-9).all(), 'unsettled contracts need separate cohort accounting'
    h={k:v[:(s.end-s.w)*n] for k,v in h.items()}
    a.c=a.test_c
    e=dict(arm=tag,dataset=ds,offset=off,seed=seed,**perf(j))
    e.update(audit(a,j,path))
    bills=((s.idle+s.beta*occupation(j,s.w,s.end,n))*h['price']).sum(0)/n
    ledger=pd.DataFrame(dict(dc=np.arange(1,5),energy_cost=bills))
    for k,col in [('revenue','customer'),('fines','fine'),('sold','service'),('bought','service'),('transfer','transfer'),('inquiry','inquiry')]:
        ledger[k]=np.bincount(j.executor if k=='sold' else j.owner,weights=j[col],minlength=4)
    assert abs(ledger.sold.sum()-ledger.bought.sum())<1.e-7
    ledger['profit']=ledger.revenue-ledger.fines+ledger.sold-ledger.bought-ledger.transfer-ledger.inquiry-bills
    e.update(profit=ledger.profit.mean(),electricity=bills.sum(),peak=h['mw'].sum(1).max(),
             energy=h['mw'].sum()/n,peak_pct=100*np.mean(h['peaker']>1.e-10),
             feedback=np.abs(h['price']-s.series[s.w*n:s.end*n,1:]).mean(),
             active_utilization=100*h['busy'][:s.arm['hours']*n].sum()/(s.arm['hours']*n*s.cap.sum()),
             signed_margin=ledger.profit.sum()/ledger.revenue.sum())
    comp=pd.read_parquet(path/'competition.parquet')
    for label,th in zip(['noise','cent','ten','dollar'],CFG['thresholds'],strict=True):
        m=0
        if not comp.empty:
            m=comp[comp.competitive&(comp.margin_loss>th)&(comp.max_positive_joint>th)].job_id.nunique()
        e[label+'_n']=m;e[label+'_pct']=100*m/len(j)
    assert e['noise_n']==e['trade_competitive_n']
    ledger.to_csv(path/'ledger.csv',index=False)
    rows=[r for r in a.rounds if r['time']>=s.w]
    assert len(rows)==len(j)==len(set(r['id'] for r in rows))
    assert np.isclose(ledger.profit.sum(),(j.customer-j.fine-j.transfer-j.inquiry).sum()-bills.sum())
    assert np.allclose(j.inquiry,j.calls*s.rules['auction_cost'])
    assert (j.calls<=1).all() and (j.start.dropna()>=j.ready[j.start.notna()]-1e-8).all()
    assert (j.loc[j.on_time,'fine']==0).all()
    assert np.all((j.executor!=j.owner)==j.outsourced)
    hours=s.arm['hours']
    load=h['load'].sum(axis=1); ll=np.abs(h['flow'])/a.power.limits
    e.update(hours=hours,warm=s.w,
       system_peak=float(load.max()),max_line_pct=100*ll.max(),line_binding_pct=100*(ll>=1.-1e-7).mean(),
       active_peak_pct=100*np.mean(h['peaker'][:n*hours]>1.e-10), total_gpu=int(s.cap.sum()),
       feedback_active=np.abs(h['price'][:n*hours]-s.series[s.w*n:(s.w+hours)*n,1:]).mean(),
       late_quotes=sum(r.get('late_quotes',0) for r in rows),late_awards=sum(r.get('late_award',False) for r in rows),
       interval_p=s.arm['p'],interval_r=s.arm['r'],feedback_mode=s.arm['grid'])
    if not small:
        source='P60_R60' if hours==48 else 'Week_P60_R60'
        old=BASE/'runs'/source/f'{ds}_{off}'/str(seed)
        if hours in (48,168):
            orig=pd.read_parquet(old/'jobs.parquet').query('arrival>=24').copy().reset_index(drop=True)
            check=j.reset_index(drop=True).copy()
            for k in ['arrival','earliest','due','hard']:check[k]-=float(s.w-24)
            cols='job_id arrival actual earliest contract customer due hard tier gpu gpu_type delay_penalty_rate termination_penalty input_data_size output_data_size'.split()
            if s.arm['shares']=='B':cols.append('owner')
            pd.testing.assert_frame_equal(check[cols],orig[cols],check_dtype=False,atol=1e-7,rtol=0)
            if tag in ('v20','v26base'):
                e['old_executor_changes']=int((check.executor!=orig.executor).sum())
                e['old_start_changes']=int((abs(check.start.fillna(-1)-orig.start.fillna(-1))>1e-7).sum())
                e['old_sla_changes']=int((check.on_time!=orig.on_time).sum())
                if tag=='v20':
                    prev=json.loads((old/'metrics.json').read_text())
                    for key in ('profit','electricity','ten_n','trade_multi_n','ontime_work_pct'):
                        e['vs_old_'+key]=e[key]-prev[key]
        if hours==168 and tag in ('v26','v26base','v26off'):
            ref={'v26':'v24','v26base':'v20','v26off':'v25off'}[tag]
            refpath=ROOT/'runs'/ref/f'{ds}_{off}'/str(seed)/'market.jsonl.gz'
            with gzip.open(refpath,'rt') as f:early=[json.loads(line) for line in f]
            prefix=[r for r in rows if r['time']<s.w+48]
            for x,y in zip(early,prefix,strict=True):
                for k in ['id','time','participants','bids','executor','public','owner_action']:
                    assert x.get(k)==jsonable(y.get(k)),(k,x['id'])
            e['prefix']=len(early)
    return e

def run(task):
    name,d,o,k,sm=task
    c=DESIGN['arms'][name]
    p=ROOT/('smoke' if sm else 'runs')/name/f'{d}_{o}'/str(k)
    p.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    manifest=p/'metrics.json'
    if manifest.exists() and not sm:
        v=json.loads(manifest.read_text())
        if json.loads((p/'config.json').read_text())!=c:raise ValueError(f'Stale config {p}')
        return v
    try:
        s=build(c,d,o,k)
        if sm:
            s.jobs=tuple([j for j in s.jobs if j.arrival<s.w][-8:]+[j for j in s.jobs if j.arrival>=s.w][:26])
        a=engine(s)
        j,h=a.run()
        v=facts(a,j,h,p,name,d,o,k,sm)
        j.to_parquet(p/'jobs.parquet',index=False)
        pd.DataFrame(a.changes,columns=['job_id','dc','time','old','new','reason','event','expected_saving']).to_parquet(p/'moves.parquet',index=False)
        np.savez_compressed(p/'grid.npz',**h,base_series=s.series[s.w*a.n:],dt=1/a.n,limits=a.power.limits)
        with gzip.open(p/'market.jsonl.gz','wt') as gz:
            for row in a.rounds:
                if row['time']>=s.w:
                    gz.write(json.dumps(jsonable({key:val for key,val in row.items() if key!='decisions'}),separators=(',',':'))+'\n')
        save(p/'config.json',c)
        v['seconds']=time.monotonic()-t
        save(p/'tmp.json',v)
        (p/'tmp.json').replace(manifest)
        return jsonable(v)
    except Exception:
        (p/('failure_%s.txt'%time.time_ns())).write_text(traceback.format_exc())
        raise

def stage(i):
    arms=[k for k,v in DESIGN['arms'].items() if v['stage']==i]
    tasks=[(a,d,o,k,False) for a in arms for d,offs in DESIGN['windows'].items() for o in offs for k in DESIGN['seeds']]
    small=[(*t[:4],True) for t in tasks if t[2]==DESIGN['windows'][t[1]][0] and t[3]==101]
    log=ROOT/'logs';log.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','24'))) as pool:
        for x in pool.map(run,small):print('checked',x['arm'],x['dataset'],flush=True)
        if os.environ.get('SMOKE'):return
        rows=[]
        for f in as_completed([pool.submit(run,t) for t in tasks]):
            x=f.result()
            rows.append(x)
            print(x['arm'],x['dataset'],x['offset'],x['seed'],round(x['seconds'],1),'s',flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==len(tasks)
    df.sort_values(['arm','dataset','offset','seed']).to_csv(log/f'stage{i}.csv',index=False)
    stats=df.groupby(['arm','dataset'])[['jobs','ratio','mae','trade_call_n','trade_multi_n','ten_n','trade_deal_n','ontime_work_pct','active_utilization','profit','late_awards','feedback_active']].mean().round(3)
    stats.to_csv(log/f'stage{i}_means.csv')
    print(stats.to_string(),flush=True)

if __name__=='__main__':
    for i in sys.argv[1:]:stage(int(i))
