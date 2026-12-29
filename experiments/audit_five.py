"""Reconcile stored results from bid prices, contract terms and occupancy intervals.
Does not call the scoring function or use its counters as truth.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import io,json
import numpy as np
import pandas as pd
from experiments.five import ROOT,SPEC,INPUT,sha,dump,CFG

def check(ok,msg):
    if not np.all(ok):
        raise ValueError(msg)

def close(x,y,label):
    np.testing.assert_allclose(x,y,atol=1e-7,rtol=1e-12,err_msg=label,equal_nan=True)

def ratio(x,y):
    return x/y*100 if y else np.nan

def audit_pair(args, *, output_root=ROOT, methods=None):
    name,seed,manifest,system,centers=args
    base=ROOT/name
    cfg=SPEC['datasets'][name]
    stop=cfg['window_hours']*3600
    slots=cfg['gpu_per_center']
    path=base/f'inputs/{seed}.parquet'
    r=pd.read_parquet(path,use_threads=False)
    n=len(r)
    check(n==cfg['orders'] and r.job_id.is_unique and r.arrival_time.is_monotonic_increasing,'arrival sequence')
    check((r.deadline<stop)&(r.deadline>r.due_time)&(r.due_time>r.arrival_time),'bad contract')
    check(manifest.input_sha256==sha(path),'input identity')
    encoded=r.rename(columns={'penalty_base':'penalty'})[INPUT].to_csv(index=False,header=False,sep=' ',float_format='%.17g')
    import hashlib
    check(manifest.jobs_sha256==hashlib.sha256(encoded.encode()).hexdigest(),'engine inputs')
    check(manifest.environment_sha256==sha(base/'environment.txt'),'environment identity')
    check((manifest.auction=='reverse_vickrey')&(manifest.horizon_s==stop)&(manifest.physical_gpus==4*slots),'protocol')
    with (base/'environment.txt').open() as env:
        step,retry,cpu,idle,watts,types,hours=map(float,env.readline().split())
        check(step==0 and types==1 and retry==CFG['retry_s'],'clock')
        work=[]
        for dc in range(4):
            speed,cards=map(float,env.readline().split())
            check(cards==slots,'card capacity')
            power=np.fromstring(env.readline(),sep=' ')
            check(len(power)==hours,'hourly profile')
            work.append(np.r_[0.,np.cumsum((power-idle)/watts*speed*3600)])
    h=np.arange(len(work[0]))*3600
    results=[]
    reference=None
    for method in (SPEC['methods'] if methods is None else methods):
        log=output_root/name/'orders'/str(seed)/(method+'.parquet')
        check(manifest.at[method,'log_sha256']==sha(log),'ledger changed')
        b=pd.read_parquet(log,use_threads=False)
        check((b.method==method)&(b.seed==seed)&(b.dataset==name),'run key')
        check(len(b)==n and b.row_id.is_unique and b.job_id.is_unique,'duplicate or omitted jobs')
        for col in ['row_id','job_id','gpu_count','arrival_time','due_time','deadline']:
            check(np.array_equal(b[col],r[col]),col)
        if method in ('1111','coop_bid'):
            outcome=b.drop(columns='method')
            if reference is not None:
                pd.testing.assert_frame_equal(outcome,reference,check_exact=True)
            reference=outcome
        who=b.winner.to_numpy()
        won=who>=0
        check(np.isin(who,[-1,0,1,2,3]),'winner id')
        t=b.last_bid_s.to_numpy()
        check((b.attempts>=1)&(t>=r.arrival_time)&(t<=r.due_time),'bid time')
        close(t,np.minimum(r.arrival_time+(b.attempts-1)*retry,r.due_time),'retry time')
        check(won|(t==r.due_time),'last retry')
        price=np.where(t==r.due_time,r.max_price,r.min_price+(r.max_price-r.min_price)*(t-r.arrival_time)/(r.due_time-r.arrival_time))
        close(price,b.market_price,'price at last bid')
        raw=b[[f'bid_dc{i}' for i in range(4)]].to_numpy()
        quotes=np.where(np.isnan(raw),np.inf,raw)
        ordered=np.sort(quotes,axis=1)
        check(won==np.isfinite(ordered[:,0]),'no bids')
        check(quotes[np.arange(n)[won],who[won]]==ordered[won,0],'lowest bid')
        payment=np.where(won,np.where(np.isfinite(ordered[:,1]),ordered[:,1],price),0.)
        close(payment,b.revenue,'reverse Vickrey payment')
        start=b.start_s.to_numpy()
        end=b.finish_s.to_numpy()
        running=~np.isnan(start)
        done=~np.isnan(end)
        check(~running|(won&(start>=t)&(start<=stop)),'invalid start')
        check(~done|(running&(end<=stop)&(end>start)),'invalid completion')
        on=done&(end<=r.due_time.to_numpy())
        late=done&~on
        pending=won&~done
        check(b.status==np.select([~won,pending,late],['unawarded','unfinished','late'],default='on_time'),'order status')
        linear=r.penalty_base+(r.penalty_max-r.penalty_base)*(end-r.due_time)/(r.deadline-r.due_time)
        fine=np.select([~won|on,pending|(end>r.deadline)], [0.,r.penalty_dead],default=linear)
        close(fine,b.penalty,'sole realized penalty')
        end=np.where(done,end,stop)
        seconds=np.where(running,end-start,0)*r.gpu_count.to_numpy()
        close(seconds,b.gpu_seconds,'occupied GPU time')
        summary=system.loc[method]
        observed=centers.loc[method]
        integrated=0.
        for dc in range(4):
            group=who==dc
            m=group&running
            # Independently integrate occupancy via all changes, grouping simultaneous events.
            events=np.r_[start[m],end[m]]
            stamps,idx=np.unique(events,return_inverse=True)
            for resource,limit in [('gpu_count',slots),('cpu_count',slots*cpu)]:
                usage=r[resource].to_numpy()[m]
                level=np.cumsum(np.bincount(idx,weights=np.r_[usage,-usage]))
                check((level>=0)&(level<=limit),resource+' overcommit')
                if resource=='gpu_count':
                    integrated+=np.dot(level[:-1],np.diff(stamps))
            served=np.interp(end[m],h,work[dc])-np.interp(start[m],h,work[dc])
            lengths=r.actual_runtime.to_numpy()[m]
            close(served[done[m]],lengths[done[m]],'actual GPU work')
            check(served[~done[m]]<lengths[~done[m]],'missed completion')
            k=int(group.sum())
            row=observed.loc[dc]
            violations=((late|pending)&group).sum()
            close(row[['arrivals','won','on_time','late','unfinished','not_started','revenue','penalties']].to_numpy(float),
                  [n,k,(group&on).sum(),(group&late).sum(),(group&pending).sum(),(group&~running).sum(),
                   payment[group].sum(),fine[group].sum()],'center counters')
            close(row[['Benefits','Market Share (%)','SLA Violation Rate (%)']].to_numpy(float),
                  [(payment[group]-fine[group]).sum(),ratio(k,n),ratio(violations,k)],'center scores')
        close(integrated,seconds.sum(),'GPU time integral')
        close(summary[['arrivals','awarded','unawarded','on_time','late','unfinished','not_started','used_gpu_hours','available_gpu_hours']].to_numpy(float),
              [n,won.sum(),(~won).sum(),on.sum(),late.sum(),pending.sum(),(won&~running).sum(),integrated/3600,4*slots*stop/3600],'market counters')
        close(summary[['GPU Utilization (%)','On-time Completion Rate (%)']].to_numpy(float),
              [ratio(integrated,stop*slots*4),ratio(on.sum(),n)],'market scores')
        results.append([n,won.sum(),on.sum(),late.sum(),pending.sum(),(~won).sum()])
    return name,np.sum(results,axis=0)

def main():
    (ROOT/'audit.json').unlink(missing_ok=True)
    protocol=json.loads((ROOT/'protocol.json').read_text())
    check(protocol['protocol']==SPEC and protocol['gpu_sha256']==sha(Path('configs/gpu.json')),'config changed')
    keys=['dataset','seed','method']
    frames=[]
    for file in ['manifest','system','centers']:
        idx=keys+(['dc'] if file=='centers' else [])
        df=pd.read_csv(ROOT/(file+'.csv'),dtype={'method':str},float_precision='round_trip').set_index(idx).sort_index()
        want=pd.MultiIndex.from_product([list(SPEC['datasets']),SPEC['seeds'],list(SPEC['methods'])]+([range(4)] if file=='centers' else []),names=idx)
        check(df.index.equals(want.sort_values()),'incomplete run matrix')
        frames.append(df)
    tasks=[]
    for name in SPEC['datasets']:
        for seed in SPEC['seeds']:
            tasks.append((name,seed,*(f.loc[(name,seed)] for f in frames)))
    with ProcessPoolExecutor(min(12,len(tasks))) as pool:
        verified=list(pool.map(audit_pair,tasks))
    report={'status':'PASS','markets':len(frames[1]),'centers':len(frames[2]),'by_dataset':{}}
    for name in SPEC['datasets']:
        counts=np.sum([row for dataset,row in verified if dataset==name],axis=0)
        report['by_dataset'][name]=dict(zip(['records','awarded','on_time','late','unfinished','unawarded'],map(int,counts)))
    report['checks']=['complete matched inputs','run keys and hashes','auction and payment','single SLA penalty',
                      'actual service and status','CPU and GPU capacity','GPU occupancy integral','five metrics']
    if {'coop_bid','1111'}<=set(SPEC['methods']):
        report['checks'].append('coop_bid and 1111 identical per order')
    dump(report,ROOT/'audit.json')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
