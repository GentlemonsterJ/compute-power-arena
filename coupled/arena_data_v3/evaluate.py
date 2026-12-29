"""Paired evaluation on original submitted IDs, and ex post independent consistency checks."""
from pathlib import Path
import os,json,gzip,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import t
from make_data import C,ROOT,DATA,select
from daily import DAY
import rival
rival.ROOT=ROOT   # output paths of the original evaluator are never used
OUT=ROOT/'results'
ARMS={**C['arms'],**{a:{**C['arms'][DAY[a]['base']],**DAY[a]} for a in ['K','L']}}
PAIRS=[('B','A'),('C','A'),('D','A'),('D','C'),('D','B'),('E','B'),('F','B'),('D','E'),('D','F'),('G','D'),('J','D'),('H','D'),('I','B'),('H','I'),('K','B'),('L','D')]
FEATURES='jobs reference_h kept_jobs_pct kept_work_pct total_gpu offered_pct peak_orders peak_15m hourly_cv hours_arrivals active_utilization zero_work_pct ontime_pct ontime_work_pct original_ontime_pct ontime_h completed_h delivered_pct unstarted_n unstarted_pct wait_h trade_call_n trade_call_pct trade_registration_n trade_bid_n trade_multi_n multi_hours ten_n joint joint_pct joint_ontime opportunity_hours meeting trade_deal_n trade_ontime_n trade_success_n trade_award_mean hours_calls hours_deals competition_per_1k positive_joined_per_1k deals_per_1k actual_winner_flip bid_to_bid loss_gt_ten role_switch dual_role repeated_pairs profit profit_excl_failed site_profit_per_ref_h unit_cost electricity sla_penalty feedback_active active_peak_pct peak failed_n work_cv coincidence_pct actual_split_pct busy_contrast need_pair_pct joint_per_thousand_ref_h'.split()
def audit(item):
    arm,d,off,k,folder=item
    p=Path(folder)/arm/f'{d}_{off}'/str(k)
    key=dict(arm=arm,dataset=d,offset=off,seed=k)
    m=json.loads((p/'ok.json').read_text())
    assert all(m[a]==v for a,v in key.items())
    j=pd.read_parquet(p/'jobs.parquet')
    x=j[j.arrival>=C['warm']].set_index('job_id').sort_index()
    test=x.copy()
    test['due_gap']=x.due-x.arrival;test['hard_gap']=x.hard-x.arrival
    expected=pd.read_parquet(DATA/f'{d}_full.parquet')
    expected=expected.loc[expected.original_s.between(off*3600,(off+C['h'])*3600-1)].set_index('job_id').sort_index()
    man=expected.loc[select(expected.duration_s,ARMS[arm])]
    assert x.index.equals(man.index) and x.index.is_unique and len(x)==m['jobs']
    np.testing.assert_allclose(x.actual*3600,man.duration_s,rtol=0,atol=1e-6)
    origin=man.original_s/3600-off
    new=man['uniform_s_'+str(k)]/3600-off
    at=x.arrival-C['warm']
    if arm in ['K','L']:
        np.testing.assert_allclose(np.sort(at),np.sort(new),rtol=0,atol=1.e-9)
        assert np.array_equal(at//24,new//24)
    else:np.testing.assert_allclose(at,origin if ARMS[arm]['time']=='original' else new,atol=1e-9,rtol=0)
    check=[]
    bids=[];hours={}
    with gzip.open(p/'market.jsonl.gz','rt') as f:
        for row in map(json.loads,f):
            check.append((row['id'],row['time']))
            ids=sorted(b['bidder'] for b in row.get('bids',[]))
            for i,a in enumerate(ids):
                for b in ids[:i]:hours.setdefault((a,b),set()).add(int(np.floor(row['time']-C['warm'])))
    events=pd.DataFrame(check,columns=['job_id','clock']).set_index('job_id').sort_index()
    assert x.index.equals(events.index)
    np.testing.assert_allclose(x.arrival,events.clock)
    m['repeated_pairs']=sum(len(h)>=5 for h in hours.values())
    with np.load(p/'grid.npz') as grid:
        dt=float(grid['dt'])
        assert dt==.25
        sub=grid['busy'][:int(C['h']/dt)]
        assert (sub>=-1.e-8).all() and (sub<=np.array(m['capacity'])+1.e-7).all()
        np.testing.assert_allclose(grid['gen'].sum(axis=1),grid['load'].sum(axis=1),atol=1.e-6,rtol=0)
        assert (np.abs(grid['flow'])<=grid['limits']+1.e-6).all()
        lo=C['warm'];hi=lo+C['h']
        a0=j.start.fillna(hi).to_numpy();a1=a0+j.worked_h.to_numpy()/j.gpu.to_numpy()
        actual=np.maximum(0,np.minimum(a1,hi)-np.maximum(a0,lo)) @ j.gpu.to_numpy()
        assert np.isclose(actual,dt*sub.sum(),atol=1e-6,rtol=0)
        m['meter_delta']=abs(actual-dt*sub.sum())
        # Parallel cross-site pressure measurements. Zero-wait arrivals alone do not imply a queue.
        t0=(x.arrival-C['warm']).to_numpy()
        work=x.gpu.to_numpy()*x.actual.to_numpy()
        submitted=np.bincount(t0.astype(int),weights=work,minlength=C['h'])
        m['work_cv']=submitted.std()/submitted.mean()
        m['joint_per_thousand_ref_h']=1000*m['joint']/m['reference_h']
        # Reconstruct per-hour own orders under instantaneous service, without splitting jobs.
        origin=np.zeros((C['h'],4))
        for site in range(4):
            take=x.owner.to_numpy()==site
            a=t0[take];b=a+work[take]
            edges=np.arange(169.)[:,None]
            cumulative=np.clip(edges-a,0,b-a).sum(axis=1)
            origin[:,site]=np.diff(cumulative)
        cap=np.asarray(m['capacity'],dtype=float)
        physical=sub.reshape(-1,4,4).mean(axis=1)/cap
        m['busy_contrast']=float(100*(physical.max(axis=1)-physical.min(axis=1)).mean())
        m['actual_split_pct']=float(100*np.mean((physical.max(axis=1)>=.9)&(physical.min(axis=1)<=.6)))
        m['coincidence_pct']=float(100*np.mean((origin>cap).all(axis=1)))
        m['need_pair_pct']=float(100*np.mean((origin.max(axis=1)>0)&(origin>cap).any(axis=1)&((cap-origin>=1).sum(axis=1)>=2)))

    center=pd.read_csv(p/'trade_centers.csv')
    center.dc+=1
    ledger=pd.read_csv(p/'ledger.csv').rename(columns={'sold':'ledger_sold','bought':'ledger_bought'})
    center=center.merge(ledger,on='dc',validate='one_to_one')
    assert np.isclose(center.ledger_sold.sum(),center.ledger_bought.sum())
    assert np.isclose(center.profit.mean(),m['profit'])
    m['unit_cost']=(m['electricity']+center.transfer.sum())/m['ontime_h'] if m['ontime_h']>0 else np.nan
    changes=[]
    for i in range(4):
        signed=at[x.outsourced&(x.owner==i)]
        executed=at[x.outsourced&(x.executor==i)]
        net=np.bincount(signed.astype(int),minlength=168)-np.bincount(executed.astype(int),minlength=168)
        net=net[net!=0]
        changes.append(int(((net[1:]*net[:-1])<0).sum()))
    center['flips_by_hour']=changes
    center['gpu_count']=m['capacity']
    center['active_util_pct']=sub.mean(axis=0)*100/center.gpu_count
    m['role_switch']=sum(n>0 for n in changes)
    m['dual_role']=int((center.outgoing.gt(0)&center.incoming.gt(0)).sum())
    result=rival.evaluate((arm,d,off,k))
    fields=['actual_winner_flip','bid_to_bid','loss_gt_ten']
    y=pd.DataFrame(result)
    if len(y):
        steps=y.groupby('job_id')[fields].max()
        assert len(steps)==m['trade_multi_n']
    else:
        assert m['trade_multi_n']==0
        steps=pd.DataFrame(columns=fields)
    for field in fields:m[field]=int(steps[field].sum())
    joint=pd.read_csv(p/'joint.csv',dtype={'job_id':str}) if m['multi'] else pd.DataFrame(columns=['job_id','joint','economic','meeting'])
    assert len(joint)==m['multi']
    if len(joint):
        joint=joint.join(steps,on='job_id')
    for flag in ['joint','economic','meeting']:
        test[flag]=test.index.isin(joint.loc[joint[flag].eq(True),'job_id'])
    test['multi']=test.index.isin(joint.job_id)
    for flag in ['joint','economic','meeting','multi']:assert int(test[flag].sum())==m[flag]
    subidx=test.index
    m['coverage_of_all_orders']=100*test.on_time.sum()/len(expected)
    # Compression of per-run common data for paired checks
    keep='owner gpu actual contract est reserve tier business transferable due_gap hard_gap customer termination_penalty delay_penalty_rate input_data_size output_data_size arrival start asked outsourced executor multi economic meeting joint on_time success'.split()
    def rates(group):
        return dict(n=len(group),h=group.actual.sum(),asked=group.asked.sum(),multi=group.multi.sum(),joint=group.joint.sum(),deals=group.outsourced.sum(),ontime_n=group.on_time.sum(),ontime_h=group.actual[group.on_time].sum())
    bands=pd.cut(test.actual,[0,1/12,.25,1,6,24,48,np.inf])
    bandrows=[dict(**key,interval=str(b),**rates(g)) for b,g in test.groupby(bands,observed=True)]
    return m,center.assign(**key),test[keep],joint,bandrows

def comparisons(data):
    rows=[];deltas=[]
    for d,table in data.groupby('dataset'):
        def get(a):
            return table.loc[table.arm==a].set_index(['offset','seed'])[FEATURES].astype(float).sort_index()
        for a,b in PAIRS+[('interaction','2x2')]:
            if a=='interaction':
                if not set('ABCD')<=set(table.arm):continue
                r=(get('D')-get('C'))-(get('B')-get('A'))
            else:
                if not {a,b}<=set(table.arm):continue
                r=get(a)-get(b)
            deltas.append(r.reset_index().assign(dataset=d,arm=a,ref=b))
            per_seed=r.groupby('seed').mean().where(r.groupby('seed').count()==len(C['windows'][d]))
            for f,z in per_seed.items():
                z=z.dropna()
                half=t.ppf(.975,len(z)-1)*z.sem() if len(z)>1 else np.nan
                rows.append(dict(dataset=d,arm=a,ref=b,metric=f,n=len(z),delta=z.mean(),sd=z.std(),lo=z.mean()-half,hi=z.mean()+half))
    return pd.DataFrame(rows),pd.concat(deltas,ignore_index=True) if deltas else pd.DataFrame()
def matched(table):
    out=[]
    for (d,off,k),frames in table.items():
        for a,b in PAIRS:
            if a not in frames or b not in frames:continue
            x=frames[a];ref=frames[b];sub=x.index.intersection(ref.index)
            f=x.loc[sub];g=ref.loc[sub]
            pd.testing.assert_frame_equal(f.iloc[:,:16],g.iloc[:,:16],atol=1.e-8,rtol=0)
            if a not in ['K','L'] and ARMS[a]['time']==ARMS[b]['time']:
                np.testing.assert_allclose(f.arrival,g.arrival,atol=1.e-8,rtol=0)
            before=ref.loc[~ref.index.isin(sub)]
            row=dict(dataset=d,offset=off,seed=k,arm=a,ref=b,n=len(sub),removed_n=len(before),removed_h=before.actual.sum(),
                       asks_changed=(f.asked!=g.asked).sum(),sites_changed=(f.executor!=g.executor).sum(),
                       deals_changed=(f.outsourced!=g.outsourced).sum(),overlap_deals=(f.outsourced&g.outsourced).sum(),
                       before_matched_pct=100*g.actual[g.on_time].sum()/g.actual.sum(),after_matched_pct=100*f.actual[f.on_time].sum()/f.actual.sum(),
                       act_on_common_h=f.actual[f.on_time].sum()-g.actual[g.on_time].sum())
            for flag in ['asked','multi','joint','economic','outsourced']:
                row[flag+'_removed']=int(before[flag].sum())
                row[flag+'_retained_change']=int(f[flag].sum()-g[flag].sum())
            out.append(row)
    return pd.DataFrame(out)
def main(partial):
    out=OUT/'partial' if partial else OUT;out.mkdir(exist_ok=True)
    tasks=[(a,d,o,k,ROOT/'runs') for d,offs in C['windows'].items() for o in offs for k in C['seeds'] for a in ARMS]
    tasks=[task for task in tasks if (task[-1]/task[0]/f'{task[1]}_{task[2]}'/str(task[3])/'ok.json').exists()]
    if not partial:assert len(tasks)==len(ARMS)*20, len(tasks)
    parts={};runs=[];centers=[];cases=[];bands=[]
    with ProcessPoolExecutor(int(os.getenv('AUDIT_WORKERS','4'))) as pool:
        for m,cc,x,co,br in pool.map(audit,tasks):
            runs.append(m);centers.append(cc);bands.extend(br)
            if len(co):cases.append(co)
            parts.setdefault((m['dataset'],m['offset'],m['seed']),{})[m['arm']]=x
    df=pd.DataFrame(runs).sort_values(['dataset','arm','offset','seed'])
    windows=df.groupby(['dataset','arm','offset'])[FEATURES].mean()
    seed=df.groupby(['dataset','arm','seed'])[FEATURES].mean()
    means=seed.groupby(level=[0,1]).mean()
    sd=seed.groupby(level=[0,1]).std()
    paired,deltas=comparisons(df)
    jobs=matched(parts)
    sites=pd.concat(centers,ignore_index=True)
    exports={'seeds':df,'centers':sites,'windows':windows.reset_index(),'means':means.reset_index(),'sd':sd.reset_index(),
       'paired':paired,'diffs':deltas,'matched':jobs,'competition':pd.concat(cases,ignore_index=True),'bands':pd.DataFrame(bands),
       'center_means':sites.groupby(['dataset','arm','dc']).mean(numeric_only=True).reset_index()}
    if len(jobs):exports['matched_mean']=jobs.groupby(['dataset','arm','ref']).mean(numeric_only=True).reset_index()
    for name,frame in exports.items():frame.to_csv(out/(name+'.csv'),index=False)
    print(len(runs),'runs, paired checks',len(jobs),'max error GPUh',df.meter_delta.max())
    print(means[['jobs','peak_orders','offered_pct','active_utilization','trade_multi_n','joint','loss_gt_ten','trade_deal_n','ontime_work_pct','original_ontime_pct']].round(2).to_string())
if __name__=='__main__':main('--partial' in sys.argv)

