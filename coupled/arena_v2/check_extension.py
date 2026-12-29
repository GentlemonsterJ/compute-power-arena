"""Evaluate SLA derivatives against both the original and relaxed delivery promise."""
import json,gzip
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import t
import numpy as np
import pandas as pd
from engine import ROOT,DESIGN
from meter_check import inspect
from summarize import stats
OUTPUT=ROOT/'extension'

def verify(path):
    arm=path.parents[2].name
    m=json.loads(path.read_text())
    ref='v24' if m['hours']==48 else ('v26base' if arm=='d14old' else 'v26')
    p=ROOT/'runs'/ref/path.parents[1].name/path.parent.name
    r=pd.read_parquet(p/'jobs.parquet')
    j=pd.read_parquet(path.parent/'jobs.parquet')
    km=['job_id','owner','actual','customer','arrival','gpu','contract','termination_penalty','tier','transferable','business']
    pd.testing.assert_frame_equal(j[km].iloc[:len(r)],r[km])
    if m['hours']==336:
        with gzip.open(path.parent/'market.jsonl.gz','rt') as xa,gzip.open(p/'market.jsonl.gz','rt') as xb:
            for line in xb:
                u,v=json.loads(next(xa)),json.loads(line)
                for key in ['time','id','owner','participants','bids','public','executor','owner_action']:
                    assert u.get(key)==v.get(key),(path,key,u['id'])
        return None
    j=j.query('arrival>=24')
    r=r.query('arrival>=24')
    assert (j.due>=r.due-1.e-9).all()
    assert (j.on_time==(j.delivered<=j.due)).all()
    w=(j.actual*j.gpu)
    def coverage(y):return 100*w[y].sum()/w.sum()
    strict=coverage(j.delivered<=r.due)
    own=coverage(j.on_time)
    old=coverage(r.on_time)
    return dict(arm=arm,dataset=m['dataset'],offset=m['offset'],seed=m['seed'],
           baseline=old,own_coverage=own,fixed_coverage=strict,execution_delta=strict-old,
           changed_deadline_delta=own-strict,mean_delay=(j.due-r.due).mean(),
           longer_pct=(j.due>r.due+1e-8).mean()*100)
def main():
    tasks=sorted((OUTPUT/'runs').glob('*/*/*/metrics.json'))
    assert len(tasks)==80
    with ThreadPoolExecutor(4) as pool:
        pd.DataFrame(pool.map(inspect,tasks)).to_csv(OUTPUT/'physical.csv',index=False)
        out=pd.DataFrame([s for s in pool.map(verify,tasks) if s is not None])
    out.to_csv(OUTPUT/'sla_compare.csv',index=False)
    out.groupby(['arm','dataset']).mean(numeric_only=True).to_csv(OUTPUT/'sla_means.csv')
    results=[]
    m=pd.read_csv(ROOT/'summary/runs.csv')
    for f in ['extra','fortnight']:
        frame=pd.read_csv(OUTPUT/(f+'.csv'))
        for (arm,ds),a in frame.groupby(['arm','dataset']):
            if arm=='d14old':continue
            ref='d14old' if arm=='d14' else 'v24'
            b0=frame if arm=='d14' else m
            b=b0[(b0.dataset==ds)&(b0.arm==ref)]
            idx=['offset','seed']
            a,b=a.set_index(idx).sort_index(),b.set_index(idx).sort_index()
            assert a.index.equals(b.index)
            for k in ['mae','ratio','profit','ten_n','trade_call_n','trade_multi_n','trade_deal_n','ontime_work_pct','active_utilization','sla_penalty','centers_switching','zero_work_pct','pair5hours']:
                d=(a[k]-b[k]).groupby('seed').mean()
                assert len(d)==5
                h=t.ppf(.975,4)*d.std()/np.sqrt(5)
                results.append(dict(dataset=ds,arm=arm,ref=ref,metric=k,mean=d.mean(),sd=d.std(),lo=d.mean()-h,hi=d.mean()+h))
    pd.DataFrame(results).to_csv(OUTPUT/'paired.csv',index=False)
    print(len(tasks),'meter and ID checks; 20 fortnight prefixes verified.')
    print(out.groupby(['arm','dataset']).mean(numeric_only=True).round(3).to_string())
if __name__=='__main__':main()
