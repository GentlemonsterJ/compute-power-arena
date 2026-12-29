"""Ex post joint checks with affordable, on-time offers. One count per job per replay."""
from concurrent.futures import ThreadPoolExecutor
import json,gzip
import pandas as pd,numpy as np
from scipy.stats import t
from engine import ROOT
D=ROOT/'checks'
def read(path):
    m=json.loads(path.read_text());p=path.parent
    fields={k:m[k] for k in ['arm','dataset','offset','seed']}
    jobs=pd.read_parquet(p/'jobs.parquet').set_index('job_id')
    comp=pd.read_parquet(p/'competition.parquet')
    supported=set()
    if len(comp):
        supported=set(comp[comp.competitive & (comp.margin_loss>.1)&(comp.max_positive_joint>.1)].job_id)
    events=[]
    with gzip.open(p/'market.jsonl.gz','rt') as f:
        for item in f:
            r=json.loads(item)
            if len(r.get('bids',[]))<2:continue
            i=r['id'];due=jobs.at[i,'due']
            feasible=[b for b in r['bids'] if b['finish']<=due and b['price']*b['hours']+r['extra'][str(b['bidder'])]<r['fallback']]
            mkt=len(feasible)>=2
            ok=mkt and i in supported
            paid=jobs.at[i,'outsourced'] and jobs.at[i,'on_time']
            events.append(dict(**fields,job_id=i,meeting=mkt,economic=i in supported,joint=ok,paid=paid,
                      joint_ontime=ok and paid,active_hour=int(np.floor(r['time']-m['warm']))))
    assert len(events)==m['trade_multi_n']
    out=dict(**fields,multi=len(events),opportunity_hours=len({e['active_hour'] for e in events if e['joint']}))
    for k in ['meeting','economic','joint','paid','joint_ontime']:
        out[k]=sum(int(e[k]) for e in events)
    out['joint_pct']=100*out['joint']/m['jobs']
    assert out['economic']==m['ten_n']
    return out,events
def main():
    paths=sorted((ROOT/'runs').glob('*/*/*/metrics.json'))
    with ThreadPoolExecutor(6) as pool:
        rows=list(pool.map(read,paths))
    all_events=pd.DataFrame([x for _,rr in rows for x in rr])
    all_events.to_csv(D/'joint_jobs.csv',index=False)
    df=pd.DataFrame([r for r,_ in rows])
    assert len(df)==560 and len(all_events)==4937
    df.to_csv(D/'joint_runs.csv',index=False)
    f=df.groupby(['arm','dataset']).mean(numeric_only=True).reset_index()
    f.to_csv(D/'joint_means.csv',index=False)
    print(f[f.arm.isin(['v26','v26base','v25peak','v22m3','v24'])].round(3).to_string(index=False))
    pairs=[]
    for a,b in [('v26','v26base'),('v24','v20'),('v22','v22m0'),('v22m3','v22m0'),('v26','v26off'),('v25peak','v25peakoff')]:
        for ds in ['kestrel','alibaba']:
            def data(arm):
                return df[(df.arm==arm)&(df.dataset==ds)].groupby('seed').mean(numeric_only=True)
            delta=data(a)-data(b)
            for k in ['meeting','economic','joint','paid','joint_ontime','opportunity_hours','joint_pct']:
                mean=delta[k].mean()
                h=delta[k].std()/np.sqrt(5)*t.ppf(.975,4)
                pairs.append(dict(dataset=ds,arm=a,ref=b,metric=k,mean=mean,lo=mean-h,hi=mean+h))
    pd.DataFrame(pairs).to_csv(D/'joint_pairs.csv',index=False)
if __name__=='__main__':main()
