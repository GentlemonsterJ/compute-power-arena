"""No scheduling timestamps leave the trace adapter. Times in seconds."""
import argparse, json, zipfile, io, hashlib, heapq, bisect
from pathlib import Path
from collections import defaultdict, deque
import pandas as pd
import numpy as np

RAW=Path('data/raw')
OUT=Path('data/processed')
CFG=json.loads(Path('configs/gpu.json').read_text())

def utc(x):
    return pd.to_datetime(x,utc=True,format='mixed')

def from_zip(path):
    import pyarrow.parquet as pq
    assert hashlib.md5(path.read_bytes()).hexdigest()=='8f1d3be1cbe6345ef45e658a783c2aa0'
    blocks=[]
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith('.parquet'): continue
            if 'year=' in name and not any('year='+str(y) in name for y in [2024,2025]): continue
            if 'month=' in name and not any('month='+s+'/' in name for s in ['01','1','02','2','12']): continue
            f=pq.ParquetFile(io.BytesIO(z.read(name)))
            cols=['id','submit_time','start_time','end_time','state_simple','gpus_requested','wallclock_req','partition','qos','nodes_req','processors_req']
            a=f.read(columns=cols).to_pandas()
            at=utc(a.submit_time)
            keep=(at.dt.tz_convert("America/Denver").dt.year==2025)&(at.dt.tz_convert("America/Denver").dt.month==1)&(a.state_simple=='COMPLETED')&(pd.to_numeric(a.gpus_requested,errors='coerce')>0)
            if keep.any(): blocks.append(a[keep].copy())
    d=pd.concat(blocks,ignore_index=True).rename(columns={'id':'job_id','gpus_requested':'gpu_req'})
    for key in ['submit','start','end']: d[key+'_utc']=utc(d[key+'_time'])
    d['wait_s']=(d.start_utc-d.submit_utc).dt.total_seconds()
    d['runtime_s']=(d.end_utc-d.start_utc).dt.total_seconds()
    w=d.wallclock_req
    d['req_limit_s']=w if pd.api.types.is_numeric_dtype(w) else pd.to_timedelta(w).dt.total_seconds()
    d.to_csv(OUT/'01_Kestrel_GPU_202501.csv',index=False)
    return d

def adapt(name):
    if name in ('alibaba','ali_mixed'):
        a=pd.read_csv(RAW/'job_info_df.csv')
        nodes=pd.read_csv(RAW/'node_info_df.csv')
        assert set(a.gpu_model)<=set(nodes.gpu_model)
        info=dict(raw=len(a),nodes=len(nodes),cards=int(nodes.gpu_capacity_num.sum()),types=nodes.gpu_model.nunique(),
                  hp=int((a.job_type=='HP').sum()),spot=int((a.job_type=='Spot').sum()))
        d=a[a.job_type=='Spot'].copy()
        if name=='alibaba':
            d=d.query("gpu_model=='A100-SXM4-80GB' and gpu_request==1 and worker_num==1")
        else:
            d=d[(d.gpu_request>0)&(d.gpu_request%1==0)]
        frame=pd.DataFrame(dict(job_id=d.job_name,arrival_time=d.submit_time,gpu_type=d.gpu_model,
                            gpu_count=d.gpu_request*d.worker_num,cpu_count=np.ceil(d.cpu_request*d.worker_num),
                            actual_runtime=d.duration))
    elif name in ('seren','kalos'):
        a=pd.read_csv(RAW/f'trace_{name}.csv')
        d=a.query('gpu_num>0 and state=="COMPLETED"').copy()
        # Kalos includes time outside execution in the duration column.
        elapsed=(utc(d.end_time)-utc(d.start_time)).dt.total_seconds()
        info=dict(raw=len(a),gpu=int((a.gpu_num>0).sum()),gpu_completed=len(d),
                  duration_mismatch=int((elapsed!=d.duration).sum()))
        frame=pd.DataFrame(dict(job_id=d.job_id,arrival_time=utc(d.submit_time).astype('int64')//10**9,
                            gpu_type=name.capitalize(),gpu_count=d.gpu_num,cpu_count=d.cpu_num,actual_runtime=elapsed))
    elif name=='kestrel':
        f=RAW/'01_Kestrel_GPU_202501.csv'
        a=pd.read_csv(f) if f.exists() else from_zip(RAW/'kestrel.zip')
        if 'state_simple' in a: a=a[a.state_simple=='COMPLETED']
        sub=utc(a.submit_utc)
        d=a[(a.partition=='gpu-h100')&(a.gpu_req==1)&(a.nodes_req==1)]
        info=dict(raw=len(a),selected=len(d))
        frame=pd.DataFrame(dict(job_id=d.job_id if 'job_id' in d else d.sample_no if "sample_no" in d else d.index,arrival_time=utc(d.submit_utc).astype('int64')//10**9,
                            gpu_type='H100',gpu_count=d.gpu_req,cpu_count=d.processors_req,
                            actual_runtime=d.runtime_s,requested_runtime=d.req_limit_s))
    else:
        raise ValueError(name)
    info['before_validity']=len(frame)
    frame=frame[(frame.actual_runtime>0)&(frame.gpu_count>0)&(frame.cpu_count>=0)].copy()
    frame=frame.sort_values(['arrival_time','job_id'],kind='stable').reset_index(drop=True)
    for col in ['arrival_time','gpu_count','cpu_count','actual_runtime']:
        assert (frame[col]%1==0).all()
        frame[col]=frame[col].astype('int64')
    assert len(frame)>0 and frame.job_id.is_unique and frame.arrival_time.is_monotonic_increasing
    if 'requested_runtime' not in frame:
        frame['requested_runtime']=prior_reports(frame,CFG['history'])
    else:
        frame['requested_runtime']=frame.requested_runtime.fillna(0).clip(lower=1)
    frame["forecast"]=np.minimum(frame.requested_runtime,prior_reports(frame,CFG["history"])) if name=="kestrel" else frame.requested_runtime
    assert not frame.isna().any().any()
    info.update(selected=len(frame),arrival_start=int(frame.arrival_time.min()),arrival_end=int(frame.arrival_time.max()),
                multi=int((frame.gpu_count>1).sum()),under_hour=int((frame.actual_runtime<3600).sum()),
                demand_cards=float((frame.gpu_count*frame.requested_runtime).sum()/max(1,frame.arrival_time.max()-frame.arrival_time.min())))
    return frame,info

class Reports:
    def __init__(self,config):
        self.cfg=config
        self.values=[]
        self.order=deque()
    def observe(self,runtime):
        if len(self.values)==self.cfg['window']:
            self.values.pop(bisect.bisect_left(self.values,self.order.popleft()))
        self.order.append(runtime)
        bisect.insort(self.values,runtime)
    def predict(self):
        if len(self.values)<self.cfg['min_samples']: return self.cfg['default_s']
        return min(self.cfg['max_s'],self.values[int((len(self.values)-1)*self.cfg['quantile'])])

def prior_reports(frame,config):
    """Separate unlimited-capacity historical replay, with delayed publication.
    Forecast at t sees only prior published completions, never the completion heap.
    """
    reports=defaultdict(lambda:Reports(config))
    pending=[]
    preds=[]
    for r in frame.itertuples():
        t=r.arrival_time
        while pending and pending[0][0]<t:
            _,key,duration=heapq.heappop(pending)
            reports[key].observe(duration)
        key=(r.gpu_type,r.gpu_count)
        preds.append(reports[key].predict())
        heapq.heappush(pending,(t+r.actual_runtime+config['report_delay_s'],key,r.actual_runtime))
    return preds

def contracts(d,seed,config):
    rng=np.random.default_rng(seed)
    n=len(d)
    c=config
    def draw():
        base=rng.choice(c['base'],n,p=c['prob'])
        spread=rng.choice(c['spread'],n,p=c['prob'])
        return np.clip(rng.normal(base,spread),*c['clip'])
    def factor(k): return rng.uniform(*c[k],size=n)
    p=rng.choice(3,n,p=c['priority_prob'])
    mu,sd,lo,hi=np.array(c['flex_distributions'])[p].T
    slack=c['flex']*np.clip(rng.normal(mu,sd),lo,hi)+c['slack_s']
    slack=np.ceil(slack).astype('int64')
    due=d.arrival_time+d.requested_runtime+slack
    low=draw()
    high=low*factor('price_factor')
    fine=draw()
    return pd.DataFrame(dict(due_time=due,deadline=due+slack,min_price=low,max_price=high,
                             penalty=fine,penalty_max=fine*factor('penalty_factor'),
                             penalty_dead=high*factor('default_factor'),priority=p))

def write_trace(name):
    df,info=adapt(name)
    print(name,info,flush=True)
    df.to_csv(OUT/f'{name}.csv.gz',index=False)
    (OUT/f'{name}.json').write_text(json.dumps(info,indent=2))
    # Each seed file joins one to one by row position. Materialize a full schema for inspection.
    c=contracts(df,CFG['seeds'][0],CFG['contract'])
    pd.concat([df,c],axis=1).to_csv(f'data/synthetic/{name}_seed{CFG["seeds"][0]}.csv.gz',index=False)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='*')
    args=parser.parse_args()
    for name in args.names or ['alibaba','seren','kalos','ali_mixed','kestrel']:
        if name=='kestrel' and not any((RAW/file).is_file() for file in ['kestrel.zip','01_Kestrel_GPU_202501.csv']):
            print('Kestrel skipped: missing source'); continue
        write_trace(name)
