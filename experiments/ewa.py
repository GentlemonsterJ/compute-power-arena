"""EWA adaptation on the frozen five-v1 contracts. The baseline directory is read-only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
import argparse, json, subprocess, shutil, hashlib
import multiprocessing as mp
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from experiments.five import SPEC,CFG,INPUT,sha,dump
from src.data_adapter.prepare import contracts
from src.metrics.five import require,evaluate

C=json.loads(Path('configs/ewa.json').read_text())
B=Path(C['baseline'])
ROOT=Path(C['out'])
TAB=Path('tables/ewa')
FIG=Path('figures/ewa')
BIN=Path('build/market_ewa')
V=C['validation']
COEF=np.array(C['coefficients'])
ROLES={**{tag+str(i):bit*i+'E'+bit*(3-i) for tag,bit in [('R','0'),('G','1')] for i in range(4)},'ALL':'EEEE'}
RUNS={f'd{round(d*10)}_{role}':(d,role) for d in C['deltas'] for role in ROLES}
FIELDS='row_id round dc decision seen_updates update bid_s feedback_s choice coefficient market_price bid expected_penalty winner clearing_price realized cumulative N uniform p_selected p_max lambda_bid lambda_after'.split()
def names(prefix):
    return [f'{prefix}{i}' for i in range(len(COEF))]
def times(name):
    end=SPEC['datasets'][name]['window_hours']*3600
    return int(end*V['window_start_fraction']),int(end*V['window_end_fraction']),end

def state_log(path,delta):
    fields=FIELDS+names('A')+names('P')+(names('alt') if delta else [])
    a=np.fromfile(path,dtype='=f8').reshape(-1,len(fields))
    df=pd.DataFrame(a,columns=fields)
    for key in ['row_id','round','dc','decision','seen_updates','update','choice','winner']:
        df[key]=df[key].astype('int32')
    return df

def probabilities_at_decisions(log,dc):
    """Bid-time probabilities. An update sequence need not be the decision sequence."""
    b=log[log.dc==dc].sort_values('update')
    x=np.vstack([np.full(len(COEF),C['initial_attraction']),b[names('A')].values])[b.seen_updates.values]
    w=np.exp((x-x.max(axis=1,keepdims=True))*b.lambda_bid.values[:,None])
    return pd.DataFrame(w/w.sum(axis=1,keepdims=True),index=b.index,columns=names('preP')).sort_index()

def write_input(orders,path):
    orders.rename(columns={'penalty_base':'penalty'})[INPUT].to_csv(path,index=False,header=False,sep=' ',float_format='%.17g')

def invoke(tmp,name,seed,roles,d,lamb,pilot=False):
    start,stop,end=times(name)
    params=[roles,C['rho'],C['phi'],d,C['initial_attraction'],C['initial_experience'],C['lambda_initial'],
            lamb,start if pilot else stop,stop if pilot else 0,len(COEF),*COEF]
    (tmp/'params').write_text(' '.join(map(str,params)))
    subprocess.run([BIN,tmp/'orders',B/name/'environment.txt','ewa',str(seed),tmp/'out','--ledger',str(end),tmp/'params',tmp/'feedback'],check=True)
    return state_log(tmp/'feedback',d)

def pilots(pair):
    name,seed=pair
    start,stop,end=times(name)
    base=pd.read_parquet(B/name/'inputs/101.parquet',use_threads=False)
    columns='row_id job_id arrival_time gpu_type gpu_count cpu_count actual_runtime requested_runtime forecast sku'.split()
    r=base.loc[base.arrival_time<stop,columns].reset_index(drop=True)
    # Pilot contracts are generated only on the prefix and use held-out pilot seeds.
    q=pd.concat([r,contracts(r,seed,CFG['contract'])],axis=1)
    rows=[]
    with TemporaryDirectory() as work:
        tmp=Path(work);write_input(q,tmp/'orders')
        for role in V['roles']:
            for lamb in V['lambda_grid']:
                log=invoke(tmp,name,seed,ROLES[role],0,lamb,True)
                x=log[log.bid_s>=start]
                require(len(x)>0 and (x.feedback_s<stop).all(),'empty validation or future outcome')
                rows.append(dict(dataset=name,seed=seed,role=role,intensity=lamb,validation_start_s=start,stop_s=stop,
                    prefix=len(r),n_feedback=len(x),benefits=x.realized.sum()/ROLES[role].count('E'),
                    saturated=(x.p_max>=V['saturation']).mean(),mean_max=x.p_max.mean()))
    return rows

def validate(workers):
    ROOT.mkdir(parents=True,exist_ok=True)
    require(json.loads((B/'protocol.json').read_text())['protocol']==SPEC,'baseline protocol mismatch')
    require(set(SPEC['seeds']).isdisjoint(V['seeds']),'pilot seed reused')
    for name,cfg in SPEC['datasets'].items():
        env=json.loads((B/name/'environment.json').read_text())
        require(env['config']==cfg and env['trace']['selected']==cfg['orders'],'wrong sample')
        for f,h in env['raw_sha256'].items(): require(sha(Path('data/raw')/f)==h,'raw hash')
        require(sha(B/name/'environment.txt')==env['environment_sha256'],'environment hash')
    with ProcessPoolExecutor(min(workers,8),mp_context=mp.get_context('spawn')) as pool:
        groups=pool.map(pilots,[(name,s) for name in SPEC['datasets'] for s in V['seeds']])
        df=pd.DataFrame(x for block in groups for x in block)
    df.to_csv(ROOT/'validation_runs.csv',index=False)
    avg=df.groupby(['dataset','intensity'],as_index=False)[['benefits','saturated','mean_max']].mean()
    chosen={}
    for n in SPEC['datasets']:
        a=avg[(avg.dataset==n)&(avg.saturated<=V['max_saturated_share'])]
        require(len(a)>0,'all candidates saturated')
        chosen[n]=float(a.sort_values(['benefits','intensity'],ascending=[False,True]).iloc[0].intensity)
    avg['chosen']=avg.intensity==avg.dataset.map(chosen)
    print(avg.to_string(index=False),flush=True)
    avg.to_csv(ROOT/'validation.csv',index=False)
    dump(dict(values=chosen,config_sha256=sha(Path('configs/ewa.json')),engine_sha256=sha(BIN)),ROOT/'freeze.json')

def store_table(df,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    tab=pa.Table.from_pandas(df,preserve_index=False)
    pq.write_table(tab,path,compression='zstd',compression_level=2,use_dictionary=[c for c in df if df[c].dtype.kind!='f'],use_byte_stream_split=True)

def run_pair(params):
    name,seed,lamb,fixed=params
    base=B/name
    out=ROOT/name
    inp=base/f'inputs/{seed}.parquet'
    orders=pd.read_parquet(inp,use_threads=False)
    cfg=SPEC['datasets'][name]
    cap=[cfg['gpu_per_center']]*4
    start,stop,end=times(name)
    require(len(orders)==cfg['orders'] and sha(inp)==fixed['input_sha256'],'frozen contract')
    require(sha(base/'environment.txt')==fixed['environment_sha256'] and fixed['horizon_s']==end and fixed['physical_gpus']==sum(cap),'fixed conditions')
    cs,ss,ms=[],[],[]
    with TemporaryDirectory() as work:
        tmp=Path(work)
        write_input(orders,tmp/'orders')
        require(sha(tmp/'orders')==fixed['jobs_sha256'],'job file differs from historical run')
        for method,(delta,role) in RUNS.items():
            roles=ROLES[role]
            key=dict(dataset=name,seed=seed,method=method)
            learn=invoke(tmp,name,seed,roles,delta,lamb)
            log=pd.read_csv(tmp/'out',float_precision='round_trip')
            log.insert(1,'job_id',orders.job_id)
            centers,system=evaluate(orders,log,cap,end)
            cs.extend({**key,**c} for c in centers)
            ss.append({**key,**system})
            for k in ['arrival_time','due_time','deadline','gpu_count']:
                log[k]=orders[k]
            for k,v in key.items():log[k]=v
            path=out/'orders'/str(seed)/(method+'.parquet')
            store_table(log,path)
            learn_path=out/'learning'/str(seed)/(method+'.parquet')
            store_table(learn,learn_path)
            ms.append(dict(**key,**fixed,roles=roles,delta=delta,lambda_after= lamb,lambda_switch_s=stop,
                     log_sha256=sha(path),learning_sha256=sha(learn_path),eligible=len(learn),attempts=int(log.attempts.sum())))
    print(name,seed,'finished',len(ms),'markets',flush=True)
    return cs,ss,ms

def campaign(workers):
    frozen=json.loads((ROOT/'freeze.json').read_text())
    require(frozen['config_sha256']==sha(Path('configs/ewa.json')) and frozen['engine_sha256']==sha(BIN),'repeat pilot after config/engine change')
    original=pd.read_csv(B/'manifest.csv',dtype={'method':str})
    require(json.loads((B/'audit.json').read_text())['status']=='PASS','baseline not verified')
    (ROOT/'audit.json').unlink(missing_ok=True)
    jobs=[]
    for name in SPEC['datasets']:
        for seed in SPEC['seeds']:
            mi=original[(original.dataset==name)&(original.seed==seed)]
            frozen_fields=['input_sha256','jobs_sha256','environment_sha256','physical_gpus','horizon_s','auction']
            require(len(mi)==len(SPEC['methods']) and mi[frozen_fields].nunique().max()==1 and mi.auction.eq('reverse_vickrey').all(),'invalid source condition')
            jobs.append((name,seed,frozen['values'][name],mi.iloc[0][frozen_fields].to_dict()))
    with ProcessPoolExecutor(min(workers,len(jobs)),mp_context=mp.get_context('spawn')) as pool:
        results=list(pool.map(run_pair,jobs))
    for j,f in enumerate(['centers','system','manifest']):
        t=pd.DataFrame(row for g in results for row in g[j])
        t.to_csv(ROOT/(f+'.csv'),index=False,na_rep='NA')
    dump(dict(config=C,baseline=SPEC,baseline_manifest=sha(B/'manifest.csv'),baseline_centers=sha(B/'centers.csv'),
              baseline_system=sha(B/'system.csv'),methods=RUNS,roles=ROLES,frozen=frozen),ROOT/'protocol.json')
    print(len(t),'markets',int(t.eligible.sum()),'feedback records',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['validate','run','all'],default='all',nargs='?')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.stage!='run': validate(args.workers)
    if args.stage!='validate': campaign(args.workers)
