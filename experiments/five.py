"""Run paired, fixed-window markets. All registered policies use the same engine."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, hashlib, json, os, re, subprocess
import numpy as np
import pandas as pd
from src.data_adapter.prepare import adapt, contracts, CFG
from experiments.gpu import write_env
from src.metrics.five import evaluate, require

SPEC=json.loads(Path('configs/five_metrics.json').read_text())
ROOT=Path('results/five_metrics')
TABLES=Path('tables/five_metrics')
INPUT='sku gpu_count cpu_count arrival_time forecast due_time deadline min_price max_price penalty penalty_max penalty_dead actual_runtime'.split()
RAW={'kestrel':['01_Kestrel_GPU_202501.csv'],'alibaba':['job_info_df.csv','node_info_df.csv']}
BINARY=Path('build/market')

def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def dump(obj,file):
    file.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')

def prepare(name,cfg):
    base=ROOT/name
    base.mkdir(parents=True,exist_ok=True)
    (base/'inputs').mkdir(exist_ok=True)
    hashes={Path(line.split()[1]).name:line.split()[0] for line in Path('configs/sha256.txt').read_text().splitlines() if len(line.split())==2}
    raw={k:sha(Path('data/raw')/k) for k in RAW[name]}
    require(all(raw[k]==hashes[k] for k in raw),'trace hash changed')
    trace,info=adapt(name)
    require(len(trace)==cfg['orders'],'arrival count changed')
    trace['row_id']=np.arange(len(trace))
    trace['sku']=trace.gpu_type.map(list(CFG['capacity_per_dc'][name]).index)
    trace['arrival_time']-=info['arrival_start']
    res,_=write_env(base/'environment.txt',name,SPEC['scenario'])
    require(len(res)==4 and all(r['installed']==cfg['gpu_per_center'] and r['reserved']==0 for r in res),'unexpected physical fleet')
    highest=0
    for seed in SPEC['seeds']:
        data=pd.concat([trace,contracts(trace,seed,CFG['contract'])],axis=1)
        highest=max(highest,float(data.deadline.max()))
        # Separate the contract rate from the ledger's realized penalty.
        data.rename(columns={'penalty':'penalty_base'}).to_parquet(base/f'inputs/{seed}.parquet',compression='zstd',index=False)
    require(int(highest//3600)+1==cfg['window_hours'],'check the fixed window before any simulation')
    dump(dict(config=cfg,trace=info,resources=res,raw_sha256=raw,max_deadline_s=highest,
              environment_sha256=sha(base/'environment.txt'),initial_state='empty',time_origin=info['arrival_start']),
         base/'environment.json')
    print(name,len(trace),'orders, latest deadline',highest,'cutoff',cfg['window_hours']*3600,flush=True)

def run(pair):
    name,seed=pair
    cfg=SPEC['datasets'][name]
    base=ROOT/name
    inp=base/f'inputs/{seed}.parquet'
    env=base/'environment.txt'
    orders=pd.read_parquet(inp)
    out=base/'orders'/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    horizon=cfg['window_hours']*3600
    centers,market,manifest=[],[],[]
    with TemporaryDirectory() as work:
        jobs=Path(work)/'input'
        csv=Path(work)/'ledger.csv'
        orders.rename(columns={'penalty_base':'penalty'})[INPUT].to_csv(jobs,index=False,header=False,sep=' ',float_format='%.17g')
        fixed=dict(input_sha256=sha(inp),jobs_sha256=sha(jobs),environment_sha256=sha(env),
                   horizon_s=horizon,physical_gpus=4*cfg['gpu_per_center'],auction=SPEC['mechanism'])
        for method in SPEC['methods']:
            key=dict(dataset=name,seed=seed,method=method)
            subprocess.run([BINARY,jobs,env,method,str(seed),csv,'--ledger',str(horizon)],check=True)
            log=pd.read_csv(csv,float_precision='round_trip')
            log.insert(1,'job_id',orders.job_id)
            cs,system=evaluate(orders,log,[cfg['gpu_per_center']]*4,horizon)
            centers.extend({**key,**c} for c in cs)
            market.append({**key,**system})
            # Core timing and identity columns are also present in each outcome file.
            for k in ['arrival_time','due_time','deadline','gpu_count']:
                log[k]=orders[k]
            for k,v in key.items():
                log[k]=v
            file=out/f'{method}.parquet'
            log.to_parquet(file,index=False,compression='zstd',compression_level=5)
            manifest.append({**key,**fixed,'log_sha256':sha(file)})
        require(sha(jobs)==fixed['jobs_sha256'] and sha(env)==fixed['environment_sha256'],'inputs changed during run')
    return centers,market,manifest

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=min(os.cpu_count() or 1,12))
    args=parser.parse_args()
    require(SPEC['mechanism']=='reverse_vickrey' and SPEC['scenario']=='medium','unsupported protocol')
    require(len(set(SPEC['seeds']))==len(SPEC['seeds'])>0,'invalid seeds')
    require(all(re.fullmatch('[a-zA-Z0-9_-]+',key) for key in SPEC['methods']) and
            len(set(SPEC['methods'].values()))==len(SPEC['methods'])>0,'invalid method registry')
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/'audit.json').unlink(missing_ok=True)
    for name,cfg in SPEC['datasets'].items():
        prepare(name,cfg)
    pairs=[(name,seed) for name in SPEC['datasets'] for seed in SPEC['seeds']]
    with ProcessPoolExecutor(min(args.workers,len(pairs))) as pool:
        outputs=list(pool.map(run,pairs))
    for i,filename in enumerate(['centers','system','manifest']):
        df=pd.DataFrame(row for group in outputs for row in group[i])
        df.to_csv(ROOT/f'{filename}.csv',index=False,na_rep='NA')
        print(filename,len(df),'rows',flush=True)
    dump(dict(protocol=SPEC,engine_sha256=sha(BINARY),gpu_sha256=sha(Path('configs/gpu.json'))),ROOT/'protocol.json')

if __name__=='__main__':
    main()
