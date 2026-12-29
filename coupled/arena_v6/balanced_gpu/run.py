"""Balanced hardware under the existing V6 full policy. No V5/V6 source changes."""
import argparse
import itertools
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import contextmanager

import pandas as pd
import numpy as np
from arena_v6 import run as v
from arena_v4.inputs import hardware,cpu_capacity,MODEL,SITES
from arena_v4.run import dump,digest
from gridbench import Grid
from arena_v5.analyze import W
from arena_v5.recent.report import FROZEN

HERE=Path(__file__).resolve().parent
ARCH=HERE.parent/'archive'
def alternatives(ds,off):
    raw=tuple(map(int,hardware(ds,off)[2]))
    n=sum(raw)
    base,left=divmod(n,4)
    sets=[tuple(base+int(i in subset) for i in range(4)) for subset in itertools.combinations(range(4),left)]
    strict=((n+3)//4,)*4
    layouts={}
    for x in [raw,*sets,strict]:
        layout='cards_'+'_'.join(map(str,x))
        layouts[layout]=dict(gpu=x,original=x==raw,balanced=x in sets,strict=x==strict,lock_cpu=False)
    if ds=='kestrel':
        for x in sets:
            layouts['cpu_fixed_'+'_'.join(map(str,x))]=dict(gpu=x,original=False,balanced=False,strict=False,lock_cpu=True)
    return layouts

def equipment(ds,off,caps):
    old=hardware(ds,off)
    cap=np.array(caps,dtype=int)
    assert cap.shape==(4,) and min(cap)>0
    idle=np.asarray(SITES['pue'])*cap*(MODEL[ds]['idle_gpu_kW']+np.asarray(SITES['fixed_w'])/1000)/1000
    if np.array_equal(cap,old[2]):
        np.testing.assert_array_equal(idle,old[0])
    return idle,old[1].copy(),cap

@contextmanager
def layout_in_worker(ds,off,layout):
    # Each worker owns its runner for the duration of one path, restored on exceptions.
    previous=v.hardware,v.cpu_capacity
    hw=equipment(ds,off,layout['gpu'])
    cpu=cpu_capacity(hardware(ds,off)[2] if layout['lock_cpu'] else hw[2])
    def get_site(dataset,offset):
        assert (dataset,offset)==(ds,off)
        return hw
    def get_cpu(cap):
        np.testing.assert_array_equal(cap,hw[2])
        return cpu
    v.hardware,v.cpu_capacity=get_site,get_cpu
    try:
        yield hw,cpu
    finally:
        v.hardware,v.cpu_capacity=previous

def job(arg):
    ds,off,seed,layout,arm,path,hours=arg
    item=alternatives(ds,off)[layout]
    with layout_in_worker(ds,off,item) as (hw,cpu):
        m,c=v.one(ds,off,seed,'full',arm,path/layout,hours)
        np.testing.assert_array_equal([q['gpus'] for q in c],hw[2])
        np.testing.assert_array_equal([q['cpus'] for q in c],cpu)
        rel=Path('full')/f'{ds}_{off}'/str(seed)/arm
        out=path/layout/rel
        verified=json.loads((out/'verified.json').read_text())
        assert verified['verified'] and m['measured_after_pct']==0
        if hours==168:
            old=ARCH/rel
            chk=json.loads((old/'verified.json').read_text())
            assert chk['verified'] and chk['inputs']==verified['inputs']
            assert digest(old/'jobs.parquet')==chk['hashes']['jobs.parquet']
            base=pd.read_parquet(old/'jobs.parquet',columns=FROZEN)
            current=pd.read_parquet(out/'jobs.parquet',columns=FROZEN)
            pd.testing.assert_frame_equal(base,current,check_exact=True)
            if item['original']:
                assert verified['hashes']==chk['hashes'] and verified['trace_hashes']==chk['trace_hashes']
        m.update(layout=layout,site_gap=max(s['gpu_util'] for s in c)-min(s['gpu_util'] for s in c),
                 capacity_h=168*sum(item['gpu']),mean_util_pct=m['gpu_util'],
                 workload_ratio=100*m['reference_h']/(hours*sum(item['gpu'])))
        m['capacity_h']=hours*sum(item['gpu'])
        m['busy_h']=m['gpu_util']*m['capacity_h']/100
        m['supply_per_dc']=sum(item['gpu'])/4
        m['trade_pct']=100*m['trades']/m['jobs']
        m['matched_v6']=int(item['original'] and hours==168)
        for q in c:q['layout']=layout
        return m,c

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=24)
    parser.add_argument('--smoke',action='store_true')
    a=parser.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    seeds=[101] if a.smoke else v.CFG['seeds']
    arms=['park'] if a.smoke else v.CONFIG['pricing']
    hours=12 if a.smoke else 168
    jobs=[];layouts=[]
    for ds,offs in v.CFG['windows'].items():
        for off in offs:
            for layout,item in alternatives(ds,off).items():
                with layout_in_worker(ds,off,item) as (hw,cpu):
                    grid=Grid(*hw)
                    layouts.append(dict(window=W[off],layout=layout,**item,cpu=cpu.tolist(),
                         buses=grid.spec['buses'],shared_mw=grid.shared,firm_mw=grid.firm.tolist(),
                         beta=hw[1].tolist(),idle_mw=hw[0].tolist()))
                jobs.extend((ds,off,s,layout,arm,out,hours) for s in seeds for arm in arms)
    dump(out/'config.json',dict(windows=v.CFG['windows'],config=v.CONFIG,base=dict(v.CFG,hours=hours),prices=v.PRICES,
         seeds=seeds,arms=arms,layouts=layouts,source_digest=digest(HERE/'run.py'),
         v6_manifest_sha256=digest(ARCH/'config.json'),runner_sha256=digest(v.HERE/'run.py')))
    pd.DataFrame(layouts).to_csv(out/'layouts.csv',index=False)
    rows=[]; sites=[]
    start=time.monotonic()
    with ProcessPoolExecutor(a.workers) as p:
        futures={p.submit(job,j):j for j in jobs}
        for fut in as_completed(futures):
            m,c=fut.result();rows.append(m);sites.extend(c)
            if len(rows)%50==0: print(len(rows),'/',len(jobs),round(time.monotonic()-start,1),flush=True)
    for name,x in [('market',rows),('centers',sites)]:
        idx=['window','seed','layout','arm']+(['dc'] if name=='centers' else [])
        d=pd.DataFrame(x).sort_values(idx)
        assert not d.duplicated(idx).any()
        d.to_csv(out/(name+'.csv'),index=False)
    print('PASS',len(rows),'replays,',sum(r['matched_v6'] for r in rows),'exact V6 controls')
if __name__=='__main__':
    main()
