"""Unilateral pricing deviations, with frozen D arrivals and balanced GPU layouts."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from .run import HERE, v, alternatives, layout_in_worker, digest, dump, FROZEN

def profile(arm):
    own, _, target = arm.partition('_dc')
    assert own in ('park', 'fp') and target in ('1','2','3','4')
    other = 'park' if own == 'fp' else 'fp'
    return [own if (i + 1) == int(target) else other for i in range(4)]

def replay(task):
    ds, off, seed, layout, arm, out, hours = task
    item = alternatives(ds, off)[layout]
    default = v.arm_methods
    try:
        v.arm_methods = profile
        with layout_in_worker(ds, off, item) as (hw, cpu):
            m, c = v.one(ds, off, seed, 'full', arm, out/layout, hours)
            np.testing.assert_array_equal([r['gpus'] for r in c], hw[2])
            np.testing.assert_array_equal([r['cpus'] for r in c], cpu)
    finally:
        v.arm_methods = default
    base = Path(layout)/'full'/f'{ds}_{off}'/str(seed)
    dest = out/base/arm
    meta = json.loads((dest/'verified.json').read_text())
    assert meta['verified'] and meta['policies'] == profile(arm)
    if hours == 168:
        control = HERE/'data'/base/('park' if arm.startswith('fp_') else 'fp')
        old = json.loads((control/'verified.json').read_text())
        assert old['verified'] and old['inputs'] == meta['inputs'] and old['rights']==meta['rights']
        assert digest(control/'jobs.parquet') == old['hashes']['jobs.parquet']
        pd.testing.assert_frame_equal(pd.read_parquet(control/'jobs.parquet',columns=FROZEN),
                                      pd.read_parquet(dest/'jobs.parquet',columns=FROZEN), check_exact=True)
    for row in [m,*c]:
        row.update(layout=layout)
    return m,c

def run():
    p=argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--workers',type=int,default=26)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    arms=[f'{s}_dc{i}' for s in ('park','fp') for i in range(1,5)]
    hours=12 if a.smoke else 168
    tasks=[]
    for ds,offs in v.CFG['windows'].items():
        for off in offs[:1] if a.smoke else offs:
            layouts=[k for k,info in alternatives(ds,off).items() if info['balanced']]
            for layout in layouts[:1] if a.smoke else layouts:
                for seed in [101] if a.smoke else v.CFG['seeds']:
                    for arm in arms[::4] if a.smoke else arms:
                        tasks.append((ds,off,seed,layout,arm,out,hours))
    dump(out/'design.json',dict(arms={arm:profile(arm) for arm in arms},stage='full', base=v.CFG,
        hours=hours,layouts='balanced only', pricing=v.PRICES, rules=v.CONFIG, controls=str(HERE/'data'),
        scenarios=len(tasks), thresholds_AUD=[0,1,5,10],tol=1e-7, sha256=digest(Path(__file__)),
        base_sha256=digest(v.HERE/'run.py'),balanced_config_sha256=digest(HERE/'data/config.json')))
    t=time.monotonic()
    market=[];centers=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs=[pool.submit(replay,task) for task in tasks]
        for f in as_completed(fs):
            m,c=f.result()
            market.append(m);centers.extend(c)
            if len(market)%50==0:print(len(market),'/',len(fs),round(time.monotonic()-t,1),flush=True)
    for n,rows in [('market',market),('centers',centers)]:
        idx=['window','layout','seed','arm']+(['dc'] if n=='centers' else [])
        table=pd.DataFrame(rows).sort_values(idx)
        assert not table.duplicated(idx).any()
        table.to_csv(out/(n+'.csv'),index=False)
    print('PASS',len(market),'mixed profiles')
if __name__ == '__main__':
    run()
