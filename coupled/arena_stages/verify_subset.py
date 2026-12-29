"""Independently replay one seed per dataset and stage against exported logs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,os,sys
import pandas as pd
import numpy as np
from evolve import taskpath,execute
from stats import MAIN
from score import score

def replay(v):
    tag,ds,off,base=v
    cfg=json.loads((Path(tag[:2])/'config.json').read_text())[tag]
    p=taskpath(tag,ds,off,101)
    q=base/p.relative_to(Path.cwd())
    assert q.resolve()!=p.resolve() and not (p/'ok.json').exists()
    execute((tag,cfg,ds,off,101,False))
    score(p/'ok.json')
    a,b=[json.loads((z/'metrics.json').read_text()) for z in [p,q]]
    assert set(a)==set(b)
    for k in a:
        if k=='runtime':continue
        if isinstance(a[k],(float,int)):
            assert np.isclose(a[k],b[k],1.e-10,1.e-8),(k,a[k],b[k])
        else:assert a[k]==b[k],k
    a,b=[pd.read_parquet(z/'jobs.parquet') for z in [p,q]]
    # The only new state column in the first two versions is optional.
    schema='same'
    if 'stopped' not in b and tag in MAIN[:2]:
        assert a.stopped.isna().all()
        a=a.drop(columns='stopped')
        schema='legacy_without_stopped'
    pd.testing.assert_frame_equal(a[b.columns],b,atol=1.e-9,rtol=0)
    assert set(a)==set(b)
    return dict(tag=tag,dataset=ds,offset=off,seed=101,jobs_with_prelude=len(a),schema=schema,match=True)

if __name__=='__main__':
    base=Path(sys.argv[1]).resolve()
    jobs=[(t,d,o,base) for t in MAIN for d,o in [('kestrel',288),('alibaba',2160)]]
    with ProcessPoolExecutor(int(os.environ.get('WORKERS',8))) as pool:
        audit=pd.DataFrame(pool.map(replay,jobs))
    print(audit.to_string(index=False))
    audit.to_csv('summary/independent_replay.csv',index=False)

