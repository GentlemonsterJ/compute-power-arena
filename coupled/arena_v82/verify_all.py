"""Independent verifications over all saved trajectories, not used by policies."""
import argparse,hashlib,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(p):
    f=p.parent
    z=json.loads(p.read_text())
    m=z['metrics']
    c=z['cert']['audit8']
    assert z['hours']==168 and c['verified'] and z['cert']['verified'],f
    assert m['measured_after_pct']==0 and c['max_actual_loading_pct']<=100.000001
    assert max(c[k] for k in ['max_cash_error_aud','max_gpu_h_error','max_balance_error_mw'])<1e-7
    for name,h in z['source'].items():
        assert sha(ROOT/('controlled.py' if name=='controlled' else name))==h,(f,name)
    for name,h in z['v8'].items():assert sha(ROOT.parent/'arena_v8'/name)==h,(f,name)
    found={k.name:sha(k) for k in f.glob('*.parquet')}
    if 'checksums' in z:
        assert found==z['checksums'] and len(found)==12,f
    else:
        assert len(found)==10 and m['opp'] in ('raise','flat')
        # Controlled group keeps its own logs. Validate membership and settlement again.
        from .diagnostics import audit_path
        a,_,_=audit_path(f)
        assert a['award_n']==m['awarded']
    assert len(z['centers'])==4 and abs(sum(t['profit'] for t in z['centers'])-m['profit_total'])<1e-7
    if m['target']:
        assert abs(z['centers'][m['target']-1]['profit']-m['focal_profit'])<1e-7
    ids=['job_id','arrival','actual','public','budget','frozen_owner','due','hard','contract','est','reserve']
    t=pd.read_parquet(f/'jobs.parquet',columns=ids,use_threads=False)
    assert not t.job_id.duplicated().any()
    return {**{k:m[k] for k in ['window','seed','target','arm','opp','layout','jobs','public_n','public_bids','awarded']},
            'inputs':hashlib.sha256(pd.util.hash_pandas_object(t,index=False).to_numpy().tobytes()).hexdigest(),
            'folder':str(f.relative_to(ROOT)),'tables':len(found),'file_hash':hashlib.sha256(json.dumps(found,sort_keys=True).encode()).hexdigest(),
            **{k:c[k] for k in ['max_cash_error_aud','max_gpu_h_error','max_balance_error_mw','max_actual_loading_pct']}}
def check(g,workers):
    exp={'main':720,'rotating':640,'controlled':320}[g]
    base=ROOT/('controlled/main' if g=='controlled' else 'runs/'+g)
    fs=sorted(base.glob('*/*/*/*/ok.json'))
    assert len(fs)==exp,(g,len(fs))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        r=pd.DataFrame(pool.map(verify,fs))
    assert not r.duplicated(['window','seed','target','arm','opp']).any()
    assert r.groupby(['window','seed']).inputs.nunique().max()==1
    out=ROOT/'results'/('verified_'+g+'.csv')
    if out.exists():pd.testing.assert_frame_equal(r,pd.read_csv(out),check_dtype=False)
    else:r.to_csv(out,index=False)
    print(g,len(r),r[['public_n','public_bids','tables']].sum().to_dict(),flush=True)
def merge():
    r=pd.concat([pd.read_csv(ROOT/'results'/('verified_'+g+'.csv')).assign(suite=g) for g in ['main','rotating','controlled']])
    y=r.groupby(['window','seed'])
    assert len(r)==1680 and len(y)==20 and y.inputs.nunique().max()==1 and y.size().min()==84
    r.to_csv(ROOT/'results/all_verified.csv',index=False)
    print(r.filter(regex='max_').max().to_string(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+');p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    for g in a.groups:
        if g=='merge':merge()
        else:check(g,a.workers)
