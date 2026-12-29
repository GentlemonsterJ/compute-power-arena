"""Re-score real, archived V7/V8.2 public views, not actual live orders."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, json, hashlib
import numpy as np
import pandas as pd
from arena_v7.llm_client import choose,prompt,PROTOCOL

HERE=Path(__file__).resolve().parent
GRID=[i/10 for i in range(1,16)]

def requests(path,per_file):
    q=pd.read_parquet(path)
    z=q[q.public & q.llm_response.notna()].sort_values(['time','job_id','dc'])
    for pos in np.linspace(0,len(z)-1,min(len(z),per_file),dtype=int):
        r=z.iloc[pos]; state=json.loads(r.observation); response=json.loads(r.llm_response)
        assert response['protocol']==PROTOCOL and response['model']=='Qwen3.5-2B'
        assert response['engine']=='fla-0.6.2'
        text=prompt('public_price',state,GRID)
        assert hashlib.sha256(text.encode()).hexdigest()==response['prompt_sha256']
        assert GRID[response['index']]==r.unit_price
        for name,grid in [('ascending',GRID),('descending',GRID[::-1]),('rotate5',GRID[5:]+GRID[:5])]:
            yield (path,r,state,response,name,grid)

def check(row):
    path,r,state,old,name,grid=row
    z=choose('public_price',state,grid)
    assert z['model']==old['model'] and z['protocol']==old['protocol'] and z['engine']==old['engine']
    assert abs(sum(z['probabilities'])-1)<1e-6
    exact=column_delta=None
    if name=='ascending':
        assert z['prompt_sha256']==old['prompt_sha256']
        exact=z['index']==old['index']
        column_delta=float(np.abs(np.array(z['logits'])-np.array(old['logits'])).max())
    return dict(archive=str(path),job=r.job_id,dc=int(r.dc)+1,hour=r.time,order=name,original=r.unit_price,
        original_idx=old['index'],idx=z['index'],price=grid[z['index']],top=z['top_probability'],prompt_sha256=z['prompt_sha256'],
        repeat_same=exact,max_abs_logit_diff=column_delta,engine=z['engine'],tokens=z['tokens'],model=z['model'])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--offline',action='store_true')
    ap.add_argument('--each',type=int,default=16)
    ap.add_argument('--save',default='reference.csv')
    ap.add_argument('--glob',default='arena_v7/runs/A/*/*/103/llm/quotes.parquet')
    args=ap.parse_args()
    tasks=[z for p in sorted(Path('.').glob(args.glob)) for z in requests(p,args.each)]
    assert tasks
    print('number of visible state/choice sets',len(tasks),flush=True)
    if not args.offline:
        with ThreadPoolExecutor(max_workers=16) as pool: t=pd.DataFrame(pool.map(check,tasks))
        t.to_csv(HERE/args.save,index=False)
        print(t.groupby(['order','idx','price']).size().to_string())
        same=t.query("order=='ascending'")
        print('same archive action',same.repeat_same.sum(),len(same),'largest absolute logit shift',same.max_abs_logit_diff.max())
