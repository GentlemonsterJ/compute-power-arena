"""Check which priced orders diverged from the fixed 0.30 control and whether the winner changed."""
import json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from .results import BASE,read

def compare(path):
    parent=path.relative_to(BASE/'runs/A').parent
    fixed=BASE/'controls/fixed'/parent/'constant030'
    m,dc=read(path/'metrics.json')
    f,_=read(fixed/'metrics.json')
    left,right=[read(d/'verified.json') for d in (path,fixed)]
    assert left['verified'] and right['verified']
    key={k:m[k] for k in ('window','seed','layout')}
    def load(table):
        return [pd.read_parquet(d/(table+'.parquet')) for d in (path,fixed)]
    a,b=load('jobs')
    a=a.set_index('job_id');b=b.set_index('job_id')
    pd.testing.assert_frame_equal(a[['arrival','public','actual','due','contract','budget']],b[['arrival','public','actual','due','contract','budget']])
    x,y=[df[df.public].set_index(['job_id','dc']) for df in load('quotes')]
    assert y.unit_price.eq(.30).all()
    deviations=x[x.unit_price!=.30]
    rows=[]
    for (jid,i),z in deviations.iterrows():
        ll=json.loads(z.llm_response)
        item=a.loc[jid];ref=b.loc[jid]
        rows.append(dict(**key,job_id=jid,dc=i+1,hour=z.time,price=z.unit_price,
            top_prob=ll['top_probability'],index=ll['index'],score_gap_vs_030=max(ll['logits'])-ll['logits'][2],
            same_state=(jid,i) in y.index and z.observation==y.loc[(jid,i),'observation'],
            won=item.owner==i,owner=item.owner+1,ref_owner=ref.owner+1,
            winner_changed=item.owner!=ref.owner,paid=item.customer,ref_paid=ref.customer,
            assigned_status=item.status,ref_status=ref.status,expected_if_won=z.expected_margin,
            delta_path_profit=m['profit']-f['profit']))
    summary=dict(**key,public_bids=len(x),non_030=len(deviations),changed_winner=((a.owner!=b.owner)&a.public).sum(),
        changed_start=((abs(a.start-b.start)>1e-8)&(a.arrival>=0)).sum(),delta=m['profit']-f['profit'],
        **{k:left['hashes'][k+'.parquet']==right['hashes'][k+'.parquet'] for k in ('ledger','jobs','bids')})
    return rows,summary
if __name__=='__main__':
    paths=sorted((BASE/'runs/A').glob('*/*/*/llm'))
    assert len(paths)==20
    with ThreadPoolExecutor(max_workers=5) as pool:data=list(pool.map(compare,paths))
    rec=pd.DataFrame([r for rows,_ in data for r in rows])
    exp=pd.DataFrame([t for rows,t in data])
    dest=BASE/'controls/fixed'
    rec.to_csv(dest/'deviations.csv',index=False)
    exp.to_csv(dest/'comparison.csv',index=False)
    print(rec.to_string(index=False))
    print(exp.groupby('window')[['public_bids','non_030','changed_winner','changed_start','ledger','bids']].sum())
