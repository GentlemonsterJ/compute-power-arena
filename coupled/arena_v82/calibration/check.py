"""Offline only. Reconstruct shortlisted tie forecasts conditional on pre-bid history."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
import json, argparse
from unittest.mock import patch
import numpy as np
import pandas as pd
from arena_v82 import prices
from arena_v82.diagnostics import audit_path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent/'runs'
def one(p):
    m,o,b=audit_path(p)
    focal=m['target']
    h=pd.read_parquet(p/'announcements.parquet').sort_values('seq')
    assert h.seq.tolist()==list(range(1,len(h)+1))
    q=pd.read_parquet(p/'quotes.parquet').query('public').copy()
    if focal:q=q[q.dc.eq(focal-1)]
    q['dc']+=1
    q=q.merge(b[['job_id','dc','draw_p','won','valid','tie_size']],on=['job_id','dc'],validate='one_to_one')
    events=h.astype(object).where(h.notna(),None).to_dict('records')
    by={a['job_id']:a for a in events}
    space=prices.Prices(int(round(m['tick']*100)))
    original=prices.chance
    rows=[]
    def record(d,exact):
        seen.append(d)
        return original(d,exact)
    with patch.object(prices,'chance',record):
        for r in q.itertuples():
            a=by[r.job_id]
            idx=a['seq']-1
            assert idx==r.market_seen and r.valid==r.n_registered==len(a['registered'])
            args=NS(hours=a['hours'],rules=NS(termination=a['termination']))
            seen=[]
            est=prices.estimate(space,'C',events[max(0,idx-128):idx],r.dc-1,a['now'],args,a['registered'],r.fast_weight)[0]
            k=space.index(r.unit_price)
            assert abs(est[k]-r.win_p)<1e-8
            tie=equal=0.
            for d,w in zip(seen,[r.fast_weight,1-r.fast_weight]):
                gross=w*space.accept[k]
                tie+=gross*(np.prod(d[:,k:].sum(axis=1))-np.prod(d[:,k+1:].sum(axis=1)))
                equal+=gross*np.prod(d[:,k])
            rows.append(dict(window=m['window'],seed=m['seed'],target=focal,seq=idx+1,job_id=r.job_id,
                             dc=r.dc,n=r.valid,p=r.win_p,y=int(r.won),draw=r.draw_p,bid=r.unit_price,
                             tie_p=tie,tie_y=int(0<r.draw_p<1),equal_p=equal,
                             equal_y=int(r.valid>1 and r.draw_p==1/r.valid)))
    y=pd.DataFrame(rows)
    a=h[['seq','job_id']].merge(o,on='job_id',validate='one_to_one')
    a['window']=m['window'];a['seed']=m['seed'];a['target']=focal
    if not focal:
        g=y.groupby('seq')
        a['p_sum']=a.seq.map(g.p.sum()).fillna(0)
        a['winner_n']=a.seq.map(g.y.sum()).fillna(0)
        assert np.array_equal(a.winner_n,a.winner.gt(0))
        assert np.array_equal(a.valid,a.seq.map(g.size()).fillna(0))
        t=y.pivot(index='seq',columns='dc',values='bid').reindex(index=a.seq,columns=[1,2,3,4])
        diff=t.mul(100).round().diff().to_numpy()
        pair=np.isfinite(diff).all(axis=1)
        a['adjacent4']=pair
        a['mean_changed']=pair&(diff.sum(axis=1)!=0)
        a['same_way']=(diff>0).all(axis=1)|(diff<0).all(axis=1)
        a['all_changed']=pair&(diff!=0).all(axis=1)
    return y,a



def summarize(data,tag):
    f=OUT/tag;f.mkdir(exist_ok=True)
    q=pd.concat([r for r,_ in data if len(r)],ignore_index=True)
    o=pd.concat([a for _,a in data],ignore_index=True)
    q.to_parquet(f/'offers.parquet',index=False);o.to_parquet(f/'orders.parquet',index=False)
    ids=['window','seed','target']
    info=[]
    for key,orders in o.groupby(ids):
        t=q[(q.window==key[0])&(q.seed==key[1])&(q.target==key[2])]
        for n in [0,1,2,3,4]:
            a=orders[orders.valid.eq(n)] if n else orders[orders.valid>0]
            b=t[t.n.eq(n)] if n else t
            d=dict(zip(ids,key),n=n,orders=len(a),offers=len(b),pred=b.p.mean(),actual=b.y.mean(),draw=b.draw.mean(),
                    excess_pp=100*(b.p-b.y).mean(),tie_pred=b.tie_p.mean(),tie_obs=b.tie_y.mean(),
                    equal_pred=b.equal_p.mean(),equal_obs=b.equal_y.mean(),brier=((b.p-b.y)**2).mean())
            if tag!='F_model':
                d.update(p_sum=a.p_sum.mean(),winners=a.winner_n.mean(),over_one_pct=100*(a.p_sum>1+1e-9).mean(),
                    same_price_pct=100*a.all_equal.mean() if n==4 else np.nan)
            info.append(d)
    rows=pd.DataFrame(info)
    rows.to_csv(f/'paths.csv',index=False)
    keys=['window','seed','n']
    seed=rows.drop(columns='target').groupby(keys,as_index=False).mean()
    seed.to_csv(f/'by_seed.csv',index=False)
    mean=seed.drop(columns='seed').groupby(['window','n']).mean()
    mean['pooled_orders']=rows.groupby(['window','n']).orders.sum()
    mean['pooled_offers']=rows.groupby(['window','n']).offers.sum()
    mean['seeds_with_offers']=seed.groupby(['window','n']).pred.count()
    mean.to_csv(f/'means.csv')
    if tag!='F_model':
        s=o.groupby(['window','seed'])[['adjacent4','mean_changed','same_way','all_changed']].sum().reset_index()
        s['pct']=100*s.same_way/s.mean_changed.replace(0,np.nan)
        s.to_csv(f/'sync_by_seed.csv',index=False)
        g=s.groupby('window')[['adjacent4','mean_changed','same_way','all_changed']].sum()
        g['pooled_pct']=100*g.same_way/g.mean_changed.replace(0,np.nan)
        g['mean_pct']=s.groupby('window').pct.mean()
        g.to_csv(f/'sync.csv')
        print(g.to_string())
    print(mean.query('n==4 or n==0').round(5).to_string())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag',choices=['E01','F_model','F_self'])
    ap.add_argument('--workers',type=int,default=8)
    a=ap.parse_args()
    k=a.tag!='F_model'
    patterns={'E01':'main/*/*/self/E01','F_model':'rotating/*/*/mixed/F_model_dc*','F_self':'main/*/*/self/F_model'}
    sources=sorted(ROOT.glob(patterns[a.tag]))
    sources=[p for p in sources if (p/'ok.json').exists()]
    assert len(sources)==(20 if k else 80),len(sources)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:result=list(pool.map(one,sources))
    obs=[(q.window.iloc[0],q.seed.iloc[0],q.target.iloc[0]) for _,q in result]
    assert len(set(obs))==len(obs) and {e[1] for e in obs}==set(range(101,106))
    summarize(result,a.tag)
