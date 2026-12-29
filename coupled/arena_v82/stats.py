"""Paired analysis of all V8.2 endpoints. Inference is conditional on the window."""
import argparse, json, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
CFG=json.loads((ROOT/'settings.json').read_text())
WINDOW=['Kestrel W1','Kestrel W2','Alibaba W1','Alibaba W2']
ACT=['F_'+a for a in CFG['f_arms']]
COLS=('profit focal_profit rival_profit delivery_cost coverage gpu_util peak planned_overload ontime public_margin '
      'public_rev public_fine public_electricity awarded deal_price mean_bid public_bid_h electricity fines local_rev '
      'multi_pct award_pct public_n public_bids public_multi no_registration above_budget modal_share '
      'four_equal_pct four_n tie_multi_pct comp_gain10_pct comp_gain comp_ev comp_pressure win_seen win_hat brier '
      'excess_pp mean_opportunity old_opportunity avoided effect_cent_pct replan_pct actual_win').split()
ID=['window','seed','arm','opp','target']
def save(t,n):
    t.to_csv(OUT/(n+'.csv'),index=False)
    return t
def read(f):
    z=json.loads(f.read_text());m=z['metrics']; checks=z['cert']['audit8']
    assert z['hours']==168 and z['cert']['verified'] and checks['verified']
    if m['arm']=='A10':assert z['parity']
    for file,d in z['source'].items():assert HASHES[file]==d,file
    for file,d in z['v8'].items():assert OLDHASH[file]==d,file
    assert m['measured_after_pct']==0 and checks['max_actual_loading_pct']<=100.000001
    assert max(checks[k] for k in ['max_cash_error_aud','max_gpu_h_error','max_balance_error_mw'])<1e-7
    return dict(**m,**checks,stage=z['stage'],tick=z['tick'],elapsed=z['seconds'],path=str(f.parent.relative_to(ROOT))),z['centers']
def hashes(base):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in base.glob('*') if p.suffix in ('.py','.json')}
HASHES=hashes(ROOT)
OLDHASH=hashes(ROOT.parent/'arena_v8')

def interval(d):
    out=[]
    for (w,c),z in d.groupby(['window','contrast']):
        assert z.seed.nunique()==len(z)==5
        for col in COLS:
            v=z[col].dropna()
            h=2.7764451051977987*v.std()/np.sqrt(5) if len(v)==5 else np.nan
            out.append(dict(window=w,contrast=c,metric=col,n=len(v),mean=v.mean(),sd=v.std(),
                            low=v.mean()-h,high=v.mean()+h))
    return pd.DataFrame(out)
def contrasts(mixed):
    tick=[f'{i:02d}' for i in CFG['ticks_cents']]
    if not mixed:
        for s in tick:
            for a,b in [('B','A'),('C','B'),('D','C'),('E','D'),('E','Eno'),('E','Ehist'),('D','Eno'),('E','A')]:
                yield a+s,b+s
        for arm in ['A','B','C','D','E']:
            for s in tick[1:]:yield arm+s,arm+'10'
        yield 'E01','A10'
    for arm in ACT:
        if arm!='F_fp':yield arm,'F_fp'
        if arm not in ['F_model','F_fp']:yield 'F_model',arm
def analyze(group):
    mixed=group=='rotating'; stages=['rotating'] if mixed else (['ABCD','E','F'] if group=='main' else ['ABCD','E'])
    total={'main':720,'rotating':640,'early':560}[group]
    pp=[ROOT/'diagnostic_results'/s/'paths.csv' for s in stages]
    d=pd.concat([pd.read_csv(p) for p in pp],ignore_index=True)
    files=[ROOT/'runs'/('main' if not mixed else group)/f'{ds}_{off}'/str(seed)/opp/(k if t==0 else f'{k}_dc{t}')/'ok.json'
           for w,k,seed,t,opp in d[['window','arm','seed','target','opp']].itertuples(index=False,name=None)
           for ds,off in [(w.split()[0].lower(),[288,552,1320,2160][WINDOW.index(w)])]]
    with ThreadPoolExecutor(max_workers=8) as pool:records=list(pool.map(read,files))
    a=pd.DataFrame([v for v,_ in records])
    assert len(a)==total and not a.duplicated(ID).any()
    for k,g in a.groupby(['window','seed']):
        assert g.layout.nunique()==1
        for f in ['jobs','reference_h','budget','public_n','public_h']:
            assert g[f].nunique()==1,(k,f)
    centers=save(pd.DataFrame([c for _,q in records for c in q]),group+'_centers')
    all_sites=centers.groupby(ID).profit.sum().sort_index()
    np.testing.assert_allclose(all_sites.values,a.set_index(ID).profit_total.sort_index().values,atol=1.e-7)
    cols=ID+['stage','tick']
    a=a.merge(d[cols+[k for k in d.columns if k not in a.columns and k!='folder']],on=cols,validate='1:1',how='inner')
    assert len(a)==total
    if not mixed and group=='main':
        x=a[a.arm.eq('E10')].set_index(['window','seed']).sort_index()
        y=a[a.arm.eq('F_model')].set_index(['window','seed']).sort_index()
        np.testing.assert_allclose(x[COLS].values,y[COLS].values,equal_nan=True)
    save(a,group+'_paths')
    seeds=save(a.groupby(['window','arm','stage','tick','opp','seed'])[COLS].mean().reset_index(),group+'_seeds')
    assert (a.groupby(['window','arm','seed']).size()==(4 if mixed else 1)).all()
    assert (seeds.groupby(['window','arm']).size()==5).all()
    g=seeds.groupby(['window','arm','stage','tick','opp'])[COLS]
    avg=save(g.mean().reset_index(),group+'_means')
    save(g.std().reset_index(),group+'_sd')
    save(g.count().reset_index(),group+'_n')
    idx=['window','seed']
    z=[]
    for l,r in contrasts(mixed):
        if group=='early' and l.startswith('F_'):continue
        a1=seeds[seeds.arm==l].set_index(idx)[COLS].sort_index()
        b1=seeds[seeds.arm==r].set_index(idx)[COLS].sort_index()
        assert len(a1)==20 and a1.index.equals(b1.index),(l,r)
        z.append((a1-b1).reset_index().assign(contrast=l+' - '+r))
    save(interval(save(pd.concat(z,ignore_index=True),group+'_diff')),group+'_ci')
    if not mixed:
        g=centers.groupby(['window','arm','dc'])
        save(g[['profit','gpus','local_rev','public_rev','sold','bought','public_fine','electricity','gpu_util','public_n','public_bids']].mean().reset_index(),group+'_site_means')
    else:
        own=centers[centers.target==centers.dc]
        assert len(own)==total
        save(own.groupby(['window','arm','dc'])[['profit','local_rev','public_rev','public_n','public_bids','gpu_util','public_margin']].mean().reset_index(),group+'_site_means')
    print(group,len(a),'audited paths, public auctions',int(a.public_n.sum()),'valid quotes',int(a.public_bids.sum()))
    print(avg.pivot(index='arm',columns='window',values='focal_profit')[WINDOW].round(2).to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('groups',nargs='+',choices=['early','main','rotating'])
    for group in p.parse_args().groups:analyze(group)
