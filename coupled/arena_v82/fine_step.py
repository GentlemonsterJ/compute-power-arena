"""Ex-post action-set decomposition on A10. Never imported by a policy or market."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from .diagnostics import audit_path, grid, rounded, calc, close, require

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'fine_step'
CENTS=(10,5,2,1)
GROUPS=['window','group','cents']
ALL_SEEDS=range(101,106)


def brute(row, prices, bids):
    """Independent scalar enumeration for individual records."""
    def value(p):
        amount=round(float(p*row.hours),9)
        if amount>round(float(row.budget),9) or any(b<amount for b in bids):return 0.
        return (p*row.hours*row.retention-row.forecast_cost)/(1+bids.count(amount))
    return max(0.,max(map(value,prices)))


def fine(folder):
    meta=json.loads((folder/'ok.json').read_text())
    m,o,b=audit_path(folder)
    require(m['arm']=='A10' and m['stage']=='A' and m['opp']=='self' and m['tick']==.10 and
            m['target']==0 and meta['hours']==168,'source path must be a formal A10 trajectory')
    j=o.set_index('job_id')
    x=b[['job_id','dc','unit_price','start','won','valid','tie_size','hours','forecast_cost','retention',
         'draw_p','ev','best_ev','best_price','window','seed']].rename(
             columns={'best_ev':'old_best','best_price':'old_best_price'})
    x=x.join(j[['budget','time','all_equal','winner']],on='job_id',validate='many_to_one')
    require(np.isfinite(x[['forecast_cost','retention','ev','old_best']].to_numpy()).all(),'unscored A10 offer')
    hours=x.hours.to_numpy(float)
    offer=x.unit_price.to_numpy(float)
    budget=x.budget.to_numpy(float)
    ix=j.index.get_indexer(x.job_id)
    dc=x.dc.to_numpy(int)-1
    payments=np.full((len(j),4),np.inf)
    payments[ix,dc]=rounded(offer*hours)
    rivals=payments[ix]
    rivals[np.arange(len(x)),dc]=np.inf
    other=rivals.min(axis=1)
    n_other=((rivals==other[:,None])&np.isfinite(rivals)).sum(axis=1)
    x['rival_low_aud']=np.where(np.isfinite(other),other,np.nan)
    x['rival_low_n']=n_other
    x['headroom_old']=x.old_best-x.ev
    parts=[];best={}
    for c in CENTS:
        prices=grid(c/100)
        own=np.rint((offer-.10)/(c/100)).astype(int)
        close(offer,prices[own],'old action is unavailable')
        scores=calc(hours,budget,offer,own,other,n_other,x.forecast_cost.to_numpy(float),
                    x.retention.to_numpy(float),prices)
        close(x.ev,scores['ev'],'incumbent EV changed')
        close(x.draw_p,scores['draw_p'],'lottery changed')
        require(scores['best_ev']>=x.old_best.to_numpy()-1e-9,'a finer menu lost an old optimum')
        if c==10:close(x.old_best,scores['best_ev'],'coarse optimum differs from original audit')
        best[c]=scores['best_ev']
        # Cross-check the fast array expression by reconstructing all opponents
        # for evenly-spaced records along each actual trajectory.
        for ix0 in np.linspace(0,len(x)-1,min(16,len(x)),dtype=int):
            truth=brute(x.iloc[ix0],prices,[p for p in rivals[ix0] if np.isfinite(p)])
            close(truth,scores['best_ev'][ix0],'scalar cross-check')
        z=x.assign(cents=c,best_ev=scores['best_ev'],best_price=scores['best_price'],
                   gain_vs_old=np.maximum(0.,scores['best_ev']-x.old_best),
                   gain_vs_logged=np.maximum(0.,scores['best_ev']-x.ev))
        close(z.gain_vs_logged,z.headroom_old+z.gain_vs_old,'gain decomposition')
        parts.append(z)
    for c in CENTS:require(best[1]>=best[c]-1e-9,'one cent must include every tested action')
    return pd.concat(parts,ignore_index=True),dict(folder=str(folder),window=m['window'],seed=m['seed'],
            n_public=len(o),n_quotes=len(x),n_checks=min(16,len(x))*len(CENTS),
            ok_sha256=sha256((folder/'ok.json').read_bytes()).hexdigest())


def strata(z):
    return dict(all=np.ones(len(z),bool),multi=z.valid>=2,sole=z.valid==1,
                tied_min=(z.tie_size>1)&(z.draw_p>0),four_equal=z.all_equal,
                four_020=z.all_equal & z.unit_price.eq(.20) & z.winner.gt(0))


def summarize(s):
    counts=[]
    for (window,seed,cents),t in s.groupby(['window','seed','cents']):
        for group,mask in strata(t).items():
            q=t[mask]
            counts.append(dict(window=window,seed=seed,cents=cents,group=group,
                n_bids=len(q),n_orders=q.job_id.nunique(),ev=q.ev.mean(),old_best=q.old_best.mean(),
                best_ev=q.best_ev.mean(),headroom_old=q.headroom_old.mean(),
                gain_vs_old=q.gain_vs_old.mean(),gain_vs_logged=q.gain_vs_logged.mean(),
                pct_any=100*q.gain_vs_old.gt(1e-9).mean(),
                pct_001=100*q.gain_vs_old.ge(.01-1e-10).mean(),
                pct_010=100*q.gain_vs_old.ge(.10-1e-10).mean(),
                pct_100=100*q.gain_vs_old.ge(1.-1e-10).mean(),
                pct_logged_010=100*q.gain_vs_logged.ge(.10-1e-10).mean()))
    by=pd.DataFrame(counts)
    grouped=by.drop(columns='seed').groupby(GROUPS)
    means=grouped.mean().reset_index()
    sd=grouped.std().reset_index()
    ci=[]
    for keys,t in by.groupby(GROUPS):
        for k in ['gain_vs_old','gain_vs_logged','pct_001','pct_010','pct_100']:
            v=t[k].dropna()
            half=2.7764451051977987*v.std()/np.sqrt(5) if len(v)==5 else np.nan
            ci.append(dict(zip(GROUPS,keys),metric=k,n=len(v),mean=v.mean(),sd=v.std(),
                           low=v.mean()-half,high=v.mean()+half))
    return by,means,sd,pd.DataFrame(ci)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'runs'/'main')
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    sources=sorted(p.parent for p in args.root.glob('*/*/self/A10/ok.json'))
    require(len(sources)==20,'need all 20 A10 trajectories')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        output=list(pool.map(fine,sources))
    z=pd.concat([q for q,_ in output],ignore_index=True)
    src=pd.DataFrame([info for _,info in output])
    require(not z.duplicated(['window','seed','job_id','dc','cents']).any(),'duplicate opportunities')
    require(len(z)==len(CENTS)*src.n_quotes.sum(),'inconsistent offer total')
    require(src.window.nunique()==4 and set(src.seed)==set(ALL_SEEDS) and
            not src.duplicated(['window','seed']).any(),'unpaired input')
    by,means,sd,ci=summarize(z)
    args.out.mkdir(exist_ok=True,parents=True)
    for name,table in [('sources',src),('by_seed',by),('means',means),('sd',sd),('ci',ci)]:
        table.to_csv(args.out/(name+'.csv'),index=False)
    z.to_parquet(args.out/'choices.parquet',index=False,compression='zstd')
    print('invitations, bids, scalar checks',src.n_public.sum(),src.n_quotes.sum(),src.n_checks.sum())
    print(means[means.group.eq('multi')].round(5).to_string(index=False))

if __name__=='__main__':main()
