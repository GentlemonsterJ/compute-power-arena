"""Read-only analysis on completed trajectories. No decision module imports this file."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import blake2b
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

KEYS = ['window','stage','arm','opp','tick']
ROW = KEYS+['seed','target']
EPS = 1e-9


def require(ok, msg):
    if not np.all(ok):
        raise ValueError(msg)


def close(a, b, msg):
    if not np.allclose(a, b, rtol=0, atol=1e-7, equal_nan=False):
        raise ValueError(msg)


def grid(tick):
    step = round(tick*100)
    require(step>0 and 140%step==0 and abs(tick*100-step)<EPS, 'invalid tick in AUD')
    return np.arange(10,151,step,dtype=float)/100.


def draw(seed, job_id, bidders):
    # Replicate the platform's stateless lottery, independent of users' random streams.
    if len(bidders)==1:
        return bidders[0]
    key=blake2b(str(job_id).encode(), digest_size=16, person=b'v4-owner-tie').digest()
    rng=np.random.default_rng([int(seed),int.from_bytes(key,'big')])
    return bidders[int(rng.integers(len(bidders)))]


def rounded(x):
    # The physical market rounds payments, not unit prices, to 9 decimals.
    u,idx=np.unique(x,return_inverse=True)
    return np.array([round(float(v),9) for v in u])[idx.reshape(-1)].reshape(np.shape(x))


def calc(hours, budget, offer, own, other, n_other, cost, retention, prices):
    """Expected contribution before the draw for each offer at its unchanged start.

    'other' is the minimum rival payment (AUD after platform rounding).
    'n_other' counts only rivals tied at the rival minimum.
    """
    n=len(hours)
    h,ii=np.unique(hours,return_inverse=True)
    ranked=rounded(h[:,None]*prices[None,:])[ii]
    cap=rounded(budget)[:,None]
    eligible=ranked<=cap
    chance=np.where(ranked<other[:,None],1.,np.where(
        ranked==other[:,None],1./(1+n_other[:,None]),0.))*eligible
    row=np.arange(n)
    p=chance[row,own]
    margin=(hours*retention)[:,None]*prices[None,:]-cost[:,None]
    value=chance*margin
    v=value[row,own]
    known=np.isfinite(cost)&np.isfinite(retention)
    alt=value.copy()
    alt[row,own]=-np.inf
    top=alt.argmax(axis=1)
    alt_ev=alt[row,top]
    alt_unit=prices[top]
    # Preserve the incumbent when a deviation is economically tied.
    improve=alt_ev>v+EPS
    best=np.where(improve,alt_ev,v)
    positive_other=alt_ev>EPS
    best_unit=np.where(improve,alt_unit,offer)
    quit_better=(v < -EPS) & (best<=0.)
    advantage=np.where(known,np.maximum(0.,best)-v,np.nan)
    quote_gain=np.where(known,np.maximum(0.,alt_ev-v),np.nan)
    return dict(draw_p=p, ev=v, best_ev=np.maximum(0.,best),
        best_price=np.where(known & ~quit_better,best_unit,np.nan),
        pass_best=np.where(known,quit_better,np.nan),
        gain=advantage, quote_gain=quote_gain, alt_ev=alt_ev,
        positive_alt=np.where(known,positive_other,np.nan),
        positive_alt_improves=np.where(known,positive_other & improve,np.nan),
        price_gain01=np.where(known,(alt_ev>=EPS)&(quote_gain>=.01-1e-10),np.nan),
        price_gain10=np.where(known,(alt_ev>=EPS)&(quote_gain>=.10-1e-10),np.nan),
        highest_accepted=np.where(eligible,prices,-np.inf).max(axis=1),
        highest_contender=np.where(chance>0,prices,-np.inf).max(axis=1),
        highest_sole=np.where(chance==1,prices,-np.inf).max(axis=1))


def _wins(j,a,b,seed,tick):
    require(j.job_id.is_unique and a.job_id.is_unique and set(a.job_id)==set(j.job_id),'order IDs')
    j=j.set_index('job_id',verify_integrity=True)
    a=a.set_index('job_id',verify_integrity=True).loc[j.index]
    n=len(j)
    require(len(b)==4*n and set(b.job_id)==set(j.index),'four platform responses per order')
    require(not b.duplicated(['job_id','bidder']).any() and b.bidder.isin(range(4)).all(),'bidder identities')
    ix=j.index.get_indexer(b.job_id)
    valid=b.status.eq('valid').to_numpy()
    require(b.won.notna().all() and not b.won[~valid].any(),'winner must have valid bid')
    reg=np.bincount(ix[b.status.ne('pass')],minlength=n)
    idx=ix[valid]
    count=np.bincount(idx,minlength=n)
    close(count,a.valid,'valid count')
    close(reg,a.registered,'registration count')
    h=(j.contract*j.gpu_count).to_numpy(float)
    budget=j.budget.to_numpy(float)
    require(np.isfinite(h).all() and np.all(h>0) and np.isfinite(budget).all() and np.all(budget>=0),'contract terms')
    close(h,a.hours,'billing hours')
    bid=b[valid].rename(columns={'bidder':'dc'}).reset_index(drop=True)
    offer=bid.unit_price.to_numpy(float)
    prices=grid(tick)
    own=np.rint((offer-.1)/tick).astype(int)
    require(np.all((own>=0)&(own<len(prices))),'price out of range')
    close(prices[own],offer,'price off grid')
    gross=offer*h[idx]
    close(bid.all_in,gross,'bid amount')
    rank=rounded(gross)
    all_prices=np.full((n,4),np.inf)
    dc=bid.dc.to_numpy(int)
    all_prices[idx,dc]=rank
    low=all_prices.min(axis=1)
    signed=low<=rounded(budget)
    winners=(all_prices==low[:,None])&signed[:,None]
    ties=winners.sum(axis=1)
    expected=np.full(n,-1)
    one=ties==1
    expected[one]=np.argmax(winners[one],axis=1)
    for k in np.flatnonzero(ties>1):
        expected[k]=draw(seed,j.index[k],np.flatnonzero(winners[k]))
    require(np.array_equal(expected,j.owner.to_numpy()) and np.array_equal(expected,j.executor.to_numpy()),'signed winner or seeded lottery')
    require(np.array_equal(expected,a.executor.to_numpy()),'invitation winner')
    require(np.array_equal(expected[idx]==dc,bid.won.to_numpy(bool)),'winner flags')
    decision=np.select([signed,count>0,reg>0],['awarded','over_budget','no_bids'],default='no_registration')
    require(np.array_equal(decision,a.decision.to_numpy()),'rejection reason')
    close(a.best_cost[count>0],low[count>0],'public minimum')
    paid=expected[idx]==dc
    close(j.customer.to_numpy()[idx[paid]],gross[paid],'first-price receipt')
    close(j.unit_price.to_numpy()[idx[paid]],offer[paid],'signed unit')
    close(j.start.to_numpy()[idx[paid]],bid.start.to_numpy()[paid],'promised time')
    close(j.customer.to_numpy()[~signed],0.,'rejected payment')
    close(j.fine.to_numpy()[~signed],0.,'rejected penalty')
    public=pd.DataFrame(dict(job_id=j.index,time=a.time.to_numpy(),valid=count,registered=reg,
        budget=budget,hours=h,winner=expected,decision=decision,tie_size=ties,
        all_equal=(count==4)&(all_prices.max(axis=1)==low),
        winning_price=np.where(signed,j.unit_price.to_numpy(),np.nan),customer=j.customer.to_numpy()))
    rivals=all_prices[idx]
    rivals[np.arange(len(idx)),dc]=np.inf
    other=rivals.min(axis=1)
    n_other=((rivals==other[:,None])&np.isfinite(rivals)).sum(axis=1)
    return public,bid,dict(hours=h[idx],budget=budget[idx],offer=offer,own=own,other=other,
                           n_other=n_other,prices=prices),idx


def market(j,a,b,q,seed,tick):
    """Input frames contain public rows only. Audit does not read a future duration."""
    public,bid,params,idx=_wins(j,a,b,seed,tick)
    keys=['job_id','dc']
    require(len(q)==len(bid) and not q.duplicated(keys).any(),'one quote per valid market offer')
    q=q.set_index(keys).reindex(pd.MultiIndex.from_frame(bid[keys]))
    close(q.unit_price,params['offer'],'quote identity')
    close(q.start,bid.start,'binding start')
    close(q.hours,params['hours'],'quoted GPU-hours')
    h=params['hours']
    def opt(field):
        if field not in q:return np.full(len(bid),np.nan)
        return q[field].to_numpy(float)
    cost=opt('forecast_cost')
    ret=opt('retention')
    prob=opt('win_p')
    require(np.all(np.isnan(prob) | ((prob>=0)&(prob<=1))),'win probability')
    require(np.all(np.isnan(ret) | ((ret>=0)&(ret<=1+EPS))),'retained fraction')
    if 'expected_margin' in q:
        mask=np.isfinite(opt('expected_margin'))&np.isfinite(cost)&np.isfinite(ret)
        close((params['offer']*h*ret-cost)[mask],opt('expected_margin')[mask],'same start margin')
    values=calc(**params,cost=cost,retention=ret)
    bids=bid[['job_id','dc','unit_price','start','won']].copy()
    bids['dc']+=1
    bids['valid']=public.valid.to_numpy()[idx]
    bids['tie_size']=public.tie_size.to_numpy()[idx]
    bids['hours']=h
    bids['forecast_cost']=cost
    bids['retention']=ret
    bids['win_hat']=prob
    bids['avoided_bill']=opt('avoided_bill')
    bids['adj_ev']=bids.avoided_bill*values['draw_p']+values['ev']
    for k,v in values.items():
        bids[k]=np.where(np.isneginf(v),np.nan,v)
    # Budget-only maximum at the same cost measures the effect of competition
    # separately from the opportunity to exploit a customer's hidden budget.
    solo=np.maximum(0.,bids.highest_accepted*h*ret-cost)
    bids['solo_ev']=np.where(bids.highest_accepted.isna()&np.isfinite(bids.ev),0.,solo)
    bids['pressure']=bids.solo_ev-bids.best_ev
    require(not (bids.pressure < -1e-7).any(),'negative pressure')
    close(np.bincount(idx,weights=bids.draw_p,minlength=len(public)),public.winner.ge(0),'winner probability sums')
    public['winner']=public.winner+1
    public['priced']=np.bincount(idx[np.isfinite(bids.ev)],minlength=len(public))
    public['improved_cent']=np.bincount(idx[bids.price_gain01==1],minlength=len(public))
    public['improved_dime']=np.bincount(idx[bids.price_gain10==1],minlength=len(public))
    return public,bids


def ratio(x,n):
    return 100*x/n if n else np.nan


def measures(orders,choices,target):
    if target:choices=choices[choices.dc.eq(target)]
    n=len(orders)
    multi=orders.valid>=2
    sold=orders.winner>0
    tied=orders.tie_size>1
    four=orders.valid==4
    profit=choices[np.isfinite(choices.gain)]
    comp=profit[profit.valid>=2]
    known=choices[np.isfinite(choices.win_hat)]
    available=multi&orders.priced.eq(orders.valid)
    return dict(public_n=n,multi_n=int(multi.sum()),award_n=int(sold.sum()),tie_n=int(tied.sum()),
        multi_pct=ratio(multi.sum(),n),award_pct=ratio(sold.sum(),n),tie_multi_pct=ratio(tied.sum(),(multi&sold).sum()),
        four_n=int(four.sum()),four_equal_pct=ratio(orders.all_equal.sum(),four.sum()),
        multi_priced_n=int(available.sum()),multi_improve01_pct=ratio((available & orders.improved_cent.gt(0)).sum(),available.sum()),
        multi_improve10_pct=ratio((available & orders.improved_dime.gt(0)).sum(),available.sum()),
        comp_bids=len(comp),comp_ev=comp.ev.mean(),comp_best_ev=comp.best_ev.mean(),
        comp_gain=comp.gain.mean(),comp_gain01_pct=100*comp.price_gain01.mean(),
        comp_gain10_pct=100*comp.price_gain10.mean(),comp_pressure=comp.pressure.mean(),
        comp_pressure01_pct=100*(comp.pressure>=.01-1e-10).mean(),
        avoided_n=int(profit.avoided_bill.notna().sum()),avoided_bill=profit.avoided_bill.mean(),
        adj_ev=profit.adj_ev.mean(),
        bid_n=len(choices),scored_n=len(profit),probs_n=len(known),
        dominant_pct=ratio(choices.unit_price.value_counts().max(),len(choices)),
        ev=profit.ev.mean(),best_ev=profit.best_ev.mean(),gain=profit.gain.mean(),
        gain01_pct=100*(profit.gain>=.01-1e-10).mean(),gain10_pct=100*(profit.gain>=.10-1e-10).mean(),
        positive_alt_pct=100*profit.positive_alt.mean(),positive_alt_better_pct=100*profit.positive_alt_improves.mean(),
        price_gain01_pct=100*profit.price_gain01.mean(),price_gain10_pct=100*profit.price_gain10.mean(),
        pass_best_pct=100*profit.pass_best.mean(),win_hat=known.win_hat.mean(),win_seen=known.won.mean(),
        draw_average=known.draw_p.mean(),excess_pp=100*(known.win_hat-known.won).mean(),
        brier=(known.win_hat-known.won).pow(2).mean())


def table(folder,name,columns):
    path=folder/(name+'.parquet')
    present=pq.read_schema(path).names
    return pd.read_parquet(path,columns=[c for c in columns.split() if c in present],use_threads=False)


def audit_path(folder,default_tick=None):
    z=json.loads((folder/'ok.json').read_text())
    m=z['metrics']
    tick=z.get('tick',m.get('tick',default_tick))
    if tick is None:raise ValueError('tick metadata missing, specify --tick in AUD')
    if default_tick is not None:close(default_tick,tick,'tick override conflicts with metadata')
    meta=dict(stage=z.get('stage',m.get('stage','unspecified')),window=m['window'],seed=int(m['seed']),arm=m['arm'],opp=m.get('opp','self'),
              target=int(m.get('target',0)),tick=float(tick))
    j=table(folder,'jobs','job_id public owner executor budget gpu_count contract customer unit_price start fine')
    a=table(folder,'orders','job_id owner registered valid executor decision best_cost time hours')
    b=table(folder,'bids','job_id owner bidder status unit_price all_in start won')
    q=table(folder,'quotes','job_id dc public unit_price start hours forecast_cost retention expected_margin win_p avoided_bill')
    orders,choices=market(j[j.public],a[a.owner==-1],b[b.owner==-1],q[q.public],meta['seed'],meta['tick'])
    stats=measures(orders,choices,meta['target'])
    for old,new in [('public_n','public_n'),('awarded','award_n'),('public_multi','multi_n'),('public_ties','tie_n')]:
        if old in m:close(m[old],stats[new],old+' differs from manifest')
    if 'public_bids' in m:close(m['public_bids'],len(choices),'public offer count')
    return {**meta,**stats,'folder':str(folder)},orders.assign(**meta),choices.assign(**meta)


def write_results(folders,out,tick=None,workers=6):
    if not folders:raise ValueError('no ok.json found')
    def checked(p):
        try:return audit_path(p,tick)
        except Exception as e:raise RuntimeError(f'failed audit in {p}: {e}') from e
    with ThreadPoolExecutor(max_workers=workers) as ex: rows=list(ex.map(checked,folders))
    paths=pd.DataFrame([r[0] for r in rows])
    require(not paths.duplicated(ROW).any(),'duplicate comparison keys; specify a narrower input folder')
    out.mkdir(exist_ok=True,parents=True)
    measures=[c for c in paths if c not in ROW+['folder']]
    seeds=paths.groupby(KEYS+['seed'],as_index=False)[measures].mean()
    groups=seeds.groupby(KEYS)[measures]
    means=groups.mean().reset_index()
    for k,t in [('means',means),('paths',paths),('by_seed',seeds),('sd',groups.std().reset_index()),
                ('nonmissing_seeds',groups.count().reset_index())]:
        t.to_csv(out/(k+'.csv'),index=False)
    for k,name in [(1,'orders'),(2,'choices')]:
        pd.concat([r[k] for r in rows],ignore_index=True).to_parquet(out/(name+'.parquet'),index=False,compression='zstd')
    print('Audited',len(folders),'paths,',sum(len(r[1]) for r in rows),'public invitations,',sum(len(r[2]) for r in rows),'valid offers.')
    print(means[KEYS+['multi_pct','four_equal_pct','gain01_pct','price_gain10_pct','excess_pp']].round(4).to_string(index=False))
    return means


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--tick',type=float,help='fallback only if ok.json has no tick, e.g. 0.10 for V8')
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--arm',nargs='+',help='optional method selection')
    args=ap.parse_args()
    dirs=sorted(p.parent for p in args.root.resolve().rglob('ok.json'))
    if args.arm:
        dirs=[d for d in dirs if json.loads((d/'ok.json').read_text())['metrics']['arm'] in args.arm]
    if any(args.out.resolve()==d for d in dirs):ap.error('destination must be separate from trajectory folders')
    write_results(dirs,args.out,args.tick,args.workers)
