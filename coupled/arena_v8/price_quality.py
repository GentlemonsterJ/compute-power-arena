"""Offline paired forecast audit of the *same* joint trajectory.

All reconstructed price curves use only closed meters. The outcome selector
is evaluated after clearing; no table created here is visible to a bidder.
Use: source benchmark_v2/env.sh; python -m arena_v8.price_quality main
"""
from pathlib import Path
import argparse
from io import BytesIO
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
STEPS = np.arange(96)
RECENCY = np.exp2(-STEPS / 4.)
HORIZONS = {'current': (0,1), 'first_1h': (0,4), 'first_4h': (0,16),
            'first_24h': (0,96), 'close_1h': (3,4), 'close_4h': (15,16),
            'close_24h': (95,96)}
MODELS = ('award_known','before','v7_same_path','base_only')
STATS = ['mae','bias','rmse','premium_mae','premium_bias','base_mae','tail_pct']
KEY = ['window','scope','horizon','weighting']


def _read(path, meta, file, cols=None):
    name = file+'.parquet'
    f = path / name
    payload = f.read_bytes()
    if hashlib.sha256(payload).hexdigest() != meta['checksums'][name]:
        raise ValueError('digest mismatch: '+str(f))
    return pd.read_parquet(BytesIO(payload), columns=cols, use_threads=False)


def history(prices, origin, station):
    """Current meter q has not closed. Index q-1, and q-96 through q-1 only."""
    if np.any(origin < 96):
        raise ValueError('preheat unavailable')
    return ((1.-RECENCY)*prices[origin[:,None]-96+STEPS, station[:,None]] +
            RECENCY*prices[origin-1,station][:,None])


def weights(target, dc, valid):
    """Each target quarter, each represented station therein, then rows equally."""
    n = int(target.max())+1
    cell = 4*target + dc[:,None]
    count = np.bincount(cell[valid], minlength=n*4)
    stations = (count.reshape(n,4)>0).sum(axis=1)
    count_q = np.count_nonzero(stations)
    if not count_q:
        raise ValueError('empty selection')
    per_cell = np.divide(1., count*np.repeat(stations,4)*count_q,
                         out=np.zeros(n*4),where=count>0)
    w = per_cell[cell]*valid
    np.testing.assert_allclose(w.sum(),1.,atol=1e-11)
    return count_q,w


def audit(path):
    meta = json.loads((path/'ok.json').read_text())
    m = meta['metrics']
    if not meta['cert']['verified'] or meta['roles']!=['joint']*4:
        raise ValueError('unverified or mismatched trajectory')
    grid = _read(path,meta,'grid')
    f = _read(path,meta,'forecasts')
    q = _read(path,meta,'quotes',['job_id','dc','time','quarter','public','observed_win','latest_meter'])
    b = _read(path,meta,'bids',['job_id','bidder','owner','won'])
    keys=['job_id','dc']
    bids = b[b.owner==-1].rename(columns={'bidder':'dc'})
    joined = f.merge(q[q.public],on=keys,how='inner',validate='one_to_one',suffixes=['','_quote'])
    joined = joined.merge(bids,on=keys,how='inner',validate='one_to_one')
    if not (len(joined)==len(f)==len(q[q.public])==m['public_bids'] and
            int(joined.won.sum())==int(m['awarded']) and
            (joined.observed_win==joined.won).all() and
            (joined.time==joined.time_quote).all() and
            (joined.q==joined.quarter).all() and (joined.latest_meter==joined.q-1).all()):
        raise ValueError('award or issuance mismatched')
    grid = grid.sort_values('q')
    first = int(grid.q.iloc[0])
    np.testing.assert_array_equal(grid.q.to_numpy(), first + np.arange(len(grid)))
    q0 = joined.q.to_numpy(int)
    end = 4*meta['hours']
    dc = joined.dc.to_numpy(int)
    origin = q0-first
    assert np.all((q0>=0)&(q0<end)&(joined.time>=q0/4)&(joined.time<(q0+1)/4))
    assert np.all((dc>=0)&(dc<4))
    published = grid[[f'published{i}' for i in range(1,5)]].to_numpy()
    np.testing.assert_array_equal(published,grid[[f'price{i}' for i in range(1,5)]].to_numpy())
    # The maximum timestamp of any historical input precedes the open quarter.
    closed = grid.closed_h.to_numpy()[origin-1]
    assert np.all(closed<=joined.time)
    np.testing.assert_allclose(closed,q0/4)
    base = np.stack(joined.base)
    recovered = history(grid.base_price.to_numpy()[:,None],origin,np.zeros_like(dc))
    np.testing.assert_allclose(recovered,base,atol=1e-9,rtol=0.)
    v7 = history(published,origin,dc)
    before, after = np.stack(joined.before),np.stack(joined.after)
    known = np.where(joined.won.to_numpy()[:,None],after,before)
    assert (after>=before-1e-8).all() and (before>=base-1e-8).all()
    assert np.isfinite([before,after,base,v7]).all()
    pred=dict(zip(MODELS,(known,before,v7,base)))
    # Only from this point on do we index realized future settlement targets.
    target = q0[:,None]+STEPS
    if (target-first).max()>=len(grid):
        raise ValueError('incomplete meter tail')
    actual = published[target-first,dc[:,None]]
    actual_base = grid.base_price.to_numpy()[target-first]
    assert actual.shape==(len(joined),96)
    assert np.isfinite(actual).all()
    meta_fields=dict(window=m['window'],seed=m['seed'])
    detail=joined[['job_id','dc','q','time','won']].copy().assign(**meta_fields)
    detail['actual_current'] = actual[:,0]
    detail['forecast_after_if_won'] = after[:,0]
    detail['rival_commitment_mwh_24h'] = np.stack(joined.opponent_mw).sum(1)*.25
    for name,a in pred.items():
        detail[name+'_current']=a[:,0]
        detail[name+'_day_mae']=np.abs(a-actual).mean(axis=1)
    rows=[]
    for label,(lo,hi) in HORIZONS.items():
        sl=slice(lo,hi)
        y = actual[:,sl]
        q = target[:,sl]
        base_err = base[:,sl]-actual_base[:,sl]
        tail = q>=end
        model_arrays={}
        for model,x in pred.items():
            err=x[:,sl]-y
            model_arrays[model]=(np.abs(err),err,err**2,np.abs(err-base_err),err-base_err)
        for scope in ['with_tail','formal_only']:
            valid = np.ones(y.shape,bool) if scope=='with_tail' else ~tail
            if not valid.any():
                continue
            count_q, meter = weights(q,dc,valid)
            count_by_bid = valid.sum(axis=1,keepdims=True)
            decisions = np.count_nonzero(count_by_bid)
            equal_bid = valid/(np.maximum(count_by_bid,1)*decisions)
            for weighting,w in [('decision',equal_bid),('target_meter',meter)]:
                common = dict(**meta_fields,scope=scope,horizon=label,weighting=weighting,
                              decisions=decisions,meter_quarters=count_q,evaluations=int(valid.sum()),
                              tail_pct=100*float(np.sum(w*tail)),base_mae=float(np.sum(w*np.abs(base_err))))
                for model,arrays in model_arrays.items():
                    mae,bias,mse,pm,pb=[float(np.sum(w*a)) for a in arrays]
                    rows.append(dict(**common,model=model,mae=mae,bias=bias,rmse=np.sqrt(mse),
                                     premium_mae=pm,premium_bias=pb))
    return pd.DataFrame(rows),detail


def summarize(out,paths,suite):
    out.mkdir(parents=True,exist_ok=True)
    all_scores, all_detail = zip(*(audit(path) for path in paths))
    scores, detail = pd.concat(all_scores,ignore_index=True),pd.concat(all_detail,ignore_index=True)
    if detail.duplicated(['window','seed','dc','job_id']).any():
        raise ValueError('duplicate bid')
    scores.to_csv(out/'by_seed.csv',index=False)
    detail.to_parquet(out/'decisions.parquet',index=False,compression='zstd')
    keys=KEY+['model']
    means=scores.groupby(keys)[STATS].mean().reset_index()
    counts=scores.groupby(keys)[['decisions','meter_quarters','evaluations']].sum().reset_index()
    means=means.merge(counts,on=keys).merge(scores.groupby(keys).seed.nunique().rename('seeds').reset_index(),on=keys)
    means.to_csv(out/'means.csv',index=False)
    # Paired delta over assignment seeds within a fixed workload window.
    wide=scores.pivot(index=KEY+['seed'],columns='model',values='mae')
    paired=[]
    for model in ('award_known','before'):
        for ref in ('v7_same_path','base_only','before'):
            if model==ref:
                continue
            diff=wide[model]-wide[ref]
            grouped=diff.groupby(level=KEY)
            table=grouped.agg(['size','mean','std']).reset_index()
            hw=np.where(table['size']==5,2.7764451052*table['std']/np.sqrt(5),np.nan)
            table['lo']=table['mean']-hw
            table['hi']=table['mean']+hw
            table['better_seeds']=diff.lt(0).groupby(level=KEY).sum().to_numpy()
            paired.append(table.assign(model=model,reference=ref))
    pd.concat(paired,ignore_index=True).to_csv(out/'paired.csv',index=False)
    d=means[(means.scope=='with_tail')&(means.weighting=='target_meter')]
    tab=d.pivot(index=['window','horizon'],columns='model',values='mae')
    headline=tab.loc[(slice(None),['current','first_1h','first_4h','first_24h']),:].reset_index()
    headline.to_csv(out/'headline.csv',index=False)
    print(suite,len(paths),'paths;',len(detail),'public bids;',len(detail)*96,'meter forecasts')
    print(headline.round(3).to_string(index=False))
    return scores,means


if __name__ == '__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('suite',choices=['smoke','main'])
    args=arg.parse_args()
    files=sorted(p.parent for p in (ROOT/'runs'/args.suite).glob('*/*/self/joint/ok.json'))
    cfg=json.loads((ROOT/'config.json').read_text())
    windows=cfg['windows'] if args.suite=='main' else [w for w in cfg['windows'] if w.endswith('W1')]
    seeds=cfg['seeds'] if args.suite=='main' else [101]
    runs=[json.loads((p/'ok.json').read_text()) for p in files]
    assert sorted((r['metrics']['window'],r['metrics']['seed']) for r in runs)==sorted((w,s) for w in windows for s in seeds)
    assert all(r['hours']==(168 if args.suite=='main' else 24) for r in runs)
    summarize(ROOT/'quality'/args.suite,files,args.suite)
