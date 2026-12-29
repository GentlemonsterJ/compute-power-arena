"""Read-only V8 checks over completed V7-compatible tables. No imports by decision code.

Use check(tables) after delivery of all receipts. It returns JSON-safe quantities.
Integrals include physical warm-up; cash excludes warm-up and includes the tail.
Public feedback latency counts later auction times strictly between submission
and receipt. Events at exactly the same time are not assumed to be observable.
A missing percentile means no won public contracts, not zero delay.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _require(condition, label):
    if not np.all(condition):
        raise ValueError('V8 audit: ' + label)


def _close(actual, expected, label, tol=1e-7):
    gap = np.abs(np.asarray(actual, float) - np.asarray(expected, float))
    error = float(np.max(gap, initial=0.))
    if not np.isfinite(error) or error > tol:
        raise ValueError(f'V8 audit: {label}, maximum difference {error}')
    return error


def _power(t, jobs, centers):
    grid = t['grid']
    q = grid.q.to_numpy()
    _require(len(q) and (np.diff(q) == 1).all(), 'continuous 15-minute readings')
    _close(grid.closed_h, (q+1)/4, 'meter close time')
    cols = lambda key: grid[[key+str(i+1) for i in centers.index]].to_numpy(float)
    mw, busy, bill = cols('mw'), cols('busy_h'), cols('bill')
    _close(mw.sum(axis=1), grid.dc_mw, 'combined site demand')
    _close(cols('net_mw') + cols('local_mw'), mw, 'site supply')
    _close(cols('price'), grid.base_price.to_numpy()[:, None]+cols('premium'), 'node premium')
    balance = _close(grid.utility_mw+grid.backup_mw, grid.base_mw+grid.dc_mw, 'power balance')
    _require(grid.max_line_pct <= 100.00001, 'actual line rating')
    _close(bill, .25*mw*cols('price'), 'AUD/MWh x MW x h')
    _close(bill[q>=0].sum(axis=0), centers.electricity, 'accounted electricity')
    events = t['ledger']
    paid = events[events.item=='electricity']
    _require(not paid.duplicated(['dc','time']).any(), 'duplicate meter posting')
    _require((paid.time>0) & (paid.time<=grid.closed_h.iloc[-1]), 'bill outside window')
    meter = np.zeros_like(bill)
    idx = np.rint(paid.time.to_numpy()*4).astype(int)-1
    _close(paid.time, (idx+1)/4, 'bill time')
    meter[idx-int(q[0]), paid.dc.to_numpy(int)] = paid.amount
    _close(meter[q>=0], bill[q>=0], 'individual meter posting')
    # Sweep execution endpoints and meter boundaries, so a capacity violation
    # shorter than one meter period is detectable. End releases precede starts.
    edges = np.arange(q[0],q[-1]+2)/4
    integrated = np.zeros_like(busy)
    run = jobs[jobs.start.notna()]
    _require(run.executor.isin(centers.index), 'invalid execution site')
    _require((run.start>=edges[0]) & (run.end<=edges[-1]) & (run.end>=run.start),
             'invalid execution interval')
    for dc in centers.index:
        rows = run[run.executor==dc]
        if rows.empty:
            continue
        times, inv = np.unique(np.r_[rows.start,rows.end,edges],return_inverse=True)
        n = len(rows)
        for key, limit in [('cpu','cpus'),('gpu_count','gpus')]:
            amounts = rows[key].to_numpy(float)
            delta = np.bincount(inv[:2*n], weights=np.r_[amounts,-amounts], minlength=len(times))
            usage = delta.cumsum()
            _require((usage>=-1e-8) & (usage<=centers.loc[dc,limit]+1e-8), key+' capacity')
            _close(usage[-1],0.,key+' release')
        cumulative = np.r_[0.,np.cumsum(usage[:-1]*np.diff(times))]
        integrated[:,dc] = np.diff(cumulative[inv[2*n:]])
    err = _close(integrated,busy,'GPU-hour meter reconstruction')
    return dict(max_balance_error_mw=balance, max_gpu_h_error=err,
                max_actual_loading_pct=float(grid.max_line_pct.max()))


def _cash(t, jobs, centers):
    ledger = t['ledger']
    _require(ledger.dc.isin(centers.index) & (ledger.time>=0), 'unaccountable posting')
    positive = ['revenue','sold','credit_in']
    items = positive+['fines','auction','transfer','bought','credit_out','electricity']
    _require(ledger.item.isin(items), 'unknown ledger item')
    cash = ledger.groupby(['dc','item']).amount.sum().unstack(fill_value=0)
    cash = cash.reindex(index=centers.index, columns=items, fill_value=0.)
    _close(cash, centers[items], 'ledger totals per account')
    err = _close(cash[positive].sum(axis=1)-cash[items[3:]].sum(axis=1),
                 centers.profit, 'operating profit')
    live = jobs[(jobs.arrival>=0) & jobs.owner.ge(0)]
    nonmeter = ledger[ledger.item.ne('electricity')]
    _require(not nonmeter.duplicated(['item','job_id']).any(), 'duplicate job charge')
    accounted = nonmeter.set_index('job_id')
    _require(accounted.index.isin(live.index), 'cash on rejected or warm-up order')
    source = live.loc[accounted.index]
    for item, field, party, clock in [
        ('revenue','customer','owner','arrival'),('fines','fine','owner','settled'),
        ('auction','auction','owner','arrival'),('transfer','transfer','owner','arrival'),
        ('sold','payment','executor','settled'),('bought','payment','owner','settled'),
        ('credit_in','credit','owner','settled'),('credit_out','credit','executor','settled')]:
        select = (accounted.item==item).to_numpy()
        rec, ref = accounted.iloc[select], source.iloc[select]
        _close(rec.amount, ref[field], item+' cash')
        _close(rec.dc, ref[party], item+' counterparty')
        _close(rec.time, ref[clock], item+' clock')
        _close(rec.amount.reindex(live.index,fill_value=0.),live[field],item+' completeness')
    return dict(max_cash_error_aud=err, transfers=int(live.outsourced.sum()))


def _sales(t,jobs):
    h = t['sales']
    wins = jobs[(jobs.public & jobs.owner.ge(0)) | jobs.outsourced]
    _require(set(h.job_id)==set(wins.index), 'sales must exactly match signed work')
    if len(h):
        _require(not h.duplicated(['job_id','block']).any(), 'duplicate quota reservation')
        _require((h.debit_h>0) & (h.sold_before_h+h.debit_h<=h.limit_h+1e-8),'capacity quota')
        _close(h.dc, wins.loc[h.job_id,'executor'], 'quota owner')
        _close(h.groupby('job_id').debit_h.sum().reindex(wins.index),wins.est*wins.gpu_count,'reserved hours')
        _close(h.groupby(['dc','block']).debit_h.cumsum(),h.debit_h+h.sold_before_h,'quota history')
        _close(wins.target,wins.start,'signed start')
    return dict(sale_blocks=len(h))


def _market(t,jobs,centers):
    orders = t['orders']
    calls = orders[orders.owner.eq(-1)]
    public = jobs[jobs.public]
    _require(orders.job_id.is_unique and set(orders.job_id)==set(jobs.index), 'one event per job')
    _require(set(calls.job_id)==set(public.index) and calls.time.is_monotonic_increasing,
             'public call history')
    _close(calls.time,public.loc[calls.job_id,'arrival'],'broadcast clock')
    bids = t['bids']
    invited = bids[bids.owner.eq(-1)]
    _require(not invited.duplicated(['job_id','bidder']).any() and invited.bidder.isin(centers.index).all(),
             'unique public invitation')
    _require(len(invited)==len(public)*len(centers) and invited.job_id.isin(public.index).all(),
             'one public invitation per center')
    q,f = t['quotes'],t['feedback']
    valid = bids[bids.status.eq('valid')]
    _require(len(valid)==len(q)==len(f),'one receipt per valid bid')
    winners = public[public.owner.ge(0)]
    _require(len(winners)==int(invited.won.sum()),'public winner count')
    _require((~invited.won.astype(bool) | invited.status.eq('valid')).all(), 'ineligible public winner')
    public_valid = invited[invited.status.eq('valid')]
    low = public_valid.groupby('job_id').all_in.min().reindex(public.index,fill_value=np.inf)
    _require((low<=public.budget+1e-8).to_numpy() == public.owner.ge(0).to_numpy(),
             'public budget eligibility')
    _close(low.reindex(winners.index), winners.customer, 'minimum acceptable public offer')
    _close(winners.owner, winners.executor, 'nontransferable public contract')
    delay = rounds = np.array([],float)
    if len(q):
        names = ['job_id','dc']
        q = q.set_index(names,verify_integrity=True)
        f = f.set_index(names,verify_integrity=True).reindex(q.index)
        bv = valid.rename(columns={'bidder':'dc'}).set_index(names,verify_integrity=True).reindex(q.index)
        ref = jobs.loc[q.index.get_level_values(0)]
        _require((q.public.to_numpy()==ref.public.to_numpy()) & (f.public.to_numpy()==ref.public.to_numpy()),
                 'channel mismatch')
        _close(q.time,ref.arrival,'bid clock')
        _close(q.time,f.submitted,'receipt submission clock')
        _close(q.unit_price,bv.unit_price,'sealed prices')
        _close(q.start,bv.start,'sealed start')
        _close(q.hours,ref.contract*ref.gpu_count,'locked hours')
        _close(q.action,f.action,'receipt action')
        _close(f.won,bv.won,'receipt ownership')
        _require((f.submitted<=f.settled) & (f.settled<=f.time), 'feedback causality')
        _close(f.reward, f.paid-f.credit-f.energy_cost,'feedback reward')
        losses = f[~f.won]
        _close(losses.time,losses.submitted,'immediate losing feedback')
        _close(losses[['reward','paid','credit','energy_cost']],0.,'losing reward')
        win = f[f.public & f.won]
        ids = win.index.get_level_values(0)
        _require(ids.is_unique and set(ids)==set(winners.index),'unique winning receipt')
        w = winners.loc[ids]
        _close(win.index.get_level_values(1),w.owner,'public winner')
        _close(q.loc[win.index,'unit_price']*q.loc[win.index,'hours'],w.customer,'signed first price')
        _close(q.loc[win.index,'start'],w.start,'commitment realized')
        _close(win.paid,w.customer,'public income')
        _close(win.credit,w.fine,'public SLA')
        _close(win.settled,w.settled,'contract resolution')
        _close(win.time,np.maximum(w.settled,np.ceil(w.end*4)/4),'meter and contract closed')
        delay = (win.time-win.submitted).to_numpy()
        clock = calls.time.to_numpy()
        rounds = np.maximum(0,np.searchsorted(clock,win.time,side='left')-
                              np.searchsorted(clock,win.submitted,side='right'))
    return dict(public_orders=len(public),public_winners=len(winners),
                public_rejected=len(public)-len(winners),quotes_verified=len(q),
                feedback_median_h=float(np.median(delay)) if len(delay) else None,
                feedback_median_rounds=float(np.median(rounds)) if len(rounds) else None,
                feedback_ge64=int((rounds>=64).sum()))


def check(tables):
    """Validate a completed path from raw tables independently of its scorecard."""
    j = tables['jobs'].set_index('job_id',verify_integrity=True)
    c = tables['centers'].set_index('dc',verify_integrity=True).sort_index()
    _require(list(c.index)==list(range(len(c))),'center index')
    _require(j.settled.notna() & (j.settled>=j.arrival),'unfinished orders')
    return dict(verified=True,**_cash(tables,j,c),**_power(tables,j,c),
                **_sales(tables,j),**_market(tables,j,c))


if __name__=='__main__':
    import sys
    for arg in sys.argv[1:]:
        path = Path(arg)
        tables = {name: pd.read_parquet(path/(name+'.parquet')) for name in
                  'jobs orders bids centers ledger grid quotes feedback sales'.split()}
        print(json.dumps(dict(folder=str(path),**check(tables)), allow_nan=False))
