"""Independent post-run audit of the hybrid market. Never imported by a policy."""
import numpy as np
import pandas as pd

from arena_v5.verify import verify, _verify_market, _require, _check, EPS
from arena_v5.market import keyed_rng


def _local(j, orders, bids, c):
    """Reconstruct the upload queues immediately before each private invitation."""
    clocks = np.full((4, 4), -np.inf)
    prior = np.empty((len(j), 4))
    own, ex, ready = j.owner.to_numpy(int), j.executor.to_numpy(int), j.earliest.to_numpy(float)
    for i in np.lexsort((j.job_id.astype(str).to_numpy(), j.arrival.to_numpy())):
        prior[i] = clocks[own[i]]
        if ex[i] != own[i]:
            clocks[own[i], ex[i]] = ready[i]
    _verify_market(j, orders, bids, c, prior)


def _public(j, orders, bids, c, seed):
    """Check four invited centers, first-price transfers and the original public records."""
    ids = pd.Index(j.job_id)
    o = orders.set_index('job_id').loc[ids]
    _require((o.owner == -1) & o.ask & (o.executor == j.executor.to_numpy()), 'public invitation')
    _check(o.time, j.arrival, 'public call clock')
    _check(o.cutoff, j.due, 'public delivery cutoff')
    _check(o.hours, j.contract * j.gpu_count, 'public contract hours')
    _require(j.asked & ~j.outsourced & (j.owner == j.executor) & (j.arrival >= 0), 'public assignment')
    _require((j[['auction', 'credit', 'payment', 'transfer']].to_numpy() == 0).all(), 'public internal transfer')
    _require(bids.bidder.isin(range(4)) & (bids.owner == -1), 'public bidder')
    _require(not bids.duplicated(['job_id', 'bidder']).any(), 'duplicate public response')
    idx = ids.get_indexer(bids.job_id)
    def counts(mask):
        return np.bincount(idx[mask], minlength=len(j))
    _require(np.bincount(idx, minlength=len(j)) == 4, 'four responses to each public call')
    valid = bids.status.eq('valid').to_numpy()
    won = bids.won.to_numpy(bool)
    _require(~won | valid, 'invalid public winner')
    _check(counts(valid), o.valid, 'public valid offers')
    _check(counts(bids.status.ne('pass').to_numpy()), o.registered, 'public registration')
    rejected = j.status.eq('rejected').to_numpy()
    _check(counts(won), (~rejected).astype(int), 'public winner cardinality')
    no = j.loc[rejected]
    _require((no.owner == -1) & (no.customer == 0) & (no.fine == 0)
             & no.start.isna() & no.end.isna() & no.target.isna(), 'rejection without contract')
    _check(no.settled, no.arrival, 'public rejection time')
    yes = j.loc[~rejected]
    _require((yes.booking == 'firm') & yes.start.notna() & (yes.target == yes.start)
             & (yes.customer <= yes.budget + EPS), 'public commitment')
    _check(yes.customer, yes.unit_price * yes.contract * yes.gpu_count, 'first-price public revenue')
    good = bids.loc[valid]
    z = idx[valid]
    offer = good.unit_price.to_numpy(float)
    start = good.start.to_numpy(float)
    finish = start + j.est.to_numpy()[z]
    _require(np.isfinite(offer) & (offer >= 0) & (start + EPS >= j.arrival.to_numpy()[z])
             & (finish <= j.due.to_numpy()[z] + EPS), 'public price and time window')
    _require(good.booking.eq('firm'), 'public booking')
    ticks = offer / c['tick_aud_per_gpu_h']
    _check(ticks, np.rint(ticks), 'public bid tick', 1e-7)
    _check(good.finish, finish, 'public forecast finish')
    gross = offer * (j.gpu_count * j.contract).to_numpy()[z]
    _check(good.all_in, gross, 'public ranking cost')
    rank = np.array([round(float(n), c['tie_decimals_aud']) for n in gross])
    low = np.full(len(j), np.inf)
    np.minimum.at(low, z, rank)
    budget = np.array([round(float(n), c['tie_decimals_aud']) for n in j.budget])
    _require((low <= budget) == ~rejected, 'budget qualification')
    if 'best_cost' in o:
        has = np.isfinite(low)
        _check(o.best_cost.to_numpy(float)[has], low[has], 'best public offer')
    selected = won[valid]
    _require(rank[selected] == low[z[selected]], 'nonminimum public sale')
    chosen = j.iloc[z[selected]]
    _check(chosen.owner, good.bidder.to_numpy()[selected], 'public owner')
    _check(chosen.unit_price, offer[selected], 'public signed bid')
    _check(chosen.start, start[selected], 'public signed start')
    minima = (rank == low[z]) & ~rejected[z]
    ties = np.flatnonzero(np.bincount(z[minima], minlength=len(j)) > 1)
    if seed is not None:
        sellers = good.bidder.to_numpy(int)
        for k in ties:
            options = np.sort(sellers[minima & (z == k)])
            rng = keyed_rng(int(seed), ids[k])
            _require(options[int(rng.integers(len(options)))] == j.owner.iat[k], 'keyed public lottery')
    return dict(verified_public=len(j), verified_public_wins=len(yes), verified_rejected=len(no),
                public_ties=len(ties), public_lottery_checked=seed is not None)


def verify_path(y, hw, cpu, hours, off, c, x):
    """Verify source integrity, both markets, realized service, power and cash."""
    j = y['jobs'].reset_index(drop=True)
    o, b = y['orders'], y['bids']
    _require(j.job_id.is_unique and o.job_id.is_unique and x.job_id.is_unique
             and len(j) == len(o) == len(x) and o.job_id.isin(j.job_id).all()
             and b.job_id.isin(j.job_id).all(), 'unique order cohort and decision records')
    source = x.assign(job_id=x.job_id.astype(str)).set_index('job_id')
    frozen = j.assign(job_id=j.job_id.astype(str), owner=j.frozen_owner, customer=j.budget).set_index('job_id')
    pd.testing.assert_frame_equal(source, frozen.loc[source.index, source.columns],
                                  check_exact=True, check_dtype=False)
    public = j.public.to_numpy(bool)
    _require(j.public.notna().all() and (j.loc[~public, 'owner'] == j.loc[~public, 'frozen_owner']).all()
             and (j.loc[~public, 'customer'] == j.loc[~public, 'budget']).all(), 'private contract changed')
    call = o.job_id.isin(j.loc[public, 'job_id'])
    reply = b.job_id.isin(j.loc[public, 'job_id'])
    report = _public(j[public], o[call], b[reply], c, x.attrs.get('seed', c.get('seed')))
    _local(j[~public], o[~call], b[~reply], c)
    # V5 fields refer exclusively to bilateral sales. Project public winners
    # onto that schema for the physical + accounting audit only. No new rows,
    # monetary amounts, intervals, owner or executor assignments are introduced.
    signed = j.loc[j.status.ne('rejected')].copy()
    signed.loc[signed.public, ['unit_price', 'booking', 'asked']] = [0., 'local', False]
    result = verify(signed, y['grid'], y['centers'], hw, cpu, hours, offset=off,
                    config=c, ledger_events=y['ledger'])
    _require(result['verified_jobs'] + report['verified_rejected'] == (j.arrival >= 0).sum(),
             'signed plus rejected arrivals')
    result.update(verified_arrivals=int((j.arrival >= 0).sum()), **report)
    return result
