"""Independent audit of a finished path. Never called by decision policies."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
B = HERE.parent / 'benchmark_v2' / 'configs'
POLICY = json.loads((HERE/'config.json').read_text())
NET = json.loads((B/'ieee33.json').read_text())
MODEL = json.loads((B/'model.json').read_text())
GRID = json.loads((B/'gridbench.json').read_text())
EPS = 1e-9


def _require(ok, what):
    if not np.all(ok):
        raise ValueError(f"verification failure: {what}")


def _check(a, b, label, tolerance=1e-8):
    gap = float(np.max(abs(np.asarray(a, float) - np.asarray(b, float)), initial=0))
    _require(gap <= tolerance, f'{label} max difference {gap:g}')
    return gap


@lru_cache(None)
def _external():
    p = HERE.parent/'arena_time'/'aemo_5min.csv'
    return pd.read_csv(p)[['TOTALDEMAND','RRP']].to_numpy().reshape(-1, 3, 2).mean(1)


def _occupancy(j, edges, executor, cap, cpu_caps):
    # [a,b) half-open service. Retire all jobs at a boundary before adding new ones.
    out = np.zeros((len(edges)-1, 4))
    gpu_peak = np.zeros(4)
    cpu_peak = np.zeros(4)
    for site in range(4):
        jobs = j.loc[(executor == site) & j.start.notna()]
        if not len(jobs):
            continue
        times = np.r_[jobs.start, jobs.end]
        delta = np.r_[jobs.gpu_count, -jobs.gpu_count]
        dcpu = np.r_[jobs.cpu, -jobs.cpu]
        order = np.lexsort((delta, times))
        t = times[order]
        g = delta[order].cumsum()
        c = dcpu[order].cumsum()
        _require((g >= 0) & (g <= cap[site]), f'GPU capacity at DC{site+1}')
        _require((c >= 0) & (c <= cpu_caps[site]), f'CPU capacity at DC{site+1}')
        gpu_peak[site], cpu_peak[site] = g.max(), c.max()
        # Integrate the step function independently at every meter boundary.
        total = np.r_[0., np.cumsum(np.diff(t) * g[:-1])]
        idx = np.searchsorted(t, edges, side='right') - 1
        integral = np.where(idx < 0, 0., total[idx] + g[idx] * (edges - t[idx]))
        out[:, site] = np.diff(integral)
        _check(out[:, site].sum(), ((jobs.end-jobs.start)*jobs.gpu_count).sum(),
               'integrated GPU-hours')
    return out, gpu_peak, cpu_peak


def _radial(background, mw, net):
    # Explicit tree aggregation and voltage propagation; does not call Grid.
    a = np.array(NET['branch'])
    parent = a[:,1].astype(int)-1
    child = a[:,2].astype(int)-1
    dist = np.array(NET['pct'])/sum(NET['pct'])
    business = background[:,None]*dist
    demand = business.copy()
    load = business.copy()
    buses = np.array(MODEL['buses33'])-1
    demand[:, buses] += mw
    load[:, buses] += net
    reactive = business * MODEL['power_factor_tangent']
    order = np.argsort(child)
    _require((child[order] == np.arange(1,33)) & (parent < child), 'radial topology')
    for k in order[::-1]:
        for matrix in (demand, load, reactive):
            matrix[:,parent[k]] += matrix[:,child[k]]
    voltage = np.ones_like(load)
    for k in order:
        f, t = parent[k], child[k]
        voltage[:,t] = voltage[:,f] - (a[k,3]*load[:,t] + a[k,4]*reactive[:,t])/NET['kV']**2
    _require((voltage >= NET['vlim'][0]-1e-8) & (voltage <= NET['vlim'][1]+1e-8), 'voltage')
    before = (np.abs(demand[:,child])/NET['MW']).max(1)
    after = (np.abs(load[:,child])/NET['MW']).max(1)
    _require(after <= 1+1e-8, 'radial line overload')
    return dict(radial_before_pct=100*before, radial_max_pct=100*after,
                voltage_min=voltage.min(1), voltage_max=voltage.max(1))


def _power(g, hw, busy, q, offset):
    idle, beta, cap = map(np.asarray, hw)
    mw = idle + 4 * beta * busy
    dd = g.demand_mw.to_numpy()
    base = g.base_price.to_numpy()
    if offset is not None:
        k = int(offset)*4+q
        tape = _external()
        _require((k >= 0) & (k < len(tape)), 'external clock')
        _check(tape[k], np.column_stack([dd, base]), 'external market data')
    background = dd * MODEL['base33_MW_at_10000'] / 10000
    firm = idle + GRID['branch_firm_fraction'] * beta * cap
    shared = idle.sum() + GRID['shared_firm_fraction'] * (beta*cap).sum()
    limit_shared = background + shared
    branch_cap = idle + beta*cap - firm
    common_cap = firm.sum()-shared
    slope = GRID['branch_premium_at_rating_AUD_MWh']/branch_cap
    slope0 = GRID['shared_premium_at_rating_AUD_MWh']/common_cap
    # Monotone reserve supply inversion, separate from production active-set logic.
    low = np.zeros(len(q))
    high = np.full(len(q), common_cap*slope0)
    for _ in range(48):
        h = (low+high)/2
        lack = (np.minimum(mw-h[:,None]/slope, firm).sum(1)-h/slope0) > shared
        low = np.where(lack, h, low)
        high = np.where(lack, high, h)
    common = low/slope0
    local = np.maximum(mw-firm, low[:,None]/slope)
    price = base[:,None]+slope*local
    net = mw-local
    backup = common+local.sum(1)
    utility = background+mw.sum(1)-backup
    _require((net >= -EPS) & (net <= firm+EPS) & (local <= branch_cap+EPS), 'local imports')
    _require((utility >= -EPS) & (utility <= limit_shared+EPS), 'shared imports')
    audit = _radial(background, mw, net)
    shared_after = 100 * utility / limit_shared
    shared_before = 100 * (background+mw.sum(1))/limit_shared
    site_after = 100 * (net/firm).max(1)
    site_before = 100 * (mw/firm).max(1)
    cost = base*(background+mw.sum(1))+.5*(slope0*common**2+local**2@slope)
    audit.update(hour=q*.25, closed_h=(q+1)*.25, base_mw=background,
                 dc_mw=mw.sum(1), utility_mw=utility, common_limit_mw=limit_shared,
                 balance_mw=np.zeros(len(g)), backup_mw=backup, shared_mw=common,
                 shared_after_pct=shared_after, shared_before_pct=shared_before,
                 site_before_pct=site_before, site_after_pct=site_after,
                 pre_max_line_pct=np.maximum.reduce([shared_before, site_before, audit['radial_before_pct']]),
                 max_line_pct=np.maximum.reduce([shared_after, site_after, audit['radial_max_pct']]),
                 generation_cost=.25*cost)
    for col, expected in audit.items():
        _check(g[col], expected, col)
    bill = .25 * price * mw
    err = {}
    for label, arr in [('busy_h',busy), ('mw',mw), ('price',price), ('bill',bill),
                       ('local_mw',local), ('net_mw',net), ('premium',price-base[:,None])]:
        err[label] = _check(g[[label+str(i) for i in range(1,5)]], arr, label)
    vis = g[['published'+str(i) for i in range(1,5)]].to_numpy()
    _require(np.allclose(vis, price, rtol=0, atol=1e-8) or
             np.allclose(vis, base[:,None], rtol=0, atol=1e-8), 'published prices')
    return bill[q >= 0].sum(0), dict(max_meter_error_h=err['busy_h'], max_price_error=err['price'],
                                     max_bill_error=err['bill'], max_power_error_mw=err['mw'])


def _verify_market(j, orders, bids, cfg, prior_upload):
    """Check route certificates, all submitted offers and the accepted minimum."""
    ids = pd.Index(j.job_id.astype(str))
    _require(len(orders)==len(ids) and orders.job_id.astype(str).is_unique and
             orders.job_id.astype(str).isin(ids).all(), 'one decision per arrival')
    o = orders.set_index(orders.job_id.astype(str)).loc[ids]
    for name in ['owner','executor']:
        _check(o[name], j[name], 'decision '+name)
    arrival = j.arrival.to_numpy(float)
    due = j.due.to_numpy(float)
    est = j.est.to_numpy(float)
    called = o.ask.to_numpy(bool)
    traded = (j.executor!=j.owner).to_numpy()
    _check(o.time,arrival,'decision time')
    _require(called == j.asked.to_numpy(bool),'decision vs billed inquiry')
    _require((o.registered>=0)&(o.registered<=3)&(o.valid>=0)&(o.valid<=o.registered),
             'registration counts')
    reason = np.select([arrival<0, ~called, o.registered.to_numpy()==0, o.valid.to_numpy()==0, traded],
                       ['warm','local','no_registration','no_bids','sold'],default='owner_declined')
    _require(o.decision.to_numpy()==reason,'deal and registration outcome')
    if 'published_through' in o:
        closed = o.published_through.to_numpy(float)
        _require(np.isnan(closed) | (closed < np.floor(4*arrival)), 'unclosed price disclosed')
    if 'route' in o:
        candidate = o.feasible_start.to_numpy(float)
        fallback = o.fallback_start.to_numpy(float)
        _require(np.isnan(candidate) | ((candidate+EPS>=arrival) & (candidate+est<=due+EPS)),
                 'illegal local feasibility certificate')
        declared = np.isnan(fallback)|(fallback+est>due)
        _require((o.originally_rescue.to_numpy(bool)==declared) | ~called, 'declared rescue')
        rule = cfg.get('route_rule','legacy')
        _require(rule in ('legacy','proof','normal_only'), 'route rule')
        rescue = {'legacy':declared,'proof':np.isnan(candidate),
                  'normal_only':np.zeros(len(j),bool)}[rule]
        _require(o.route.to_numpy()==np.where(called,np.where(rescue,'rescue','normal'),'none'),
                 'normal vs rescue classification')
        cutoff = np.minimum(due+cfg['rescue_grace_h']*rescue,j.hard.to_numpy())
        _require(o.cutoff.isna().to_numpy()==~called, 'cutoff availability')
        _check(o.cutoff.to_numpy(float)[called],cutoff[called],'legal bid cutoff',EPS)
    else:
        cutoff = j.hard.to_numpy()
    if bids is None:
        return
    _require(len(bids)==3*called.sum() and not bids.duplicated(['job_id','bidder']).any(),
             'one response per invited seller')
    idx = ids.get_indexer(bids.job_id.astype(str))
    _require((idx>=0)&called[idx], 'uninvited response')
    seller = bids.bidder.to_numpy(int)
    _require(bids.bidder.isin(range(4)) & (bids.bidder!=bids.owner),'seller identity')
    _check(bids.owner,j.owner.to_numpy()[idx],'invitation owner')
    valid = bids.status.to_numpy()=='valid'
    won = bids.won.to_numpy(bool)
    _require(~won | valid, 'invalid bid won')
    def counts(mask):
        return np.bincount(idx[mask],minlength=len(ids))
    _check(o.registered,counts(bids.status.to_numpy()!='pass'),'registration count')
    _check(o.valid,counts(valid),'valid count')
    _require(counts(won)==traded, 'winner count')
    if not valid.any():
        return
    z = idx[valid]
    seller = seller[valid]
    good = bids.loc[valid]
    if 'booking' in j:
        mode = cfg['booking_mode']
        allowed = ('firm','soft') if mode=='choice' else (mode,)
        _require(good.booking.isin(allowed),'invalid booking offered')
    def duration(data):
        volume = data.to_numpy()[z]
        return np.where(volume>0,(volume*8000/np.asarray(cfg['network_mbps'])[seller]
                        +np.asarray(cfg['rtt_s'])[seller]/2)/3600,0.)
    start = good.start.to_numpy(float)
    finish = start+est[z]+duration(j.output_data_size)
    earliest = np.maximum(arrival[z],prior_upload[z,seller])+duration(j.input_data_size)
    _require((start+EPS>=earliest)&(finish<=cutoff[z]+EPS), 'unfulfillable bid window')
    _check(good.finish,finish,'bid return time',EPS)
    price = good.unit_price.to_numpy(float)
    _require(np.isfinite(price)&(price>=0),'invalid sealed price')
    units = price/cfg['tick_aud_per_gpu_h']
    _check(units,np.rint(units),'sealed price tick',1e-7)
    amount = price*(j.contract*j.gpu_count).to_numpy()[z]
    fee = (j.input_data_size+j.output_data_size).to_numpy()[z]*np.asarray(cfg['transfer_per_gb'])[seller]
    score = amount+fee+np.maximum(finish-due[z],0)*j.delay_penalty_rate.to_numpy()[z]
    _check(good.all_in,score,'ranking cost')
    # Score formation was checked above. Apply the exact public tie rule to
    # recorded scores to avoid changing a half-tick by reordering float sums.
    scale = cfg['tie_decimals_aud']
    def rounded(values):
        return np.asarray([round(float(value),scale) for value in values])
    ranks = rounded(good.all_in)
    best = np.full(len(ids),np.inf)
    np.minimum.at(best,z,ranks)
    winner = won[valid]
    _require(ranks[winner]==best[z[winner]],'buyer accepted nonminimum offer')
    if 'best_cost' in o:
        _require(rounded(o.best_cost.to_numpy(float)[z])==best[z],'recorded minimum')
    awarded = j.iloc[z[winner]]
    _check(awarded.executor,seller[winner],'contract seller')
    _check(awarded.unit_price,price[winner],'contract first price')
    _check(awarded.target,start[winner],'signed start')
    if 'booking' in awarded:
        _require(awarded.booking.to_numpy()==good.booking.to_numpy()[winner],'signed booking')


def _verify_events(events, j, grid):
    """Rebuild every dated journal event, including meter rows, without netting."""
    _require(events.dc.isin(range(4)), 'event center')
    _require(np.isfinite(events[['time','amount']].to_numpy(float)), 'nonfinite event')
    power = events.item == 'electricity'
    el = events.loc[power]
    _require(el.job_id.isna().all() and not el.duplicated(['dc','time']).any(),
             'duplicate or assigned meter entry')
    q = grid.loc[grid.q>=0]
    bills = q[[f'bill{i}' for i in range(1,5)]].to_numpy()
    k,sites = np.nonzero(bills)
    el = el.sort_values(['time','dc'])
    _require(len(el)==len(k),'missing or extra meter entry')
    _check(el.dc,sites,'meter entry site')
    _check(el.time,q.closed_h.to_numpy()[k],'meter entry time')
    _check(el.amount,bills[k,sites],'meter entry bill')
    cash = events.loc[~power]
    _require(cash.job_id.notna().all() and not cash.duplicated(['item','job_id']).any(),
             'missing job ID or duplicate contract event')
    amounts = {'revenue':'customer','auction':'auction','transfer':'transfer','fines':'fine',
               'bought':'payment','sold':'payment'}
    if 'credit' in j:
        amounts.update(credit_in='credit',credit_out='credit')
    _require(cash.item.isin(amounts), 'unknown ledger entry')
    live = j.loc[j.arrival>=0].set_index('job_id')
    for item, key in amounts.items():
        entry = cash.loc[cash.item==item]
        source = live.loc[live[key]!=0]
        _require(len(source)==len(entry) and entry.job_id.isin(source.index).all(),
                 'missing or extra event '+item)
        booked = source.loc[entry.job_id]
        who = 'executor' if item in ('sold','credit_out') else 'owner'
        when = 'arrival' if item in ('revenue','auction','transfer') else 'settled'
        _check(entry.dc,booked[who],item+' counterparty')
        _check(entry.time,booked[when],item+' timestamp',EPS)
        _check(entry.amount,booked[key],item+' amount',EPS)


def verify(jobs, grid, centers, hw, cpu_caps, hours=168, *, offset=None, config=None, source=None,
           orders=None, bids=None, ledger_events=None):
    """Verify one closed path. Optional source permits detection of missing orders too."""
    j, g = jobs, grid
    cfg = POLICY if config is None else {**POLICY, **config}
    _require(j.job_id.notna().all() and j.job_id.astype(str).is_unique, 'missing or duplicated job ID')
    if source is not None:
        _require(source.job_id.is_unique and len(source)==len(j), 'source cardinality')
        original = source.assign(job_id=source.job_id.astype(str)).set_index('job_id')
        _require(original.index.is_unique and original.index.isin(j.job_id.astype(str)).all(), 'missing order')
        replay = j.assign(job_id=j.job_id.astype(str)).set_index('job_id').loc[original.index]
        for col in original.columns:
            if pd.api.types.is_numeric_dtype(original[col]):
                _check(replay[col], original[col], 'source '+col, EPS)
            else:
                _require(np.array_equal(replay[col], original[col]), 'source '+col)
    _require(sorted(centers.dc.tolist()) == [0,1,2,3], 'center IDs')
    c = centers.sort_values('dc')
    if 'gpus' in c:
        _check(c.gpus, hw[2], 'registered GPU capacity')
    if 'cpus' in c:
        _check(c.cpus, cpu_caps, 'registered CPU capacity')
    _require((j.owner.isin(range(4))) & (j.executor.isin(range(4))), 'invalid center')
    owner, executor = j.owner.to_numpy(int), j.executor.to_numpy(int)
    trade = owner != executor
    if 'outsourced' in j:
        _require(trade == j.outsourced.to_numpy(), 'assignment vs trade flag')
    _require(~trade | j.transferable.to_numpy(bool), 'nontransferable job sold')
    fields = ('actual est reserve contract arrival due hard cpu gpu_count customer delay_penalty_rate '
              'termination_penalty input_data_size output_data_size transfer payment auction fine settled')
    _require(np.isfinite(j[fields.split()].to_numpy(float)), 'nonfinite order field')
    _require((j.gpu_count >= 1) & (j.cpu >= 0) & (j.gpu_count%1==0) & (j.cpu%1==0), 'request size')
    _require((j.actual>0) & (j.est>0) & (j.reserve>=j.est) & (j.contract>0), 'duration')
    _require((j.arrival < hours) & (j.arrival <= j.due) & (j.due < j.hard), 'contract clock')
    _require((j.termination_penalty+EPS>=j.delay_penalty_rate*(j.hard-j.due))
             & (j.delay_penalty_rate>=0), 'nonmonotone penalty')
    _require((j.input_data_size>=0) & (j.output_data_size>=0), 'data size')
    q = g.q.to_numpy(int)
    _require(len(q)>0 and q[0]<=0 and q[-1]+1>=hours*4 and np.all(np.diff(q)==1) and
             np.array_equal(q,g.q), 'meter clock')
    edges = np.arange(q[0], q[-1]+2)*.25
    _require((j.arrival>=edges[0]-EPS) & (j.settled<=edges[-1]+EPS), 'incomplete billing period')
    started = j.start.notna().to_numpy()
    _require(started == j.end.notna(), 'partial interval')
    a, b = j.start.to_numpy(float), j.end.to_numpy(float)
    _require(~started | ((a>=j.arrival-EPS) & (a<b) & (b<=j.hard+EPS)), 'execution bounds')
    _check(b[started], np.minimum(a+j.actual, j.hard)[started], 'physical end', EPS)
    def transit(gb):
        net = np.asarray(cfg['network_mbps'])[executor]
        rtt = np.asarray(cfg['rtt_s'])[executor]
        return np.where(trade & (gb>0), (8000*gb/net + .5*rtt)/3600, 0.)
    # Reconstruct both serialized channels directly from order and finish times.
    arrival = j.arrival.to_numpy(float)
    jid = j.job_id.astype(str).to_numpy()
    inbound, outbound = transit(j.input_data_size), transit(j.output_data_size)
    ready = arrival.copy()
    sent = np.full((4,4), -np.inf)
    prior_upload = np.empty((len(j),4))
    for i in np.lexsort((jid,arrival)):
        prior_upload[i] = sent[owner[i]]
        if not trade[i]:
            continue
        edge = owner[i], executor[i]
        ready[i] = max(sent[edge], arrival[i]) + inbound[i]
        sent[edge] = ready[i]
    if 'earliest' in j:
        _check(ready, j.earliest, 'upload completion')
    _require(~started | (a+EPS>=ready), 'transit')
    if 'target' in j:
        target = j.target.to_numpy(float)
        _require(~trade | ((target+EPS>=ready) &
                (target+j.est+outbound <= j.hard+EPS)), 'impossible promised window')
        _require(~trade | ~started | (a+EPS>=target), 'premature remote start')
    complete = a + j.actual.to_numpy()
    returned = np.full((4,4), -np.inf)
    hard = j.hard.to_numpy()
    for i in np.lexsort((jid, complete)):
        if not (trade[i] and complete[i] <= hard[i]):
            continue
        edge = executor[i], owner[i]
        complete[i] = max(complete[i], returned[edge]) + outbound[i]
        returned[edge] = max(returned[edge], min(hard[i], complete[i]))
    ok = started & (complete<=j.hard.to_numpy())
    expected = np.where(ok,np.where(complete<=j.due,'on_time','late'),'terminated')
    _require(expected == j.status.to_numpy(), 'delivery status')
    _check(j.settled, np.where(ok, complete, j.hard), 'settlement time', EPS)
    fine = np.where(ok,np.maximum(0,complete-j.due)*j.delay_penalty_rate,j.termination_penalty)
    _check(j.fine, fine, 'single contract penalty')
    price = j.unit_price.to_numpy(float)
    _require(~trade | (np.isfinite(price) & (price>=0)), 'invalid price')
    _require(trade | np.isnan(price) | (price==0), 'spurious unit price')
    tick = cfg['tick_aud_per_gpu_h']
    _check(price[trade]/tick, np.rint(price[trade]/tick), 'quote precision', 1e-7)
    payment = np.where(ok & trade, price*j.gpu_count*j.contract, 0.)
    _check(j.payment,payment,'first-price execution fee')
    bilateral = any(col in j for col in ('booking','credit','b2b_due'))
    if bilateral:
        _require({'booking','credit','b2b_due','target'} <= set(j),'missing contract fields')
        cap = float(cfg['credit_cap'])
        span = float(cfg['credit_hours'])
        _require(np.isfinite(cap) and 0<=cap<=1 and np.isfinite(span) and span>0,
                 'invalid credit parameters')
        mode = cfg['booking_mode']
        allowed = ('firm','soft') if mode=='choice' else (mode,)
        _require(mode in ('firm','soft','choice') and
                 np.all(np.where(trade,j.booking.isin(allowed),j.booking=='local')), 'booking mode')
        firm = (j.booking=='firm').to_numpy()
        _require(np.all(started[firm]) and np.array_equal(a[firm],target[firm]), 'firm start broken')
        due = np.maximum(j.due.to_numpy(),target+j.est.to_numpy()+outbound)
        _require(j.b2b_due.isna().to_numpy()==~trade, 'missing or spurious service deadline')
        _check(j.b2b_due.to_numpy(float)[trade],due[trade],'signed service deadline',EPS)
        gross = price*(j.gpu_count*j.contract).to_numpy()
        factor = np.where(ok,np.clip((complete-due)/span,0.,1.),1.)
        credit = np.where(trade,gross*cap*factor,0.)
        _check(j.credit,credit,'independent service credit',EPS)
    transfer = (j.input_data_size+j.output_data_size)*np.asarray(cfg['transfer_per_gb'])[executor]*trade
    _check(j.transfer,transfer,'transfer fee')
    auction = j.auction.to_numpy()
    _require((auction==0) | np.isclose(auction, cfg['auction_cost'],rtol=0,atol=EPS), 'auction fee')
    _require(~trade | (abs(auction-cfg['auction_cost'])<=EPS), 'missing auction fee')
    _require((auction==0) | j.transferable.to_numpy(bool), 'prohibited auction')
    if 'asked' in j:
        called = j.asked.to_numpy(bool)
        _require(~trade | called, 'uninvited transaction')
        _require(~called | (j.transferable.to_numpy(bool) & (arrival>=0)), 'forbidden invitation')
        _check(auction,called*cfg['auction_cost'],'auction count')
    if orders is not None:
        _verify_market(j,orders,bids,cfg,prior_upload)
    elif bids is not None:
        raise ValueError('Bids require an order log')
    busy, gpu_peak, cpu_peak = _occupancy(j,edges,executor,hw[2],cpu_caps)
    elec, audit = _power(g,hw,busy,q,offset)
    live = j.arrival.to_numpy() >= 0
    def total(amount, who=owner):
        return np.bincount(who[live],np.asarray(amount)[live],minlength=4)
    ledger = dict(revenue=total(j.customer), fines=total(fine), transfer=total(transfer),
                  auction=total(auction), bought=total(payment), sold=total(payment,executor),
                  electricity=elec)
    ledger['profit'] = (ledger['revenue']+ledger['sold']-ledger['bought']-ledger['fines']
                        - ledger['transfer']-ledger['auction']-elec)
    if bilateral:
        ledger.update(credit_in=total(credit),credit_out=total(credit,executor))
        ledger['profit'] += ledger['credit_in']-ledger['credit_out']
        _check(c.credit_in.sum(),c.credit_out.sum(),'service credit conservation')
        audit.update(verified_firm=int(firm.sum()),verified_soft=int((trade&~firm).sum()),
                     verified_credit_aud=float(credit.sum()))
    if ledger_events is not None:
        _verify_events(ledger_events,j,g)
        audit.update(verified_events=len(ledger_events))
    for name, val in ledger.items():
        err = _check(c[name],val,'ledger '+name,1e-7)
        if name=='profit':
            audit['max_profit_error'] = err
    _check(c.bought.sum(),c.sold.sum(),'money conservation')
    audit.update(verified=True, verified_jobs=int(live.sum()), verified_trades=int((trade & live).sum()),
                 verified_intervals=len(g), verified_peak_gpu=int(gpu_peak.max()), verified_peak_cpu=int(cpu_peak.max()))
    return audit
