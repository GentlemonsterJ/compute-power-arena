"""Post-settlement statistics for Arena V2. No agent or environment imports."""
import argparse
import gzip
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
KEY = ['arm', 'dataset', 'offset', 'seed']
DIMS = ['arm', 'dataset']
DS = {'kestrel': 'Kestrel H100', 'alibaba': 'Alibaba A100'}
DEFAULT_WINDOWS = {'kestrel': [288, 552], 'alibaba': [1320, 2160]}
THRESHOLDS = [('noise', 1e-10), ('cent', .01), ('ten', .10), ('dollar', 1.)]


def pct(n, d):
    return n * 100 / d if d else np.nan


def rate(mask):
    return np.mean(mask) * 100 if len(mask) else np.nan


def groups(keys, j, m, strong):
    w = (j.gpu * j.actual).to_numpy()
    n = len(j)
    cols = {'mobile': j.transferable, 'call': j.asked, 'registration': m.registration,
            'multi': m.multi, 'trade': j.outsourced, 'ten': strong, 'ontime': j.on_time,
            'late': j.success & ~j.on_time, 'failed': ~j.success, 'unstarted': j.start.isna(),
            'zero_wait': j.actual <= j.due - j.arrival + 1e-9}
    masks = {k: np.asarray(v, bool) for k, v in cols.items()}
    out = []
    duration = pd.cut(j.actual, [-np.inf, 1, 6, 24, 72, np.inf],
                      labels=['≤1h', '1–6h', '6–24h', '24–72h', '>72h'])
    for dim, arr in [('business', j.business), ('tier', j.tier), ('duration', duration)]:
        assert not arr.isna().any(), (keys, dim)
        for label in pd.unique(arr):
            idx = np.asarray(arr == label)
            k = idx.sum()
            h = w[idx].sum()
            row = dict(**keys, dimension=dim, category=str(label), jobs=k, reference_h=h,
                       order_share_pct=pct(k, n), workload_share_pct=pct(h, w.sum()),
                       fine=j.fine.to_numpy()[idx].sum(), revenue=j.customer.to_numpy()[idx].sum(),
                       mae=np.abs(j.est.to_numpy()[idx]-j.actual.to_numpy()[idx]).mean())
            for name, mask in masks.items():
                val = (mask & idx).sum()
                row.update({name+'_n': val, name+'_pct': pct(val, k), name+'_work_pct': pct(w[mask & idx].sum(), h)})
            out.append(row)
    return out


def centers(keys, p, j, role_events, markets, n_hours, dt, mw, prices, busy, caps):
    book = pd.read_csv(p/'ledger.csv').sort_values('dc')
    assert book.dc.tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(book.sold.sum(), book.bought.sum(), atol=1e-8)
    np.testing.assert_allclose(book.profit, book.revenue+book.sold-book.bought-book.energy_cost-
                               book.transfer-book.fines-book.inquiry, atol=1e-8)
    rows = []
    for z in book.to_dict('records'):
        i = z['dc']-1
        signed = j.owner == i
        executed = j.executor == i
        imm = executed & j.outsourced
        out = signed & j.outsourced
        incoming, outgoing = imm.sum(), out.sum()
        # A single burst can include both roles. Record same-hour coexistence
        # separately from direction changes between hours with net imports/exports.
        events = role_events[i]
        sign_by_hour = defaultdict(int)
        signs_by_hour = defaultdict(set)
        for sec, sign in events:
            sign_by_hour[sec//3600] += sign
            signs_by_hour[sec//3600].add(sign)
        net = [np.sign(v) for _, v in sorted(sign_by_hour.items()) if v]
        role_flips = sum(a != b for a, b in zip(net, net[1:]))
        sides = {sgn for _, sgn in events}
        assert sum(sign == 1 for _, sign in events) == outgoing
        assert sum(sign == -1 for _, sign in events) == incoming
        inv, reg, bid = markets[:, i]
        row = dict(**keys, **z, net=z['sold']-z['bought'], owned=int(signed.sum()),
                   assigned=int(executed.sum()), started=int((executed & j.start.notna()).sum()),
                   incoming=incoming, outgoing=outgoing, both=int(len(sides) == 2),
                   switches=role_flips, both_in_hour=sum(len(s)==2 for s in signs_by_hour.values()),
                   buyer_hours=sum(x > 0 for x in net), seller_hours=sum(x < 0 for x in net),
                   incoming_h=j.worked_h[imm].sum(), outgoing_h=j.worked_h[out].sum(),
                   executed_h=j.worked_h[executed].sum(),
                   invited=inv, registered=reg, bids=bid, participation_pct=pct(reg, inv),
                   bid_win_pct=pct(incoming, bid), outsource_pct=pct(outgoing, signed.sum()),
                   mean_win_price=j.locked_price[imm].mean(),
                   owner_sla_pct=pct((signed & ~j.on_time).sum(), signed.sum()),
                   energy_active_mwh=mw[:, i].sum()*dt,
                   mean_node_price=prices[:, i].mean(),
                   utilization_pct=pct(busy[:, i].sum()*dt, n_hours*caps[i]))
        rows.append(row)
    return rows


def stats(task):
    p, meta, controls = task
    row = meta.copy()
    keys = {k: row[k] for k in KEY}
    h = int(row['hours'])
    w = float(row.get('warm', row.get('w', controls.get('warm',24))))
    raw = pd.read_parquet(p/'jobs.parquet')
    j = raw[(raw.arrival >= w) & (raw.arrival < w+h)].copy()
    n = len(j)
    assert row['jobs'] == n and j.job_id.is_unique, (keys, n, row['jobs'])
    if 'business' not in j:
        j['business'] = 'legacy'
    ids = j.job_id.astype(str).to_list()
    lookup = dict(zip(ids, range(n)))
    m = pd.read_parquet(p/'trade_orders.parquet')
    m.index = m.job_id.astype(str)
    m = m.loc[ids]
    assert len(m) == n
    comp = pd.read_parquet(p/'competition.parquet')
    for name, threshold in THRESHOLDS:
        passed = set()
        if len(comp):
            ok = comp.competitive & (comp.margin_loss > threshold) & (comp.max_positive_joint > threshold)
            passed = set(comp.job_id[ok].astype(str))
        if name+'_n' in row:
            assert len(passed) == row[name+'_n'], (keys,name)
        row[name+'_n'] = len(passed)
        row[name+'_pct'] = pct(len(passed),n)
        if name == 'ten':
            strong = passed
    beneficial = np.array([jid in strong for jid in ids])
    strata = groups(keys, j, m, beneficial)
    parties = np.zeros((n,4),bool)
    bids = np.full((n,4),np.nan)
    owner = j.owner.to_numpy()
    executor = j.executor.to_numpy()
    called = j.asked.to_numpy()
    sec_clock = np.rint((j.arrival.to_numpy()-w)*3600).astype(int)
    times = {'arrivals': list(sec_clock), 'calls': [], 'multi': [], 'ten': []}
    dyads = {pair: [] for pair in combinations(range(4),2)}
    roles = defaultdict(list)
    seen = set()
    quality = dict.fromkeys(('multi_all_late','multi_two_due','multi_two_accepted','multi_two_accepted_due',
                             'multi_winner','multi_paid','multi_delivered_ontime','multi_ten'),0)
    due,success,ontime=j.due.to_numpy(),j.success.to_numpy(),j.on_time.to_numpy()
    with gzip.open(p/'market.jsonl.gz','rt') as f:
        for line in f:
            ev = json.loads(line)
            jid = str(ev['id'])
            i = lookup[jid]
            assert jid not in seen, 'These V2 runs expect one market record per job'
            seen.add(jid)
            sec = round((ev['time']-w)*3600)
            assert 0 <= sec < h*3600 and sec == sec_clock[i]
            if 'bids' not in ev:
                assert not called[i]
                continue
            assert called[i]
            times['calls'].append(sec)
            names = sorted(ev['participants'])
            parties[i,names] = True
            sellers = sorted(z['bidder'] for z in ev['bids'])
            assert len(sellers)==len(set(sellers)) and set(sellers)<=set(names) and owner[i] not in names
            for b in ev['bids']:
                bids[i,b['bidder']] = b['price']
            if owner[i] != executor[i]:
                assert executor[i] in sellers
                roles[owner[i]].append((sec,1))
                roles[executor[i]].append((sec,-1))
            if len(sellers)>=2:
                times['multi'].append(sec)
                hit = jid in strong
                # If a job allows late subcontracting, a valid bid need not be on
                # time or economically acceptable to the request's owner.
                by_due={b['bidder'] for b in ev['bids'] if b['finish']<=due[i]}
                accepted={b['bidder'] for b in ev['bids']
                          if b['price']*b['hours']+ev['extra'][str(b['bidder'])]<ev['fallback']}
                assigned=executor[i]!=owner[i]
                assert bool(accepted)==assigned, (keys,jid,accepted)
                quality['multi_all_late']+=not by_due
                quality['multi_two_due']+=len(by_due)>=2
                quality['multi_two_accepted']+=len(accepted)>=2
                quality['multi_two_accepted_due']+=len(accepted & by_due)>=2
                quality['multi_winner']+=int(assigned)
                quality['multi_paid']+=int(assigned and success[i])
                quality['multi_delivered_ontime']+=int(assigned and ontime[i])
                quality['multi_ten']+=int(hit)
                if hit:
                    times['ten'].append(sec)
                for pair in combinations(sellers,2):
                    dyads[pair].append((sec,hit))
    row.update(quality)
    assert len(seen)==n and len(times['multi'])==row['trade_multi_n']
    assert len(times['ten'])==row['ten_n'] and len(times['calls'])==row['trade_call_n']
    assert np.array_equal(j.outsourced.to_numpy(), owner!=executor)
    pairs=[]
    for (i,k), log in dyads.items():
        secs = {t for t,_ in log}
        hs = {t//3600 for t in secs}
        days = {t//86400 for t in secs}
        hs_strong = {t//3600 for t,b in log if b}
        entry = dict(**keys, dc1=i+1, dc2=k+1, orders=len(log), seconds=len(secs),
                     hours=len(hs), days=len(days), strong_hours=len(hs_strong),
                     pairs_never=int(not secs), pair2day=int(len(days)>=2),
                     pair5=int(len(secs)>=5), pair5day=int(len(secs)>=5 and len(days)>=2),
                     repeated_ten=int(len(hs_strong)>=2))
        for cut in [2,3,5,8]:
            entry[f'pair{cut}hours']=int(len(hs)>=cut)
        pairs.append(entry)
    for key in ['pairs_never','pair2day','pair5','pair5day','repeated_ten','pair2hours','pair3hours','pair5hours','pair8hours']:
        row[key]=sum(z[key] for z in pairs)
    bins=[]
    for minutes in [5,15,60,360,1440]:
        b = dict(**keys, minutes=minutes, periods=h*60//minutes)
        for name, stamps in times.items():
            count=len({t//(minutes*60) for t in stamps})
            b[name]=count
            b[name+'_pct']=pct(count,b['periods'])
        if minutes==60:
            row.update(hour_events=b['multi'],hour_strong=b['ten'],active_hours_pct=b['multi_pct'],strong_hours_pct=b['ten_pct'])
        bins.append(b)
    for name, stamps in times.items():
        row['distinct_'+name]=len(set(stamps))
    row['most_at_once']=max(Counter(times['multi']).values(), default=0)
    row['multi_per_day']=row['trade_multi_n']*24/h
    row['strong_per_day']=row['ten_n']*24/h
    row['ten_work_pct']=pct(m.ref_h.to_numpy()[beneficial].sum(),row['reference_h'])
    row['multi_same_sec_pct']=pct(len(times['multi'])-row['distinct_multi'],len(times['multi']))
    with np.load(p/'grid.npz') as grid:
        dt=float(grid['dt'])
        sub=round(1/dt)
        assert np.isclose(dt*sub,1)
        n_active=h*sub
        prices=grid['price'][:n_active]
        busy=grid['busy'][:n_active]
        mw=grid['mw'][:n_active]
        assert len(prices)==n_active and np.isfinite(prices).all()
        load=grid['load'][:n_active].sum(1)
        load_pct=np.abs(grid['flow'][:n_active]) / grid['limits'][None,:]
        row.update(active_peak_mw=mw.sum(1).max(),system_peak_mw=load.max(),
                   peak_valley_mw=np.ptp(load),line_congested_pct=rate(load_pct>=1-1e-7),
                   line_max_pct=load_pct.max()*100,active_feedback=np.mean(np.abs(prices-grid['base_series'][:n_active,1:])),
                   node_price_sd=np.std(prices,axis=0).mean(),mean_node_price=np.mean(prices),
                   active_energy_mwh=mw.sum()*dt,active_peaker_pct=rate(grid['peaker'][:n_active]>1e-10))
    p_hours=prices.reshape(h,sub,4).mean(1)
    mw_hours=mw.reshape(h,sub,4).mean(1)
    caps = row.get('cap', controls.get('cap', {'kestrel':[36,29,25,17],'alibaba':[8,7,6,4]})[row['dataset']])
    util=pct(busy.sum()*dt,h*sum(caps))
    assert np.isclose(util,row['active_utilization'],atol=1e-6),(keys,util,row['active_utilization'])
    invited = called[:,None] & (owner[:,None]!=np.arange(4))
    market = np.stack([invited.sum(0), parties.sum(0), np.isfinite(bids).sum(0)])
    sites=centers(keys,p,j,roles,market,h,dt,mw,prices,busy,caps)
    row.update(both_roles=sum(x['both'] for x in sites),
               hourly_switches=sum(x['switches'] for x in sites),
               centers_switching=sum(x['switches']>0 for x in sites),
               total_profit=sum(x['profit'] for x in sites),
               total_transfer=sum(x['transfer'] for x in sites),
               total_auction=sum(x['inquiry'] for x in sites),
               total_sold=sum(x['sold'] for x in sites))
    assert np.isclose(row['total_profit'],row['profit']*4,atol=1e-6)
    row['profit_per_ref_h']=row['total_profit']/row['reference_h']
    row['unit_delivery_cost']=(row['electricity']+row['total_transfer'])/row['ontime_h'] if row['ontime_h'] else np.nan
    row['profit_per_job']=row['total_profit']/n
    # Align all arrays by ID, independent of the simulation's job-table order.
    order=np.argsort(np.asarray(ids))
    arrays=[np.asarray(ids),sec_clock,j.actual.to_numpy(),owner,executor,j.start.to_numpy()-w,called,parties,bids]
    profile=tuple(a[order] for a in arrays)+(p_hours,mw_hours)
    return row,sites,pairs,strata,bins,profile


def changes(x,y):
    """Paired full trajectories. Not a same-state intervention."""
    ids,t,r,owner,executor,start,call,reg,bids,price,mw=x
    ids0,t0,r0,owner0,executor0,start0,call0,reg0,bids0,price0,mw0=y
    assert np.array_equal(ids,ids0) and np.array_equal(t,t0) and np.array_equal(r,r0)
    same = owner==owner0
    shared = same & call & call0
    invitations = shared[:,None] & (owner[:,None]!=np.arange(4))
    wins = np.where(executor==owner,-1,executor)
    wins0 = np.where(executor0==owner0,-1,executor0)
    begun = np.isfinite(start) & np.isfinite(start0)
    changed = (np.isfinite(start)!=np.isfinite(start0)) | (np.abs(start-start0)>1/3600-1e-10)
    overlap = np.isfinite(bids) & np.isfinite(bids0) & invitations
    sold = (wins>=0) & (wins0>=0) & same
    return dict(orders_compared=len(ids),owner_change=rate(~same),common_calls=int(shared.sum()),
        common_invitations=int(invitations.sum()),common_bids=int(overlap.sum()),common_deals=int(sold.sum()),
        common_starts=int(begun.sum()),execution_dc_change=rate(executor!=executor0),
        start_change=rate(changed),start_change_both=rate(changed[begun]),
        start_change_15m=rate(np.abs(start[begun]-start0[begun])>=.25-1e-10),
        start_hour_change=rate(np.floor(start[begun])!=np.floor(start0[begun])),
        call_change=rate(call!=call0),outsource_change=rate((wins>=0)!=(wins0>=0)),
        participation_change=rate(reg[invitations]!=reg0[invitations]),
        participant_set_change=rate(np.any(reg[shared]!=reg0[shared],axis=1)),
        bid_pass_change=rate(np.isfinite(bids[invitations])!=np.isfinite(bids0[invitations])),
        price_change=rate(np.abs(bids[overlap]-bids0[overlap])>1e-10),
        winner_change=rate(wins!=wins0),winner_change_both=rate(wins[sold]!=wins0[sold]),
        mean_abs_price_change=np.abs(price-price0).mean(),max_abs_price_change=np.abs(price-price0).max(),
        mean_abs_mw_change=np.abs(mw-mw0).mean(),max_abs_mw_change=np.abs(mw-mw0).max())


def grouped(data,extra=()):
    """First average trajectories within seed, then report conditional seed variation."""
    idc=DIMS+list(extra)
    numeric=[k for k in data.select_dtypes(include='number') if k not in KEY+list(extra)]
    win=data.groupby(idc+['offset'],sort=False)[numeric].mean().reset_index()
    g=data.groupby(idc+['seed'],sort=False)[numeric]
    m=g.mean().where(g.count()==2)
    agg=m.groupby(level=idc,sort=False)
    return [agg.mean().reset_index(),agg.std().reset_index(),win,agg.count().reset_index()]


def compare(records,profiles,centers,controls):
    """Same-length effects on common populations and descriptive duration contrasts."""
    pairs=[(a,c['ref']) for a,c in controls.items() if c.get('ref')]
    pairs += [('v22','v21'),('v23','v22'),('v24','v20'),('v24','v25off'),
              ('v25peak','v25peakoff'),('v26','v26off'),('v26','v24')]
    idx=KEY[1:]
    numeric=[k for k in records.select_dtypes(include='number') if k not in KEY+['warm','hours','w']]
    raw=[]
    norm='multi_per_day strong_per_day calls_per_day deals_per_day active_hours_pct strong_hours_pct profit_per_day reference_h_per_day'.split()
    centers_tbl=centers.set_index(KEY+['dc']).sort_index()
    for arm,ref in dict.fromkeys(pairs):
        if not {arm,ref}<=set(records.arm):
            continue
        ra,rb=[records.loc[records.arm==a].set_index(idx).sort_index() for a in [arm,ref]]
        assert ra.index.equals(rb.index)
        is_long=not ra.hours.equals(rb.hours)
        cols=norm if is_long else numeric
        d=(ra[cols]-rb[cols]).reset_index()
        if not is_long:
            flipped=[]
            for key in ra.index:
                s=changes(profiles[arm,*key],profiles[ref,*key])
                for i in range(1,5):
                    for metric in ['profit','energy_cost','fines','incoming','outgoing','mean_node_price']:
                        s[f'dc{i}_{metric}']=centers_tbl.loc[(arm,*key,i),metric]-centers_tbl.loc[(ref,*key,i),metric]
                flipped.append(s)
            d=pd.concat([d,pd.DataFrame(flipped)],axis=1)
        raw.append(d.assign(arm=arm,ref=ref,scope='nested' if is_long else 'paired'))
    if not raw:
        return (pd.DataFrame(columns=['arm','ref','dataset','scope','offset','seed']),
                pd.DataFrame(columns=['arm','ref','dataset','scope','metric','n','mean','sd','lo','hi']))
    data=pd.concat(raw,ignore_index=True)
    dims=['arm','ref','dataset','scope']
    metrics=[k for k in data if k not in dims+['offset','seed']]
    data=data[dims+['offset','seed']+metrics]
    runs=data.groupby(dims+['seed'],sort=False)[metrics]
    # A ratio not defined in either window is not a valid paired two-window mean.
    sm=runs.mean().where(runs.count()==2)
    gs=sm.groupby(level=dims,sort=False)
    ans=pd.concat([getattr(gs,func)().stack().rename(k) for k,func in [('n','count'),('mean','mean'),('sd','std')]],axis=1)
    ans.index.names=dims+['metric']
    ans=ans.reset_index()
    ans=ans[(ans.scope=='paired')|ans.metric.isin(norm)].copy()
    ok=ans.n>=2
    half=t.ppf(.975,ans.n[ok]-1)*ans.sd[ok]/np.sqrt(ans.n[ok])
    ans['lo']=ans['mean']-half
    ans['hi']=ans['mean']+half
    # Extra point estimates tagged as nested describe 7d versus its 2d prefix.
    return data,ans


def aggregate(root,design,workers):
    folder=root/'runs'
    arms=design['arms']
    seeds=design.get('seeds',range(101,106))
    wanted={(ds,o,s) for ds,w in design.get('windows',DEFAULT_WINDOWS).items() for o in w for s in seeds}
    tasks=[]
    status=[]
    for a,c in arms.items():
        pool=[]
        ids=set()
        for f in sorted((folder/a).glob('*/*/metrics.json')):
            r=json.loads(f.read_text())
            assert r['arm']==a and int(r['hours'])==int(c['hours'])
            k=tuple(r[col] for col in KEY[1:])
            assert k in wanted and k not in ids, (a,k)
            ids.add(k)
            pool.append((f.parent,r,c))
        status.append(dict(arm=a,completed=len(ids),expected=len(wanted),included=ids==wanted,
                           desc=c.get('desc',a),ref=c.get('ref')))
        if wanted==ids:
            tasks.extend(pool)
    out={'status':pd.DataFrame(status)}
    if not tasks:
        return out
    with ProcessPoolExecutor(max_workers=workers) as pool:
        entries=list(pool.map(stats,tasks))
    records,sites,pairs,strata,bins,profiles=zip(*entries)
    profiles={tuple(r[k] for k in KEY):v for r,v in zip(records,profiles)}
    records=pd.DataFrame(records)
    for key,metric in [('calls','trade_call_n'),('deals','trade_deal_n'),('profit','profit'),('reference_h','reference_h')]:
        records[key+'_per_day']=24*records[metric]/records.hours
    out['runs']=records
    parts={'centers':sites,'dyads':pairs,'strata':strata,'bins':bins}
    for name,values in parts.items():
        out[name]=pd.DataFrame([z for group in values for z in group])
    for source,tag,fields in [('runs','',[]),('centers','center_',['dc']),('bins','bin_',['minutes']),
                              ('strata','strata_',['dimension','category'])]:
        out[tag+'means'],out[tag+'sd'],out[tag+'windows'],out[tag+'n']=grouped(out[source],fields)
    for metric in ['business','tier','duration']:
        for suffix,f in [('','strata'),('_means','strata_means')]:
            out[metric+suffix]=out[f].loc[out[f].dimension==metric].drop(columns='dimension').rename(columns={'category':metric})
    counts=out['dyads'].groupby(DIMS,sort=False)
    out['pair_counts']=counts[['orders','seconds','repeated_ten','pairs_never','pair2day','pair5','pair5day',
                       'pair2hours','pair3hours','pair5hours','pair8hours']].sum().assign(pair_runs=counts.size()).reset_index()
    out['raw_deltas'],out['paired']=compare(records,profiles,out['centers'],arms)
    out['flips']=out['paired'].loc[out['paired'].metric.isin(['execution_dc_change','start_change','start_change_both',
        'start_change_15m','start_hour_change','call_change','outsource_change','participation_change',
        'participant_set_change','bid_pass_change','price_change','winner_change','winner_change_both','mean_abs_price_change',
        'max_abs_price_change','mean_abs_mw_change','max_abs_mw_change','profit','electricity','feedback'])].copy()
    qual=['trade_multi_n','multi_all_late','multi_two_due','multi_two_accepted','multi_two_accepted_due',
          'multi_winner','multi_paid','multi_delivered_ontime','multi_ten']
    elig=records.groupby(DIMS+['hours'],sort=False)[qual].sum().reset_index()
    for k in qual[1:]:
        elig[k+'_pct']=100*elig[k]/elig.trade_multi_n.replace(0,np.nan)
    out['eligibility']=elig
    out['overview']=overview(out,arms)
    return out


def overview(out,arms):
    data=out['means'].copy()
    data['desc']=data.arm.map(lambda x:arms[x].get('desc',x))
    data=data.merge(out['pair_counts'][DIMS+['pair5hours','pairs_never','pair_runs']].rename(
        columns={'pair5hours':'n5','pairs_never':'n0'}),on=DIMS)
    cols=dict(dataset='数据',arm='编号',desc='设置',hours='接单时长 h',jobs='到达单',active_utilization='利用率 %',
              ontime_work_pct='按时卡时 %',ontime_pct='按时订单 %',zero_work_pct='零等待卡时 %',
              trade_call_n='询价单',trade_multi_n='多报价单',ten_n='竞争单',strong_per_day='日均竞争单',
              hour_events='多报价小时',n5='同报≥5小时组合',n0='从未同报组合',pair_runs='组合总数',
              both_roles='双重角色中心数',centers_switching='跨小时切换中心数',trade_deal_n='成交单',
              trade_success_n='履约成交单',profit='单中心利润 AUD',electricity='总电费 AUD',
              sla_penalty='罚金 AUD',unit_delivery_cost='按时卡时成本 AUD',active_feedback='平均反馈幅度 AUD/MWh')
    return data[list(cols)].rename(columns=cols).sort_values('数据',kind='stable').reset_index(drop=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--fast',action='store_true',help='Write only the CSV reports')
    parser.add_argument('--require-all',action='store_true',help='Raise if any design is incomplete')
    args=parser.parse_args()
    dest=args.out or args.root/'summary'
    design=json.loads((args.root/'design.json').read_text())
    results=aggregate(args.root,design,args.workers)
    dest.mkdir(parents=True,exist_ok=True)
    for name,frame in results.items():
        target=dest/(name+'.csv')
        tmp=target.with_suffix(f'.{os.getpid()}.tmp')
        frame.to_csv(tmp,index=False)
        tmp.replace(target)
    status=results['status']
    if not status.included.all():
        print('Not yet complete:',', '.join(status.arm[~status.included]))
    if args.require_all and not status.included.all():
        raise RuntimeError('Some arms still missing')
    if 'runs' not in results:
        print('No complete arms')
        return
    if not args.fast:
        charts=figures(dest,results)
        workbook(dest,results,charts)
    print('Verified',len(results['runs']),'runs,',len(results['centers']),'center ledgers,',
          len(results['dyads']),'seller pair timelines,',len(results['raw_deltas']),'matched differences.')




def figures(dest,results):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager as fm
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator
    font=HERE.parent/'shared_grid/fonts/noto400.ttf'
    if font.exists():
        fm.fontManager.addfont(str(font))
        fm.fontManager.addfont(str(font.with_name('noto700.ttf')))
        plt.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
    ink='#13354a'
    subdued='#506775'
    teal='#087e78'
    orange='#c45429'
    blue='#34578b'
    colors=[teal,orange,blue]
    plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,
                         'text.color':ink,'axes.labelcolor':ink,
                         'xtick.color':subdued,'ytick.color':ink})
    paths=[]
    def flush(fig,name):
        path=dest/(name+'.png')
        fig.savefig(path,dpi=150,facecolor='white')
        paths.append(path)
        plt.close(fig)

    means=results['means']
    tags=[('v20','基准'),('v21','估时与预留'),('v22m0','业务混合'),('v22','准入宽限 4h'),
          ('v23','分批及 15 分钟'),('v24','动态归属'),('v26base','原场景一周'),('v26','新场景一周')]
    tags=[(a,l) for a,l in tags if a in set(means.arm)]
    if not tags:
        tags=[(t,t) for t in means.arm.unique()[:8]]
    fields=['strong_per_day','ontime_work_pct','centers_switching']
    titles=['日均竞争订单（笔）','按时交付卡时（%）','跨小时切换角色的中心（家）']
    fig,axes=plt.subplots(2,3,figsize=(13.6,max(6.,3.3+.63*len(tags))))
    fig.subplots_adjust(left=.18,right=.96,bottom=.11,top=.83,hspace=.40,wspace=.19)
    for r,(ds,dname) in enumerate(DS.items()):
        data=means[means.dataset==ds].set_index('arm').loc[[a for a,l in tags]]
        for c,key in enumerate(fields):
            ax=axes[r,c]
            x=data[key].to_numpy()
            yy=np.arange(len(x))
            mx=[max(means.loc[means.arm.isin(data.index),fields[q]].max(),.01) for q in range(3)]
            hi=mx[c]*1.22 if c!=2 else 4.2
            ax.set_xlim(0,hi)
            ax.barh(yy,x,color=colors[c],height=.56)
            for y,z in zip(yy,x):
                ax.text(z+.02*hi,y,f'{z:.2f}' if c!=2 else f'{z:.1f}',ha='left',va='center',fontsize=9)
            ax.set_yticks(yy,[a+'  '+label for a,label in tags] if c==0 else ['']*len(tags))
            ax.invert_yaxis()
            ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
            ax.tick_params(length=0,pad=5)
            ax.grid(axis='x',color='#e4ecf0',lw=.8)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():spine.set_visible(False)
            if r==0:ax.set_title(titles[c],pad=10,loc='left',weight='bold',fontsize=11)
            if c==0:ax.text(-.54,1.04,dname,transform=ax.transAxes,color=ink,weight='bold',fontsize=12)
    fig.text(.033,.944,'竞争机会、按时交付与买卖角色变化',fontsize=19,weight='bold')
    fig.text(.033,.891,'每组各两个窗口、五个配对种子。周场景包含短窗口，计数按天折算，角色切换按整段观察。',fontsize=11,color=subdued)
    fig.text(.033,.027,'竞争订单要求可切换卖家，且可获预计毛利与竞争压价影响均超过 0.10 AUD。角色切换按各小时净买入订单数变号判断。',fontsize=10,color=subdued)
    flush(fig,'stages')

    counts=results['pair_counts']
    valid=[a for a in means.arm.unique() if a not in ('v26base','v26','v26off','v26warm')]+[
           a for a in ('v26base','v26','v26off','v26warm') if a in set(means.arm)]
    height=max(5.,3.+len(valid)*.285)
    fig,axes=plt.subplots(1,2,figsize=(11.5,height))
    fig.subplots_adjust(left=.115,right=.98,top=1-1.72/height,bottom=.57/height,wspace=.27)
    cmap=LinearSegmentedColormap.from_list('shade',['#f3f7fa','#8ed2c4','#187f7c','#163b55'])
    for ax,(ds,dname) in zip(axes,DS.items()):
        n=counts[counts.dataset==ds].set_index('arm').loc[valid]
        matrix=np.column_stack([n.pair_runs-n.pairs_never]+[n[f'pair{i}hours'] for i in [2,3,5,8]])
        max_n=n.pair_runs.max()
        ax.pcolormesh(matrix,edgecolors='white',lw=1,cmap=cmap,vmin=0,vmax=max_n)
        ax.set_xticks(np.arange(5)+.5,[f'≥ {i} h' for i in [1,2,3,5,8]])
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(len(n))+.5,n.index)
        ax.invert_yaxis()
        ax.set_title(dname,fontsize=13,loc='left',pad=12,weight='bold')
        ax.tick_params(length=0,pad=5)
        for (i,k),v in np.ndenumerate(matrix):
            ax.text(k+.5,i+.5,str(int(v)),color='white' if v>max_n*.53 else ink,
                    fontsize=9.5,ha='center',va='center',weight='bold' if k==3 else 'normal')
        for spine in ax.spines.values():spine.set_visible(False)
        if 'v26base' in valid:
            ax.axhline(valid.index('v26base'),color=orange,lw=2.2)
    fig.text(.033,1-.4/height,'同一对卖家能在几个不同小时里再次交手？',fontsize=18,weight='bold')
    fig.text(.033,1-.7/height,'格内数字为满足条件的组合数。每组 6 个卖家对 × 2 个时间窗 × 5 个种子，共 60 个组合。',fontsize=10.5,color=subdued)
    suffix='橙线下方为一周回放，观察机会多于 48 小时组。' if 'v26base' in valid else ''
    fig.text(.033,.2/height,'同一笔订单上的两家有效报价算一次交手。同一小时内多次只记一次。'+suffix,fontsize=10,color=subdued)
    flush(fig,'repetition')

    # The same high quote count can mask mostly late or unaffordable offers.
    level_names={'v22m0':'仅按时','v22m1':'宽限 1 h','v22':'宽限 4 h','v22m3':'至硬截止'}
    if set(level_names)<=set(means.arm):
        fig,axes=plt.subplots(1,2,figsize=(12,6.6))
        fig.subplots_adjust(left=.12,right=.95,top=.72,bottom=.16,wspace=.33)
        definitions=[('trade_multi_n','多家有效报价','#8faabe'),
                     ('multi_two_due','至少两家预计按时',teal),
                     ('multi_two_accepted','至少两家优于本地',blue),
                     ('multi_ten','满足经济竞争门槛',orange)]
        ticks=np.arange(4)
        for col,(ax,(ds,dname)) in enumerate(zip(axes,DS.items())):
            frame=means[means.dataset==ds].set_index('arm').loc[list(level_names)]
            span=max(frame.trade_multi_n.max(),1)
            for line,(key,label,color) in enumerate(definitions):
                values=frame[key].to_numpy()
                ys=ticks+.185*(line-1.5)
                ax.barh(ys,values,height=.165,label=label,color=color)
                for yy,xx in zip(ys,values):
                    ax.text(xx+.012*span,yy,f'{xx:.1f}',ha='left',va='center',fontsize=9.5)
            ax.set_xlim(0,span*1.14)
            ax.set_yticks(ticks,list(level_names.values()))
            ax.invert_yaxis()
            ax.set_title(dname,loc='left',weight='bold',fontsize=12)
            ax.tick_params(length=0,pad=6)
            ax.grid(axis='x',color='#e2e8ec')
            ax.set_axisbelow(True)
            for spine in ax.spines.values():spine.set_visible(False)
        fig.text(.033,.93,'延长承接窗口后，有多少订单仍有竞争？',fontsize=18,weight='bold')
        fig.text(.033,.866,'每 48 小时订单数。两图横轴不同。后面三项分别筛选多家报价订单，条件可以重叠。',fontsize=11,color=subdued)
        fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,frameon=False,loc='upper left',bbox_to_anchor=(.023,.84))
        fig.text(.033,.032,'“优于本地”要求综合外包成本严格低于回退方案。经济门槛要求改价可切换卖家，且预计毛利与压价损失均超过 0.10 AUD。',fontsize=10,color=subdued)
        flush(fig,'eligibility')

    flips=results['flips']
    contrasts=[('v24','v25off','紧张馈线 · 48 h'),('v25peak','v25peakoff','高压力 · 48 h'),('v26','v26off','紧张馈线 · 7 天')]
    contrasts=[(a,b,l) for a,b,l in contrasts if ((flips.arm==a)&(flips.ref==b)).any()]
    if not contrasts:return paths
    items=[('call_change','是否询价'),('participation_change','是否报名'),('price_change','密封单价'),
           ('winner_change','中标结果'),('start_change_15m','开工差 ≥ 15 分钟')]
    fig,axes=plt.subplots(1,2,figsize=(12,6.5))
    fig.subplots_adjust(left=.145,right=.975,bottom=.20,top=.79,wspace=.28)
    for col,(ax,(ds,dname)) in enumerate(zip(axes,DS.items())):
        for i,(a,b,label) in enumerate(contrasts):
            d=flips[(flips.arm==a)&(flips.ref==b)&(flips.dataset==ds)].set_index('metric')
            data=d.loc[[f for f,l in items]]
            yy=np.arange(len(data))+.2*(i-.5*(len(contrasts)-1))
            ax.scatter(data['mean'],yy,color=colors[i],s=32,label=label)
            ax.hlines(yy,data.lo,data.hi,color=colors[i],lw=1.4)
            for y,v in zip(yy,data['mean']):
                if np.isnan(v):
                    ax.text(.02,y,'NA',color=colors[i],fontsize=8,va='center')
        ax.set_yticks(np.arange(len(items)),[label for _,label in items] if not col else ['']*len(items))
        ax.invert_yaxis()
        ax.set_title(dname,fontsize=13,loc='left',weight='bold')
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.tick_params(length=0,pad=4)
        ax.grid(axis='x',color='#dde5ea')
        ax.axvline(0,lw=.8,color='#aebcc3')
        ax.set_axisbelow(True)
        ax.set_xlabel('行为变化占比（%）')
        for spine in ax.spines.values():spine.set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(.97,.99))
    fig.text(.033,.932,'电价反馈开关后的行为变化',fontsize=16,weight='bold')
    fig.text(.033,.872,'同一物理电网。点为两窗等权后的种子均值，线为配对种子的 95% t 区间。变化包含后续任务队列传导。',fontsize=10.5,color=subdued)
    fig.text(.033,.037,'询价和中标按全部订单统计。报名限制在共同邀请中，单价限制在共同报价中，开工时差只统计两组都开工的订单。',fontsize=10,color=subdued)
    flush(fig,'feedback')
    return paths


NOTES=[
 ('样本','每个设置在 Kestrel 和 Alibaba 上分开运行。每套数据两个非重叠接单窗，每窗种子 101 至 105。7 天组含对应的前 48 小时，不能当作独立窗口或直接比较累计金额。'),
 ('配对','arm 减 ref。按种子在两窗等权，随后取五种子均值和样本标准差。配对 95% t 区间仅反映这两窗内的种子差异，未经多重校正。nested 仅用于长短窗口描述。'),
 ('缺失','分母为零记 NA。各率先在单轨迹计算，只有两窗都有定义的种子进入双窗汇总。n 是有效配对种子数，n<2 不给区间。'),
 ('组合','6 对无序卖家 × 2 窗 × 5 种子。pair5hours 按同一对卖家在至少五个不同时钟小时内对同一订单提交有效报价统计。pair_counts 为 60 个组合的总数，means 为每轨迹均值。'),
 ('竞争单','同一卖方在固定对手报价和抽签下可由改价切换外部赢家，最高可成交预期毛利及相对单独投标的压价损失均高于门槛。每单只计一次。noise、cent、ten、dollar 分别取 1e-10、0.01、0.10、1 AUD。'),
 ('报价质量','eligibility 按两个窗口与五个种子累计，分母为多家报价的订单轨迹数。multi_all_late 指全部预计迟交，multi_two_due 指至少两家预计按期，multi_two_accepted 指至少两家综合成本低于本地回退。'),
 ('成交质量','multi_two_accepted_due 要求两家同时满足预计按时和成本优势。multi_winner、multi_paid、multi_delivered_ontime 依次指成交、支付服务费、实际按时交付。multi_ten 单独按经济竞争定义计，不要求实际成交。'),
 ('时间','秒、小时按接单起点归零。active_*、system_peak_mw、line_congested_pct、节点电价波动和中心利用率只含接单期。系统峰值 system_peak、总电费 electricity、peak_pct 和账本包含清尾。'),
 ('效益','profit 是四中心平均利润 AUD。unit_delivery_cost 为总电费加外部传输费除以按时交付参考卡时。profit_per_ref_h 为四中心利润合计除以全部参考卡时。profit_per_day 含尾段电费，按接单天数折算。'),
 ('履约','按到达订单 ID 去重。ontime_work_pct 按时交付参考卡时除以所有参考卡时计算。ontime_pct 按订单计。工作量为真实参考时长乘 GPU 数量，失败订单保留在分母。'),
 ('角色','both_roles 为出现过买卖双方身份的中心数。按小时汇总外包单数减承接单数，跳过净额为零的小时，净额符号改变记一次 switches。centers_switching 为发生至少一次该类变号的中心数。'),
 ('中心','表内 DC 编号为 1–4。incoming、outgoing 是承接、委托订单量，后缀 _h 为实际执行卡时。sold、bought 是服务收支。bid_win_pct 以自身提交的有效报价为分母。'),
 ('分层','business 为合成业务分类，tier 为 SLA 服务等级，duration 按真实参考时长事后分层。分层结果不用于决策。分层均值只在该层两窗都出现时提供。'),
 ('反馈','同一物理场景比较 v24−v25off、v25peak−v25peakoff、v26−v26off 时为开启减关闭。变化率记录两轨迹决策差异，取值非负，包含后续队列传导。'),
 ('参与','call_change、outsource_change、winner_change 以全部到达订单为分母。未成交统一编码为空。winner_change_both 只比较同一签约方且两组都成交的订单。'),
 ('报价','participation_change 按相同订单、相同签约方的共同卖方邀请计，price_change 只比较相同条件下都提交有效报价的卖方。含不同报价参与集合的订单不强行配价。'),
 ('开工','start_change 按所有订单计，一边未启动或相差至少 1 秒计变化。start_change_both 和 start_change_15m 均按共同开工的订单计，后者要求至少相差 15 分钟。'),
 ('电力','变化幅度 mean_abs_price_change 和 mean_abs_mw_change 先对每小时内的出清时段取平均，再对同小时同中心的绝对差取均值。单位 AUD/MWh 和 MW。功率平均值与电费积分分开计算。'),
 ('来源','summary 中的 CSV 给出完整数值和统计有效样本数。runs 目录含独立账本、逐单交易和电力出清日志。隐藏报价仅供离线统计。')
]


def workbook(dest,out,charts):
    sheets=[('结果总览','overview'),('设置进度','status'),('配对区间','paired'),('行为差异','flips'),
            ('多方报价质量','eligibility'),('重复交手','pair_counts'),('分窗结果','windows'),('平均值','means'),('种子标准差','sd'),
            ('中心台账均值','center_means'),('中心种子标准差','center_sd'),
            ('业务类型','business_means'),('服务等级','tier_means'),('时长分层','duration_means'),
            ('成交时段','bin_means'),('逐次实验','runs'),('原始配对','raw_deltas'),('独立台账','centers'),
            ('逐对记录','dyads')]
    target=dest/'arena_v2.xlsx'
    scratch=dest/f'book_{os.getpid()}.xlsx'
    with pd.ExcelWriter(scratch,engine='xlsxwriter') as f:
        book=f.book
        header=book.add_format(dict(bg_color='#16374c',font_color='white',bold=True,valign='vcenter',font_size=10))
        text=book.add_format(dict(text_wrap=True,valign='vcenter',font_color='#13354a'))
        title=book.add_format(dict(font_color='#155755',valign='vcenter',bg_color='#e9f4f4',bold=True))
        numeric=book.add_format(dict(num_format='0.00##'))
        for ix,(name,tag) in enumerate(sheets):
            if ix==1:
                ws=book.add_worksheet('阅读说明')
                ws.set_column(0,0,16)
                ws.set_column(1,1,115)
                ws.write_row(0,0,['主题','统计定义与注意事项'],header)
                ws.set_row(0,26)
                ws.freeze_panes(1,1)
                for i,(key,value) in enumerate(NOTES,1):
                    ws.write(i,0,key,title)
                    ws.write(i,1,value,text)
                    ws.set_row(i,49)
            df=out[tag]
            # Keep explicit NA instead of Excel's blank cells for undefined statistics.
            df.to_excel(f,sheet_name=name,index=False,na_rep='NA')
            ws=f.sheets[name]
            ws.set_tab_color('#177975' if ix<7 else '#375b7b')
            ws.set_zoom(85)
            ws.freeze_panes(1,2)
            ws.hide_gridlines(2)
            ws.set_row(0,25)
            ws.autofilter(0,0,len(df),len(df.columns)-1)
            for col_ix,key in enumerate(df):
                width=48 if key in ('设置','desc') else 35 if key=='metric' else max(14,min(42,len(key.encode())+5))
                ws.set_column(col_ix,col_ix,width,numeric if df[key].dtype.kind=='f' else None)
                ws.write(0,col_ix,key,header)
                if tag=='overview' and key in ('日均竞争单','按时卡时 %','同报≥5小时组合','跨小时切换中心数'):
                    ws.conditional_format(1,col_ix,len(df),col_ix,dict(type='data_bar',bar_color='#9bd2cb'))
        for img in charts:
            ws=book.add_worksheet({'eligibility':'准入质量图','feedback':'电价反馈图','stages':'阶段图','repetition':'重复竞价图'}[img.stem])
            ws.hide_gridlines(2)
            ws.insert_image('B2',str(img),{'x_scale':.65,'y_scale':.65})
    scratch.replace(target)


if __name__=="__main__":
    main()
