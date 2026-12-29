"""Post-settlement only. Uses sealed bids, never imported by a policy."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from market import Bid, eligible_costs, choose
from environment import allocation_rng

PRIORITY = (
    'non_transferable','too_late_before_call','no_local_reservation','transfer_cost',
    'local_cheaper','ask_too_expensive','no_call',
    'delay_cost','over_fallback','withdrawn','no_valid_bid',
    'no_capacity','no_deadline','protect_local','low_margin','no_registration','unclassified'
)
STEPS=('arrived','mobile','call','registration','bid','multi','deal','success','ontime',
       'switch','positive','competitive','two_positive','seller_switch','price_pressure','multi_deal')

def ratio(n,d):
    return 100*float(n)/d if d else float('nan')

def lookup(tab,k,default=None):
    return (tab or {}).get(k,(tab or {}).get(str(k),default))

def quotes(r):
    return [b if isinstance(b,Bid) else Bid(**b) for b in r.get('bids',())]

def extra(r,c,k):
    # Each valid offer is due-feasible, so its incremental penalty is normally zero.
    v=lookup(r.get('extra'),k)
    if v is not None: return float(v)
    req=r['request']
    return (req['input_gb']+req['output_gb'])*c['transfer_aud_GB'][k]

def reprice(r,seed,c,call=1):
    """Hold actions other than one unit price, owner reserve and random key fixed."""
    asks=quotes(r)
    owner=int(r['owner'])
    pricegrid=sorted(set(c['offer_prices']))
    gamma=1-c['delivery_hazard']
    fallback=float(r['fallback'])
    charges={b.bidder:extra(r,c,b.bidder) for b in asks}
    def evaluate(pool):
        ties=eligible_costs(pool,fallback,lambda b:charges[b.bidder])
        award=choose(ties,allocation_rng(seed,str(r.get('rng_key',r['id']))))
        return award.bidder if award else owner
    actual=evaluate(asks)
    diagnostics=[]
    for b in asks:
        k=b.bidder
        option=lookup(r.get('costs'),k,np.nan)
        cost=float(option) if option is not None else np.nan
        own_charge=charges[k]
        rivals=[x for x in asks if x.bidder!=k]
        rival_cost=min(x.payment+charges[x.bidder] for x in rivals)
        upper=(fallback-own_charge)/b.hours
        bound=(min(fallback,rival_cost)-own_charge)/b.hours
        clear=[(p,evaluate(rivals+[replace(b,price=p)])) for p in pricegrid]
        reached={who for p,who in clear}
        alone=[p for p in pricegrid if p*b.hours+own_charge<fallback]
        wins=[p for p,who in clear if who==k]
        margin=lambda p:p*b.hours*gamma-cost
        profitable=[p for p in wins if margin(p)>1e-10]
        # Compare against opting out (0) with the same cost and fee terms.
        best_alone=max(0.,margin(max(alone))) if alone and np.isfinite(cost) else 0.
        best_joint=max(0.,margin(max(wins))) if wins and np.isfinite(cost) else 0.
        loss=best_alone-best_joint if np.isfinite(cost) else np.nan
        switch=len(reached)>1
        seller_switch=len(reached-{owner})>1
        diagnostics.append(dict(job_id=str(r['id']),call=call,time=r.get('time'),bidder=k,owner=owner,
              factual_executor=actual,price=b.price,start=b.start,hours=b.hours,extra=own_charge,
              cost=cost,break_even=cost/(gamma*b.hours) if gamma else np.nan,
              reserve=fallback,rival_min_cost=rival_cost,solo_price_sup=upper,competitive_price_sup=bound,
              solo_grid_max=max(alone,default=np.nan),competitive_grid_max=max(wins,default=np.nan),
              positive_min=min(profitable,default=np.nan),positive_max=max(profitable,default=np.nan),
              positive_n=len(profitable),max_positive_alone=best_alone if np.isfinite(cost) else np.nan,
              max_positive_joint=best_joint if np.isfinite(cost) else np.nan,margin_loss=loss,
              switch=switch,seller_switch=seller_switch,positive=bool(profitable),
              price_pressure=bool(loss>1e-10),
              competitive=bool(seller_switch and profitable and loss>1e-10),
              grid='|'.join(str(p) for p,who in clear),
              executors='|'.join(str(who) for p,who in clear)))
    return diagnostics

def _tags(j,rows,c):
    """Record all observed barriers, preserving retry history."""
    tags=set()
    if not j.transferable: tags.add('non_transferable')
    if not rows:tags.add('no_call')
    for r in rows:
        if 'request' not in r:
            if not j.transferable: continue
            if r.get('time',j.arrival)+j.est>j.due+1e-9:tags.add('too_late_before_call')
            if r.get('reservation') is None:tags.add('no_local_reservation')
            expected=r.get('ask_expected')
            fallback=r.get('fallback')
            if expected is not None and fallback is not None and expected>=fallback:
                tags.add('ask_too_expensive')
                if fallback<=r.get('expected_deal',np.inf):tags.add('local_cheaper')
                trans=(j.input_data_size+j.output_data_size)*np.mean(
                    [x for k,x in enumerate(c['transfer_aud_GB']) if k!=j.owner])
                if expected-r.get('p_success',0.)*trans<fallback:tags.add('transfer_cost')
            if not tags:tags.add('no_call')
        else:
            participants=r.get('participants',())
            q=quotes(r)
            if not participants:tags.add('no_registration')
            if len(participants)>len(q):tags.add('withdrawn')
            if participants and not q:tags.add('no_valid_bid')
            for x in r.get('declined',{}).values():
                tags.update([x] if isinstance(x,str) else x)
            if q and all(b.payment+extra(r,c,b.bidder)>=r['fallback'] for b in q):
                tags.add('over_fallback')
                for b in q:
                    tr=(j.input_data_size+j.output_data_size)*c['transfer_aud_GB'][b.bidder]
                    late=max(0,b.finish-j.due)*j.delay_penalty_rate
                    if b.payment+late<r['fallback']:tags.add('transfer_cost')
                    if b.payment+tr<r['fallback']:tags.add('delay_cost')
    if not tags and not j.outsourced: tags.add('unclassified')
    if any('request' in r for r in rows):
        # When an inquiry did occur, report the furthest stage reached, not
        # the reason the first inquiry was postponed.
        order=('delay_cost','over_fallback','withdrawn','no_valid_bid','no_capacity','no_deadline',
               'protect_local','low_margin','no_registration')
        if 'over_fallback' in tags and 'transfer_cost' in tags:
            order=('transfer_cost',)+order
    else:order=PRIORITY
    primary='deal' if j.outsourced else next((k for k in order if k in tags),'unclassified')
    return primary,'|'.join(sorted(tags))

def _prices(row,prefix,values):
    q=np.quantile(values,[.10,.5,.90]) if values else [np.nan]*3
    for k,v in zip(('p10','p50','p90'),q):row[prefix+'_'+k]=float(v)
    row[prefix+'_mean']=float(np.mean(values)) if values else float('nan')

def audit(arena,jobs,path):
    """Analyze unique test-window IDs after all settlements. Write per-copy outputs."""
    path=Path(path)
    path.mkdir(parents=True,exist_ok=True)
    by_id=defaultdict(list)
    for r in arena.rounds:by_id[str(r['id'])].append(r)
    assert jobs.job_id.astype(str).is_unique
    metrics={}; orders=[]; repl=[]; bid_prices=[]; sold_prices=[]; calls=0
    sites=[dict(dc=k,owned=0,outgoing=0,incoming=0,invited=0,registered=0,bids=0,
                sold=0.,bought=0.,executed=0,executed_h=0.,start_local=0,
                delivered=0,delivered_h=0.,switches=0) for k in range(4)]
    prices=[[] for _ in sites]
    deals=[[] for _ in sites]
    times=[[] for _ in sites]
    flows={(i,k):dict(owner=i,executor=k,jobs=0,ref_h=0.,worked_h=0.,
        successful=0,ontime=0,paid=0.) for i in range(4) for k in range(4)}
    for j in jobs.itertuples():
        jid=str(j.job_id); seq=by_id[jid]
        events=[r for r in seq if 'request' in r]
        calls+=len(events)
        wh=j.gpu*j.actual
        flags=dict.fromkeys(STEPS,False)
        flags.update(arrived=True,mobile=bool(j.transferable),call=bool(events),
                     deal=bool(j.outsourced),success=bool(j.outsourced and j.success),
                     ontime=bool(j.outsourced and j.on_time))
        largest=0; reg_n=0; bid_n=0; sold_time=j.arrival
        for i,r in enumerate(events,1):
            pp=r.get('participants',())
            bs=quotes(r)
            largest=max(largest,len(bs))
            if pp:flags['registration']=True
            if bs:flags['bid']=True
            reg_n+=len(pp); bid_n+=len(bs)
            for k in range(4):
                if k!=j.owner:sites[k]['invited']+=1
            for k in pp:sites[k]['registered']+=1
            for b in bs:
                sites[b.bidder]['bids']+=1
                prices[b.bidder].append(b.price);bid_prices.append(b.price)
            if len(bs)>=2:
                flags['multi']=True
                tests=reprice(r,arena.seed,arena.c,i)
                repl.extend(tests)
                for status in ('switch','seller_switch','price_pressure','positive','competitive'):
                    flags[status] |= any(t[status] for t in tests)
                flags['two_positive'] |= sum(t['positive'] for t in tests)>=2
                flags['multi_deal'] |= tests[0]['factual_executor']!=j.owner
            if bs:sold_time=r.get('time',j.arrival)
        primary,tags=_tags(j,seq,arena.c)
        orders.append(dict(job_id=jid,owner=j.owner,executor=j.executor,ref_h=wh,calls=len(events),
                      max_bids=largest,bids=bid_n,registrations=reg_n,primary=primary,tags=tags,**flags))
        seller=sites[j.executor]; owner=sites[j.owner]
        owner['owned']+=1
        flown=flows[j.owner,j.executor]
        flown['jobs']+=1;flown['ref_h']+=wh;flown['worked_h']+=j.worked_h
        flown['successful']+=int(j.success);flown['ontime']+=int(j.on_time);flown['paid']+=j.service
        if j.outsourced:
            owner['outgoing']+=1;seller['incoming']+=1
            owner['bought']+=j.service;seller['sold']+=j.service
            sold_prices.append(j.locked_price);deals[j.executor].append(j.locked_price)
            times[j.owner].append((sold_time,'buy'))
            times[j.executor].append((sold_time,'sell'))
        seller['executed']+=int(np.isfinite(j.start))
        seller['start_local']+=int(not j.outsourced and np.isfinite(j.start))
        seller['executed_h']+=j.worked_h
        seller['delivered']+=int(j.success)
        seller['delivered_h']+=wh*int(j.success)
    for k,z in enumerate(sites):
        _prices(z,'bid',prices[k]);_prices(z,'award',deals[k])
        z.update(net=z['sold']-z['bought'],bid_win_pct=ratio(z['incoming'],z['bids']),
                 participation_pct=ratio(z['registered'],z['invited']),offer_pct=ratio(z['bids'],z['invited']),
                 outsource_pct=ratio(z['outgoing'],z['owned']),both=bool(z['incoming'] and z['outgoing']))
        ts=sorted(times[k],key=lambda x:x[0])
        z['switches']=sum(a[1]!=b[1] for a,b in zip(ts,ts[1:]))
    assert np.isclose(sum(z['net'] for z in sites),0.,atol=1e-7)
    metric_table=[]
    n=len(orders); hours=sum(j['ref_h'] for j in orders)
    for step in STEPS:
        count=sum(int(j[step]) for j in orders)
        work=sum(j['ref_h'] for j in orders if j[step])
        metrics[f'trade_{step}_pct']=ratio(count,n)
        metrics[f'trade_{step}_work_pct']=ratio(work,hours)
        metrics[f'trade_{step}_n']=count
        metric_table.append(dict(step=step,n=count,ref_h=work,order_pct=ratio(count,n),work_pct=ratio(work,hours)))
    for num,den in [('switch','multi'),('competitive','multi'),('positive','multi'),
                    ('two_positive','multi'),('seller_switch','multi'),('registration','call'),
                    ('deal','call'),('success','deal'),('ontime','deal'),('multi_deal','multi')]:
        for suffix,use_h in [('_pct',False),('_work_pct',True)]:
            def total(field):
                return sum((j['ref_h'] if use_h else 1) for j in orders if j[field])
            metrics[f'trade_{num}_given_{den}'+suffix]=ratio(total(num),total(den))
    for end in ['_pct','_work_pct']:
        metrics['trade_no_registration_given_call'+end]=100-metrics['trade_registration_given_call'+end]
    metrics['trade_both_roles']=sum(z['both'] for z in sites)
    metrics['trade_mean_bids']=len(bid_prices)/calls if calls else np.nan
    metrics['trade_calls']=calls
    _prices(metrics,'trade_bid',bid_prices);_prices(metrics,'trade_award',sold_prices)
    for lab in PRIORITY:
        metrics['trade_lost_'+lab]=sum(j['primary']==lab for j in orders)
    assert sum(metrics['trade_lost_'+x] for x in PRIORITY)+metrics['trade_deal_n']==n
    pd.DataFrame(orders).to_parquet(path/'trade_orders.parquet',index=False)
    pd.DataFrame(repl).to_parquet(path/'competition.parquet',index=False)
    pd.DataFrame(metric_table).to_csv(path/'funnel.csv',index=False)
    pd.DataFrame(sites).to_csv(path/'trade_centers.csv',index=False)
    pd.DataFrame(list(flows.values())).to_csv(path/'trade_flows.csv',index=False)
    return metrics
