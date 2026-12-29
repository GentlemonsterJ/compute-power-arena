"""V6 offline paired response checks. Only capture() is invoked by the online engine."""
from dataclasses import asdict,replace
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
import math, json, gzip


def capture(views, owner_before):
    """Serialize only current plans and forecasts. No execution calendar or future truth."""
    all_views={**views,owner_before.dc:owner_before}
    return dict(hist=owner_before.grid_history,news=[asdict(n) for n in owner_before.public_history],
        sites=[dict(dc=v.dc,now=v.now,bus=v.bus,capacity=v.capacity,free=v.free,gpu_type=v.gpu_type,
                    idle=v.idle,beta=v.beta,used_this_hour=v.used_this_hour,own_demand_h=v.own_demand_h,
                    slots=[asdict(s) for s in v.slots],
                    contracts=[{k:getattr(j,k) for k in ('id','gpu','gpu_type','est','earliest','due','hard','reserve')
                                if hasattr(j,k)} for j in v.contracts])
               for v in (all_views[i] for i in range(4))])

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'V6'/'response'
CUTS=json.loads((ROOT/'protocol.json').read_text())['thresholds']

def restored(y,hist,news):
    from planning import Slot,Notice,View
    def restore(x):
        return Slot(**{k:np.inf if v is None else v for k,v in x.items()})
    return View(**{**y,'slots':tuple(map(restore,y['slots'])),
        'contracts':tuple(SimpleNamespace(**j) for j in y['contracts']),
        'ledger':(),'grid_history':tuple(map(tuple,hist)),
        'public_history':tuple(Notice(**n) for n in news),'own_feedback':()})

def movable(v,r,c,conditional):
    """DC3 earliest due job with an original and two due-feasible start choices.
    Protect DC3's conditional auction offer or fallback even when unused.
    """
    from planning import Slot,starts,calendar,feasible
    jobs={j.id:j for j in v.contracts}
    extra=() if conditional is None else (Slot(r.id,r.gpu,conditional,
                   conditional+(r.reserve or r.est),False,True,conditional),)
    menu=[]
    for slot in v.slots:
        if slot.running or slot.firm or not np.isfinite(slot.start):continue
        j=jobs[slot.id]
        if slot.start+j.est>j.due+1e-9:continue
        menu.append((j.due,j.id,slot))
    for _,key,s in sorted(menu):
        j=jobs[key]
        slots=tuple(x for x in v.slots if x.id!=key)+extra
        if not feasible(s.start,s.stop-s.start,calendar(slots,v.capacity,s.gpu)):continue
        times=starts(replace(v,slots=slots),j,c,False)
        times=[x for x in times if x+j.est<=j.due+1e-9]
        if len(times)>=2 and times[-1]-times[0]>1e-6:
            return dict(local_id=key,local_h=j.est,local_orig=s.start,early=times[0],late=times[-1])
    return None

def baseline(v,hours,local_id=None,t=None):
    """Current scheduled forecast. Existing work is present regardless of sale."""
    from planning import overlap
    jobs={j.id:j for j in v.contracts}
    load=np.zeros(len(hours));load[0]=v.used_this_hour
    for s in v.slots:
        start=s.start if local_id!=s.id else t
        if not np.isfinite(start):continue
        finish=start+jobs[s.id].est
        if s.running and finish<=v.now:finish=s.stop
        load+=s.gpu*overlap(max(start,v.now),finish,hours)
    return load

def study(row,c,seed,grid,focal=0,other=2):
    from planning import Request,options,candidates,forecasts,fees,overlap
    from market import Bid,eligible_costs,choose
    from environment import allocation_rng
    r=Request(**row['request'])
    bids=[Bid(**x) for x in row['bids']]
    snap=row['snapshot6']
    v=[restored(y,snap['hist'],snap['news']) for y in snap['sites']]
    opts=candidates(options(v[focal],r,c,grid,remote=True),c)
    assert len(opts)>0
    prices=c['offer_prices']
    menu=[None]+[Bid(focal,p,o.start,o.finish,r.gpu,r.hours) for o in opts for p in prices]
    recorded=row['decisions'].get(str(focal),row['decisions'].get(focal,{})).get('candidates',[])
    if recorded:
        assert len(recorded)==len(menu)
        assert all(abs(y['price']-x.price)<1e-9 and abs(y['start']-x.start)<1e-9
                   for x,y in zip(menu[1:],recorded[1:]))
    actual=next((x for x in bids if x.bidder==focal),None)
    factual_idx=menu.index(actual)
    original_rivals=[x for x in bids if x.bidder!=focal]
    third=next((x for x in bids if x.bidder==other),None)
    base_start=row.get('reservation')
    locked=third.start if third else (base_start if r.owner==other else None)
    task=movable(v[other],r,c,locked)
    item=dict(focal=focal,other=other,job_id=r.id,time=v[focal].now,owner=r.owner,opponent_bid=(third.price if third else None),
              focal_price=(actual.price if actual else None),focal_start=(actual.start if actual else None),
              focal_candidates=len(menu),opponent_local=bool(task),reference_price_grid=len(prices))
    if task:item.update(task)
    if not task and not third:return item,[],[]
    end=max(r.due,v[focal].now+24,(base_start or 0)+r.est,
        max(task['late'],task['local_orig'])+task['local_h'] if task else 0)
    h,d,p,_=forecasts(v[focal],c,int(np.ceil(end))-math.floor(v[focal].now)+1)
    bg=np.column_stack([baseline(q,h) for q in v])
    energy_map={}
    # Every plan includes DC3's existing work, including if it passes.
    def projections(move):
        key=move
        if key in energy_map:return energy_map[key]
        prof=bg.copy()
        if move is not None:prof[:,other]=baseline(v[other],h,task['local_id'],move)
        cap=np.array([x.capacity for x in v])
        beta=np.array([x.beta for x in v]);idle=np.array([x.idle for x in v])
        states={(r.owner,base_start),*((x.bidder,x.start) for x in original_rivals),
                *((focal,o.start) for o in opts)}
        states=sorted(states)
        states.append((-1,None))
        occ=np.broadcast_to(prof,(len(states),*prof.shape)).copy()
        for ii,(k,time) in enumerate(states):
            if time is not None:occ[ii,:,k]+=r.gpu*overlap(time,time+r.est,h)
        over=np.maximum(occ-cap,0.).sum(axis=(1,2))
        power=idle+np.minimum(occ,cap)*beta
        nodal=grid.prices(power,d,p)[:,:,focal]
        bills=(nodal*power[:,:,focal]).sum(axis=1)
        db={x:(bills[ii],nodal[ii],over[ii]) for ii,x in enumerate(states)}
        energy_map[key]=db
        return db
    cost={o.start:o.opportunity for o in opts}
    key=str(row.get('rng_key',row['id']))
    def evaluate(pool):
        candidates=eligible_costs(pool,row['fallback'],lambda x:fees(r,x.bidder,c))
        choice=(choose(candidates,allocation_rng(seed,key)) if len(candidates)>1
                else candidates[0] if candidates else None)
        return (r.owner,base_start) if choice is None else (choice.bidder,choice.start)
    def option_scenarios():
        yield 'original',None,None
        if task:
            for label in ['early','late']:yield label,task[label],None
        if third:
            for q in prices:
                if q!=third.price:yield 'rival_price',None,q
    all_rows=[];audit=[]
    for arm,move,otherprice in option_scenarios():
        db=projections(move)
        pool=[replace(b,price=otherprice) if otherprice is not None and b.bidder==other else b
              for b in original_rivals]
        matches=[evaluate(pool+([a] if a else [])) for a in menu]
        if arm=='original':assert matches[factual_idx][0]==row['executor']
        raw=np.array([-db[outcome][0]+(a.payment*(1-c['delivery_hazard'])-cost[a.start] if outcome[0]==focal else 0.)
                      for outcome,a in zip(matches,menu)])
        gains=raw-raw[0]
        pick=int(gains.argmax()) if gains.max()>1e-10 else 0
        q_costs=np.array([db[(focal,o.start)][0]-db[(-1,None)][0]+o.opportunity for o in opts])
        time_pick=int(q_costs.argmin())
        if arm=='original':
            origin=pick; origin_raw=raw.copy(); time_base=time_pick
            base_prices=db[matches[factual_idx]][1]
        a=menu[pick];old=menu[origin]
        pr=db[matches[pick]][1];pr_fixed=db[matches[factual_idx]][1]
        flag=lambda u,t:u!=t if None in (u,t) else abs(u-t)>1e-8
        bid=lambda a:a.price if a else None
        stamp=lambda a:a.start if a else None
        all_rows.append(dict(**item,arm=arm,opponent_intervention_start=move,opponent_intervention_price=otherprice,
            best_quote=bid(a),best_start=stamp(a),best_win=(matches[pick][0]==focal),
            best_executor=matches[pick][0],best_vs_pass=gains[pick],
            factual_quote_vs_pass=gains[factual_idx],factual_quote_win=(matches[factual_idx][0]==focal),
            best_raw_change=raw[pick]-origin_raw[origin],gain_if_reoptimized=raw[pick]-raw[origin],
            best_quote_changed=flag(bid(a),bid(old)),best_start_changed=flag(stamp(a),stamp(old)),
            best_bid_among_bids_changed=(flag(bid(a),bid(old)) if a and old else None),
            action_changed=pick!=origin,old_action_vs_pass=gains[origin],
            schedule_if_run=opts[time_pick].start,exec_cost_if_run=q_costs[time_pick],
            schedule_changed=flag(opts[time_base].start,opts[time_pick].start),
            schedule_regret=q_costs[time_base]-q_costs[time_pick],
            current_price=pr[0],mean_price=pr.mean(),max_price=pr.max(),bill_pass=db[matches[0]][0],
            bill_best=db[matches[pick]][0],price_fixed_mean=pr_fixed.mean(),
            price_fixed_max_delta=np.max(abs(pr_fixed-base_prices)),
            price_fixed_mean_abs_delta=np.mean(abs(pr_fixed-base_prices)),
            profile_overflow_gpu_h=db[matches[pick]][2],max_menu_overflow=max(value[2] for value in db.values()),
            start_h=h[0],hours=len(h)))
        audit.append(dict(focal=focal,other=other,job_id=r.id,arm=arm,rival_price=otherprice,chosen_index=pick,
            menu_price=[bid(a) for a in menu],menu_start=[stamp(a) for a in menu],
            menu_executor=[x[0] for x in matches],menu_gain_aud=gains,
            conditional_costs=q_costs,price_focal_best=pr,price_focal_hold=pr_fixed))
    return item,all_rows,audit

def process(p):
    """Read only snapshots for test window bids. No market simulation."""
    from grid6 import make_power
    meta=json.loads((p/'ok.json').read_text())
    key={k:meta[k] for k in ('tag','dataset','offset','seed')}
    if meta['cfg'].get('policy','adaptive')!='adaptive':
        return dict(**key,registered_orders=None,focal_registered=None,eligible=False),[],[],[]
    grid=make_power(meta['cfg'],SimpleNamespace(**{k:np.array(meta[k]) for k in ('idle','beta','cap')}))
    calls=[];results=[];cands=[];formal=0;executors={}
    with gzip.open(p/'rounds.jsonl.gz','rt') as fh:
        for line in fh:
            if '"snapshot6"' not in line and '"participants"' not in line:continue
            row=json.loads(line)
            if row['time']<meta['w'] or not row.get('participants'):continue
            assert row['id'] not in executors
            executors[row['id']]=row['executor']
            formal+=1
            assert 'snapshot6' in row
            for focal in row['participants']:
                for other in range(4):
                    if focal==other: continue
                    item,rows,menu=study(row,meta['params'],meta['seed'],grid,focal,other)
                    calls.append({**key,**item})
                    results.extend({**key,**z} for z in rows)
                    cands.extend({**key,**z} for z in menu)
    # Weighting occurs after every decision diagnostic, using offline outcomes.
    j=pd.read_parquet(p/'jobs.parquet',columns=['job_id','gpu','actual','executor']).set_index('job_id')
    assert all(j.at[k,'executor']==e for k,e in executors.items())
    work=(j.gpu*j.actual).to_dict()
    for u in calls+results:u['ref_h']=work[u['job_id']]
    return dict(**key,registered_orders=formal,eligible=True,focal_registered=sum(t['focal']==0 and t['other']==2 for t in calls)),calls,results,cands

def aggregate(raw):
    """Collapse multiple prices and times to a single potential response per order."""
    keys=['tag','dataset','offset','seed','job_id','focal','other']
    raw_original=raw[raw.arm=="original"].set_index(keys).max_menu_overflow.to_dict()
    outputs=[]
    for field,arms in [('schedule',['early','late']),('bid',['rival_price'])]:
        alt=raw[raw.arm.isin(arms)]
        for case,g in alt.groupby(keys):
            changed=g.best_bid_among_bids_changed.dropna()
            outputs.append(dict(zip(keys,case),intervention=field,ref_h=g.ref_h.iloc[0],
                probes=len(g),action_change=bool(g.action_changed.any()),bid_change=bool(g.best_quote_changed.any()),
                bid_change_conditional=bool(changed.any()) if len(changed) else np.nan,
                start_change=bool(g.best_start_changed.any()),schedule_change=bool(g.schedule_changed.any()),
                max_regret=g.gain_if_reoptimized.max(),max_schedule_loss=g.schedule_regret.max(),
                max_regret_when_bid_changes=g.gain_if_reoptimized.where(g.best_quote_changed,0.).max(),
                max_abs_price=g.price_fixed_max_delta.max(),max_abs_economic_delta=g.best_raw_change.abs().max(),
                max_overflow=g.profile_overflow_gpu_h.max(),
                any_menu_overflow=max(raw_original[case],g.max_menu_overflow.max())))
    return pd.DataFrame(outputs)

def report_agg(archive,obs,scenarios,menu):
    pd.DataFrame(archive).to_csv(OUT/'run_counts.csv',index=False)
    g=pd.DataFrame(obs)
    g.to_csv(OUT/'registration.csv',index=False)
    tab=pd.DataFrame(scenarios)
    tab.to_parquet(OUT/'response.parquet',index=False)
    pd.DataFrame(menu).to_parquet(OUT/'alternatives.parquet',index=False)
    if not scenarios:return pd.DataFrame()
    q=aggregate(tab)
    q.to_csv(OUT/'by_order.csv',index=False)
    q['main']=(q.focal==0)&(q.other==2)
    q0=q
    q=pd.concat([q0[q0.main].assign(panel='DC1_v_DC3'),q0.assign(panel='all_pairs')],ignore_index=True)
    slopes=[]
    for group in (['tag','dataset','panel','intervention'],['tag','dataset','panel','intervention','offset','seed']):
        estimates=[]
        for case,z in q.groupby(group):
            ids=dict(zip(group,case))
            value={**ids,'n':len(z)}
            for col in ('action_change','bid_change','start_change','schedule_change','bid_change_conditional'):
                value[col+'_n']=int(z[col].notna().sum())
                value[col+'_events']=int(z[col].dropna().sum())
                value[col+'_pct']=100*z[col].dropna().mean() if z[col].notna().any() else np.nan
                subset=z[z[col].notna()]
                value[col+'_work_pct']=100*subset[subset[col].astype(bool)].ref_h.sum()/subset.ref_h.sum() if len(subset) else np.nan
            for col in ('max_regret','max_schedule_loss','max_abs_price','max_abs_economic_delta'):
                value[col+'_mean']=z[col].mean()
                value[col+'_max']=z[col].max()
                value[col+'_p95']=z[col].quantile(.95)
            value['overflow_n']=int((z.max_overflow>1e-8).sum())
            strict=z[z.any_menu_overflow<=1e-8]
            value['strict_n']=len(strict)
            value['strict_schedule_events']=int(strict.schedule_change.sum())
            value['strict_bid_events']=int(strict.bid_change.sum())
            estimates.append(value)
            if len(group)==4:
                for threshold in CUTS:
                    slopes.append(dict(**ids,threshold=threshold,n=len(z),
                         action_pct=100*(z.max_regret>threshold).mean(),
                         bid_pct=100*(z.max_regret_when_bid_changes>threshold).mean(),
                         schedule_pct=100*(z.max_schedule_loss>threshold).mean(),
                         direct_price_pct=100*(z.max_abs_price>threshold).mean()))
        t=pd.DataFrame(estimates)
        if len(group)==4:result=t
        t.to_csv(OUT/('aggregate.csv' if len(group)==4 else 'by_seed.csv'),index=False)
    pd.DataFrame(slopes).to_csv(OUT/'thresholds.csv',index=False)
    return result

def build(workers=8):
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(parents=True,exist_ok=True)
    inputs=[p.parent for p in sorted((OUT.parent/'runs').glob('*/*/*/ok.json'))]
    if not inputs:raise RuntimeError('No completed V6 runs')
    data=[[] for _ in range(4)]
    with ProcessPoolExecutor(workers) as pool:
        for i,rows in enumerate(pool.map(process,inputs)):
            data[0].append(rows[0])
            for k in (1,2,3):data[k].extend(rows[k])
            if i%20==19:print(i+1,'V6 responses complete',flush=True)
    m=report_agg(*data)
    if not m.empty:
        print(m[['tag','dataset','panel','intervention','n','bid_change_pct','schedule_change_pct','max_regret_max','max_abs_price_max']].round(6).to_string(index=False))
    return data[1]

def focal_window(j,h,s,focal):
    # Per replica. Warm arrivals create load and actual prices but their
    # customer contracts and variable electricity charges belong to warm-up.
    from planning import overlap
    test=j[j.arrival>=s.w]
    tc=test[(test.owner==focal)&(test.settled<=s.end+1e-9)]
    sc=test[(test.executor==focal)&(test.settled<=s.end+1e-9)]
    window=np.arange(s.w,s.end)
    y=test[(test.executor==focal)&test.start.notna()]
    usage=y.gpu.to_numpy()@overlap(y.start.to_numpy(),(y.start+y.worked_h/y.gpu).to_numpy(),window)
    bill=np.dot(s.idle[focal]+s.beta[focal]*usage,h['price'][window,focal])
    invoiced=test[test.owner==focal]
    raw=sum(tc.customer)-sum(tc.fine)+sum(sc.service)-sum(tc.service)-sum(invoiced.inquiry+invoiced.transfer)
    return float(raw-bill),float(bill),float(sum(tc.fine))

def replay(task):
    """A single offline deviation. No DC1 policy receives the displaced bid or plan."""
    from scenarios import scenario
    from environment import Arena
    from beliefs import predict_outcome
    from evolve import taskpath,jsonable
    arm,info=task
    focal,other=info["focal"],info["other"]
    p=taskpath(info['tag'],info['dataset'],info['offset'],info['seed'])
    if info.get('reversal',False):
        destination=OUT/'reversals'/info['dataset']/f"{info['offset']}_{info['seed']}_{info['job_id']}"/arm
    else:
        destination=OUT/'branches'/info['tag']/info['dataset']/arm
    destination.mkdir(exist_ok=True,parents=True)
    meta=json.loads((p/'ok.json').read_text())
    s=scenario(meta['cfg'],meta['dataset'],meta['offset'],meta['seed'])
    s_id=info['job_id'];schedule=arm in ('early','original_plan','late')
    class Shift(Arena):
        protected=None
        def move(self,st,*args,**kwargs):
            if self.protected==st.job.id:return
            super().move(st,*args,**kwargs)
    a=Shift(s,meta['cfg'].get('policy','adaptive'),rules=s.rules,detail=False)
    with gzip.open(p/'rounds.jsonl.gz','rt') as f:
        prefix=[]
        for line in f:
            x=json.loads(line)
            if x['id']==s_id:before=x;break
            prefix.append(x)
    original=a.platform.solicit
    change={}
    def override(job,views,players):
        r,names,bids,diag=original(job,views,players)
        if job.id!=s_id:return r,names,bids,diag
        assert not change and list(names)==before['participants']
        assert jsonable([asdict(x) for x in bids])==before['bids']
        if schedule:
            target=info['local_id']
            requested=info[arm if arm!='original_plan' else 'local_orig']
            st=a.pending[other][target]
            assert not st.firm and not np.isfinite(st.start)
            assert np.isclose(max(st.plan,a.now),info['local_orig'])
            change.update(local_id=target,requested=requested)
            a.move(st,requested,'intervention',job.id,None)
            a.protected=target
            # Reserve the shifted local job in DC3's rescheduling sweep until
            # start. No synthetic contract or exogenous visibility to others.
            old_replan=players[other].reschedule
            def protected(v):
                return old_replan(replace(v,slots=tuple(replace(z,firm=True) if z.id==target else z for z in v.slots)))
            players[other].reschedule=protected
        else:
            q=players[other]
            rate=(min if arm=='low' else max)(q.c['offer_prices'])
            assert any(x.bidder==other for x in bids)
            bids=tuple(replace(x,price=rate) if x.bidder==other else x for x in bids)
            new=next(x for x in bids if x.bidder==other)
            # Subsequent updates use the actual imposed own bid.
            worlds=q.predictor.scenarios(views[other],r,names,q.c)
            q.events[r.id]=(predict_outcome(worlds,q.weights,new,q.c,r),r)
            change.update(altered_price=rate)
        return r,names,bids,diag
    a.platform.solicit=override
    _,_,j,h=a.run()
    assert change
    i=len(prefix)
    def action(row):
        return {k:row.get(k) for k in ('id','owner','owner_action','time','fallback','reservation','participants','bids','executor','planned')}
    assert jsonable([action(z) for z in a.rounds[:i]])==[action(z) for z in prefix]
    after=a.rounds[i]
    assert after['id']==s_id and before['fallback']==after['fallback']
    assert [x for x in before['bids'] if x['bidder']!=other]==[x for x in after['bids'] if x['bidder']!=other]
    factual=pd.read_parquet(p/'jobs.parquet')
    assert factual.job_id.tolist()==j.job_id.tolist()
    assert np.array_equal(factual.actual.to_numpy(),j.actual.to_numpy())
    with np.load(p/'grid.npz') as fh:
        n=math.floor(info['time'])
        for k in ('price','busy','mw'):assert np.allclose(fh[k][:n],h[k][:n],atol=1e-9,rtol=0.)
        actual=focal_window(factual,fh,s,focal)
        from score import window_profit
        assert np.isclose(actual[0],window_profit(factual,fh,s)[focal],rtol=0.,atol=1e-7)
        diff=np.abs(fh['price'][s.w:s.end,focal]-h['price'][s.w:s.end,focal])
        prev=fh['price'][:,focal]
    changed=focal_window(j,h,s,focal)
    assert np.isclose(changed[0],window_profit(j,h,s)[focal],rtol=0.,atol=1e-7)
    if schedule:
        change['started_original']=factual[factual.job_id==info['local_id']].start.iloc[0]
        change['started_intervention']=j[j.job_id==info['local_id']].start.iloc[0]
    j.to_parquet(destination/'jobs.parquet',index=False)
    np.savez_compressed(destination/'delta.npz',price=h['price'],price0_focal=prev,mw=h['mw'],busy=h['busy'])
    item={k:info[k] for k in ['tag','dataset','offset','seed','job_id','time','opponent_bid','focal_price','focal_start','focal','other']}
    out=dict(**item,arm=arm,**change,executor_before=before['executor'],executor_after=after['executor'],
        focal_profit_before=actual[0],focal_profit_after=changed[0],focal_profit_diff=changed[0]-actual[0],
        focal_electric_diff=changed[1]-actual[1],focal_fines_diff=changed[2]-actual[2],
        max_focal_price_diff=diff.max(),mean_focal_price_diff=diff.mean(),
        sites_changed=(j.executor!=factual.executor).sum(),
        starts_changed=(~np.isclose(j.start,factual.start,atol=1e-8,rtol=0,equal_nan=True)).sum())
    (destination/'intervention.json').write_text(json.dumps(jsonable(dict(out,original=action(before),branch=action(after))),indent=2))
    return out

def replay_samples(items,workers=6):
    from concurrent.futures import ProcessPoolExecutor
    tasks=[]
    # Choose on eligibility, not on any outcome, traffic, gain or price effect.
    for tag in ['V6_D','V6_B']:
        for ds in ['kestrel','alibaba']:
            pool=sorted([x for x in items if x['dataset']==ds and x['tag']==tag],
                  key=lambda z:(not (z['focal']==0 and z['other']==2),z['offset'],z['seed'],z['time'],z['job_id'],z['focal'],z['other']))
            shift=next((x for x in pool if x['opponent_local']),None)
            price=next((x for x in pool if pd.notna(x['opponent_bid'])),None)
            if shift:tasks.extend((u,shift) for u in ['original_plan','early','late'])
            if price:tasks.extend((u,price) for u in ['low','high'])
    if not tasks:
        print('No eligible matched actions in V6_B or V6_D')
        return
    with ProcessPoolExecutor(workers) as pp:
        records=[]
        for row in pp.map(replay,tasks):
            records.append(row)
            pd.DataFrame(records).to_csv(OUT/'branches.csv',index=False)
            print('replayed',row['tag'],row['dataset'],row['arm'],row['focal_profit_diff'],flush=True)

def replay_reversals(items,workers=6):
    # Selected on a positive offline indicator. Preserve these cases separately
    # from the pre-ordered eligibility sample, never use for prevalence estimates.
    from concurrent.futures import ProcessPoolExecutor
    orders=pd.read_csv(OUT/'by_order.csv',dtype={'job_id':str})
    rev=orders.query("tag=='V6_D' and focal==0 and other==2 and intervention=='schedule' and schedule_change")
    def id_tuple(x):
        return tuple(x[k] for k in ('dataset','offset','seed','job_id','tag','focal','other'))
    eligible={id_tuple(x) for x in rev.to_dict('records')}
    tasks=[(arm,dict(item,reversal=True)) for item in items if id_tuple(item) in eligible
           for arm in ('original_plan','early','late')]
    assert len(tasks)==3*len(eligible)
    if not tasks:return
    with ProcessPoolExecutor(workers) as pool:
        records=pd.DataFrame(list(pool.map(replay,tasks)))
    records.to_csv(OUT/'reversals.csv',index=False)
    print('Selected schedule reversals',len(eligible),'full branches completed',len(records))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--only',choices=['local','replay','reversals','all'],default='all')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.only in ('replay','reversals'):
        items=pd.read_csv(OUT/'registration.csv',dtype={'job_id':str,'local_id':str},float_precision='round_trip').to_dict('records')
    else:
        items=build(args.workers)
    if args.only in ('all','replay'):replay_samples(items,args.workers)
    if args.only in ('all','reversals'):replay_reversals(items,args.workers)
