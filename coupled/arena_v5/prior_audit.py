"""Independent V4 replay and one-step inquiry diagnostics, offline evaluation only."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from arena_v4.calendar_ops import Calendar
from arena_v4.engine import Engine
from arena_v4.inputs import hardware,load
from arena_v4.market import Market
from arena_v4.policies import Rule,menu

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'arena_v4'/'firm_runs'
CFG=json.loads((ROOT/'effective.json').read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def current_terms(agent,job,d):
    """Recompute V4 inquiry costs from the buyer's *past* activity and client terms."""
    c=agent.c
    k=c['prior_trials']
    p=(k*c['prior_success']+agent.success)/(k+agent.queries)
    unit=(k*c['prior_price']+agent.total)/(k+agent.success)
    volume=job.input_gb+job.output_gb
    transfer=volume*sum(x for i,x in enumerate(c['transfer_per_gb']) if i!=job.owner)/3
    fee=c['auction_cost']
    service=unit*job.hours
    risk=c['delivery_hazard']*job.termination
    local=d.fallback
    def test(s=service,t=transfer,h=risk,f=fee):
        return (f+p*(s+t+h)+(1-p)*local)<local
    expected=fee+p*(service+transfer+risk)+(1-p)*local
    assert expected==d.expected and (test() and job.mobile)==d.ask
    return dict(history_queries=agent.queries,history_deals=agent.success,p=p,
                predicted_unit=unit,service=service,transfer=transfer,risk=risk,fee=fee,
                fee_scaled=fee/p,local=local,inquiry=expected,
                margin_if_success=local-service-transfer-risk-fee/p,
                max_unit_to_ask=(local-transfer-risk-fee/p)/job.hours,
                gate=test(),no_service=test(s=0.),no_fee=test(f=0.),no_risk=test(h=0.),
                no_transfer=test(t=0.),no_risk_no_transfer=test(t=0.,h=0.),
                no_charges_except_service=test(t=0.,f=0.,h=0.),
                prior_only=test(s=c['prior_price']*job.hours))


def isolated_market(engine,shadow,j,d):
    """One hypothetical solicitation. Each clone still sees only its own filtered view."""
    views=tuple(shadow.view(i) for i in range(4))
    c=engine.c
    market=Market(c,engine.market.seed)
    calendars=[Calendar(v.capacity,v.cpu_capacity,v.slots) for v in views]
    a=market.clear(j,replace(d,ask=True),views,deepcopy(engine.agents),calendars,engine.lines.copy())
    win=a.winner
    count=sum(why=='valid' for _,why,_ in a.private)
    charge=(a.best_cost if a.best_cost is not None else np.inf)+c['auction_cost']
    return dict(shadow_valid=count,shadow_best=a.best_cost,shadow_accept=win is not None,
                shadow_seller=(win.seller+1 if win else None),
                shadow_net_cheap=bool(win and charge<d.fallback),
                shadow_with_hazard=bool(win and charge+c['delivery_hazard']*j.termination<d.fallback))


class Observer(Engine):
    def enter(self,j):
        if j.arrival>=0:
            # Only these two objects can change during a view() read, so copy them too.
            clone=copy(self)
            clone.supply=copy(self.supply)
            clone.demand=[deque(q) for q in self.demand]
            v=clone.view(j.owner)
            actor=deepcopy(self.agents[j.owner])
            d=actor.dispatch(v,j)
            opts=dict(menu(v,j,self.c))
            late=d.start is None or d.start+j.est>j.due
            nominal=j.mobile and not late
            rows=dict(job_id=j.id,immediate_cost=opts.get(v.now),selected_cost=opts.get(d.start),
                      free_gpu=v.free_gpu,free_cpu=v.free_cpu,menu_options=len(opts),
                      has_timely_option=any(t+j.est<=j.due for t in opts),
                      normal_mobile=nominal,rescue_condition=late,**current_terms(actor,j,d))
            if nominal:
                rows.update(isolated_market(self,clone,j,d))
            self.probe.append(rows)
        return super().enter(j)


def case(args):
    ds,off,seed=args
    folder=ROOT/f'{ds}_{off}'/str(seed)/'market'
    original=json.loads((folder/'verified.json').read_text())
    df=load(ds,off,seed)
    hw=hardware(ds,off)
    cpu=np.maximum(CFG['cpu_floor'],CFG['cpu_per_card']*hw[2])
    agents=[Rule(i,'markup',deepcopy(CFG)) for i in range(4)]
    eng=Observer(df,hw,cpu,off,seed,agents,deepcopy(CFG),'live')
    eng.probe=[]
    results=eng.run()
    assert len(results)==8 and original['verified']
    for k,table in results.items():
        file=folder/(k+'.parquet')
        assert sha(file)==original['checksums'][file.name]
        pd.testing.assert_frame_equal(pd.read_parquet(file),table,check_exact=True,check_dtype=False)
    jobs=results['jobs'].query('arrival>=0').rename(columns={'transfer':'actual_transfer'})
    orders=results['orders'][['job_id','fallback_start','valid','best_cost','ask','decision']]
    wins=results['bids'].query('won')[['job_id','finish']]
    a=jobs.merge(orders,on='job_id',validate='1:1').merge(pd.DataFrame(eng.probe),on='job_id',validate='1:1')
    a=a.merge(wins,on='job_id',how='left',validate='1:1')
    assert len(a)==len(jobs)
    a=a.assign(dataset=ds,offset=off,seed=seed)
    for k in ['immediate_cost','selected_cost','shadow_best','shadow_seller','shadow_valid']:
        a[k]=pd.to_numeric(a.get(k,np.nan))
    for k in ['shadow_net_cheap','shadow_accept','shadow_with_hazard']:
        a[k]=a.get(k,False)
        a[k]=a[k].astype('boolean')
    z=a.loc[a.normal_mobile & a.ask]
    assert (z.shadow_valid==z.valid).all() and (z.shadow_accept==z.outsourced).all()
    np.testing.assert_allclose(z.shadow_best,z.best_cost,equal_nan=True)
    assert (z.loc[z.outsourced,'shadow_seller']==z.loc[z.outsourced,'executor']+1).all()
    a['on_time']=a.status=='on_time'
    a['immediate_ok']=a.arrival+a.actual<=a.due
    a['computed_on_time']=a.start+a.actual<=a.due
    a['expected_late']=a.outsourced & (a.finish>a.due)
    failed=a.outsourced & ~a.on_time
    a['late_class']=np.select([failed & ~a.immediate_ok,failed & a.immediate_ok & ~a.computed_on_time,
                               failed & a.immediate_ok & a.computed_on_time],
                              ['zero_wait_miss','too_late_for_actual','return_only'],'')
    a['can_start_now']=~a.outsourced & a.immediate_cost.notna()
    a['cheaper_later']=a.can_start_now & (a.fallback_start>a.arrival+1e-7) & (a.selected_cost+1e-9<a.immediate_cost)
    a['miss_after_delay']=(a.cheaper_later & ~a.on_time & a.immediate_ok & (a.start==a.fallback_start)
        & (a.start+a.est<=a.due+1e-7) & ~a.computed_on_time & (a.revisions==0) & (a.repairs==0))
    a['slack_sec']=(a.due-a.start-a.est)*3600
    a['forecast_saving']=a.immediate_cost-a.selected_cost
    print('PASS',ds,off,seed,len(a),flush=True)
    return a


GATES='gate no_service no_fee no_risk no_transfer no_risk_no_transfer no_charges_except_service prior_only'.split()
COSTS='local service risk transfer fee_scaled predicted_unit max_unit_to_ask p'.split()


def stats(z):
    m=z.loc[z.normal_mobile]
    t=z.loc[z.outsourced]
    delayed=z.loc[z.miss_after_delay]
    unasked=m.loc[~m.ask]
    r=dict(orders=len(z),mobile=z.transferable.sum(),trades=len(t),rescue=t.rescue_condition.sum(),
           rescue_has_timely=(t.rescue_condition&t.has_timely_option).sum(),
           predicted_late=t.expected_late.sum(),predicted_late_miss=(t.expected_late&~t.on_time).sum(),
           on_time=t.on_time.sum(),late=(t.status=='late').sum(),terminated=(t.status=='terminated').sum(),
           local_jobs=(~z.outsourced).sum(),local_now=z.can_start_now.sum(),cheaper_later=z.cheaper_later.sum(),
           miss_after_delay=len(delayed),no_slack=(delayed.slack_sec.abs()<1).sum(),
           predicted_saving=delayed.forecast_saving.sum(),miss_penalties=delayed.fine.sum(),
           normal_mobile=len(m),normal_asks=m.ask.sum(),normal_trades=m.outsourced.sum(),
           shadow_unasked=len(unasked),shadow_offered=(unasked.shadow_valid>0).sum(),
           shadow_multi=(unasked.shadow_valid>=2).sum(),shadow_accept=unasked.shadow_accept.sum(),
           shadow_net_cheap=unasked.shadow_net_cheap.sum(),shadow_with_hazard=unasked.shadow_with_hazard.sum(),
           fee_floor_only=(m.local>m.fee_scaled).sum(),
           risk_over_local=(m.risk>=m.local).sum(),service_over_local=(m.service>=m.local).sum(),
           transfer_over_local=(m.transfer>=m.local).sum())
    r.update({k:(t.late_class==k).sum() for k in ['zero_wait_miss','too_late_for_actual','return_only']})
    r.update({k:int(m[k].sum()) for k in GATES})
    r.update({'median_'+k:m[k].median() for k in COSTS})
    return r


def summarize(a):
    outputs={}
    for name,keys in [('window',['dataset','offset']),('by_seed',['dataset','offset','seed'])]:
        summary=[]
        for values,z in a.groupby(keys,sort=True):
            summary.append(dict(zip(keys,values),**stats(z)))
        outputs[name]=pd.DataFrame(summary).sort_values(keys[1:])
    outputs['pooled']=pd.DataFrame([stats(a)])
    K=outputs['window'].query('offset==288').iloc[0]
    T=outputs['pooled'].iloc[0]
    assert [T.trades,T.rescue,T.predicted_late]==[815,807,295]
    assert [T.zero_wait_miss,T.too_late_for_actual,T.return_only]==[115,287,1]
    assert [K.local_now,K.cheaper_later,K.miss_after_delay,K.no_slack]==[4588,3674,792,375]
    assert T.normal_mobile==9833 and T.normal_asks==18 and T.normal_trades==8
    assert len(a)==27285
    keys=['dataset','offset','seed','job_id','owner','executor']
    diagnosis='arrival due est actual reserve fallback_start start end settled customer fine status'.split()
    costs='free_gpu free_cpu menu_options immediate_cost selected_cost forecast_saving slack_sec repairs revisions'.split()
    outputs['delay_cases']=a.loc[a.miss_after_delay,keys+diagnosis+costs]
    outputs['case_12711']=outputs['delay_cases'].query("job_id=='12711' and offset==288 and seed==101")
    assert len(outputs['case_12711'])==1
    outputs['trades']=a.loc[a.outsourced,keys+diagnosis+
         'finish payment rescue_condition has_timely_option expected_late immediate_ok computed_on_time late_class'.split()]
    outputs['gate']=a.loc[a.normal_mobile,keys+
         'arrival tier est contract due fallback_start history_queries history_deals fee'.split()+
         COSTS+['inquiry','margin_if_success']+GATES+
         'ask decision shadow_valid shadow_best shadow_seller shadow_accept shadow_net_cheap shadow_with_hazard'.split()]
    for name,d in outputs.items():
        if 'owner' in d:
            d=d.copy()
            d[['owner','executor']]+=1
        outputs[name]=d
    return outputs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'prior')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    todo=[(d,off,seed) for d,windows in CFG['windows'].items() for off in windows for seed in CFG['seeds']]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        a=pd.concat(pool.map(case,todo),ignore_index=True)
    reports=summarize(a)
    args.out.mkdir(exist_ok=True,parents=True)
    for k,v in reports.items():
        v.to_csv(args.out/(k+'.csv'),index=False,float_format='%.13g')
    print(reports['window'].to_string(index=False))
    print(reports['pooled'].T.to_string())
    print('PASS 20 V4 paths, 160 archived tables match, all regression checks passed.')


if __name__=='__main__':
    main()
