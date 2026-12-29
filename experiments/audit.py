"""Independent replay of receipts, per-job constraints and ledger summaries."""
import numpy as np
import pandas as pd
from experiments.gpu import CFG,location,environment,BASE
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from src.data_adapter.prepare import contracts

def check(name):
    where=location(name)
    seed=CFG['seeds'][0]
    metrics=pd.read_csv(where/'metrics.csv',dtype={'policy':str})
    assert len(metrics)==6*len(CFG['seeds'])*len(CFG['markets'])*5
    assert not metrics.duplicated(['case','policy','scope','seed']).any()
    key=['case','policy','seed']
    system=metrics[metrics.scope=='system'].set_index(key).sort_index()
    centers=metrics[metrics.scope!='system']
    for k in ['Benefits','used','available','won','penalties','ontime','busy']:
        assert np.allclose(centers.groupby(key)[k].sum().sort_index(),system[k])
    for k in ['won','busy','slowdown_sum','penalties','used','ontime','late_dead']:
        a=metrics[metrics.policy=='coop'].sort_values(['case','scope','seed'])
        b=metrics[metrics.policy=='1111'].sort_values(['case','scope','seed'])
        assert np.allclose(a[k],b[k])
    d=pd.read_csv(BASE/f'{name}.csv.gz')
    d.arrival_time-=d.arrival_time.min()
    c=contracts(d,seed,CFG['contract'])
    res,profiles=environment(name,'medium')
    power=profiles[0]
    speed=(power-CFG['energy']['idle_w'])/CFG['energy']['dynamic_w']
    prefix=np.r_[0,np.cumsum(speed*3600)]
    def elapsed(t):
        i=(t//3600).astype(int)
        return prefix[i]+speed[i]*(t-i*3600)
    def integrate(t):
        i=(t//3600).astype(int)
        return np.r_[0,np.cumsum(power)][i]+power[i]*(t-i*3600)/3600
    daily=[]; records=[]
    days=d.arrival_time//86400
    for policy in CFG['markets']:
        log=pd.read_csv(where/(policy+'.log.gz'),header=None)
        bids=log[log[0]=='bid']
        win=bids[bids[3]>=0]
        run=log[log[0]=='run'].set_index(1).sort_index()
        win=win.set_index(1).sort_index()
        ids=run.index
        assert ids.is_unique and win.index.equals(ids) and run[3].equals(win[3])
        assert np.allclose(run[5],win[5])
        assert (run[2]>=win[2]).all() and (win[2]>=d.arrival_time[ids]).all()
        assert (win[2]<=c.due_time[ids]).all()
        q=np.sort(win[[6,7,8,9]].values,axis=1)
        assert np.allclose(win[[6,7,8,9]].values[np.arange(len(win)),win[3].values],q[:,0])
        assert np.allclose(np.where(np.isinf(q[:,1])|(policy=='coop'),win[4],q[:,1]),win[5])
        assert np.isinf(bids[bids[3]<0][[6,7,8,9]]).all().all()
        receipt=c.loc[ids]
        prices=receipt.min_price+(receipt.max_price-receipt.min_price)*(win[2]-d.arrival_time[ids])/(receipt.due_time-d.arrival_time[ids])
        assert np.allclose(prices,win[4])
        linear=receipt.penalty+(receipt.penalty_max-receipt.penalty)*(run[4]-receipt.due_time)/(receipt.deadline-receipt.due_time)
        fines=np.where(run[4]<=receipt.due_time,0,np.where(run[4]>receipt.deadline,receipt.penalty_dead,linear))
        assert np.allclose(fines,run[6])
        assert np.allclose(elapsed(run[4].values)-elapsed(run[2].values),d.actual_runtime[ids],atol=1e-5)
        assert np.array_equal(run[7],d.gpu_count[ids]) and run[[8,9]].min().min()>=0
        for (dc,sku),g in run.groupby([3,d.gpu_type[ids]]):
            cap=res[dc]['free'][res[dc]['types'].index(sku)]
            for val,lim in [(g[7],cap),(d.cpu_count[g.index],cap*CFG['cpu_per_gpu'])]:
                times=np.r_[g[2],g[4]]
                delta=np.r_[val,-val]
                # Release before arrival at the same timestamp.
                occupied=np.cumsum(delta[np.lexsort((delta,times))])
                assert occupied.max()<=lim and occupied.min()>=0
        ref=system.loc[('medium',policy,seed)]
        assert len(ids)==ref.won and np.isclose(run[5].sum()-fines.sum(),ref.Benefits)
        energy=((integrate(run[4].values)-integrate(run[2].values))*run[7]).sum()
        assert np.isclose(energy,ref.used)
        slowdown=(run[4]-d.arrival_time[ids])/(run[4]-run[2])
        short=d.actual_runtime[ids]<60
        assert np.isclose(slowdown.mean(),ref.Slowdown)
        records.append(dict(trace=name,seed=seed,policy=policy,attempts=len(bids),wins=len(ids),
                            slowdown=slowdown.mean(),median=slowdown.median(),p95=slowdown.quantile(.95),
                            short_orders_pct=100*short.mean(),short_slowdown_weight_pct=100*slowdown[short].sum()/slowdown.sum(),
                            penalties=fines.sum(),revenue=run[5].sum(),energy_wh=energy))
        # Calendar-bin analogue at the original time origin. Attribute to arrival cohort.
        dc0=run[run[3]==0]
        u=pd.DataFrame({'orders':days.value_counts(),'awards':days[ids].value_counts(),
                     'dc0_wins':days[dc0.index].value_counts(),
                     'dc0_benefits':(dc0[5]-dc0[6]).groupby(days[dc0.index]).sum(),
                     'system_benefits':(run[5]-run[6]).groupby(days[ids]).sum(),
                     'late':(run[4]>receipt.due_time).groupby(days[ids]).sum()}).fillna(0)
        u.index.name='day'
        u['trace']=name; u['policy']=policy; u['seed']=seed
        daily.append(u.reset_index())
    pd.concat(daily).to_csv(where/'by_day.csv',index=False)
    return records

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        records=[r for rows in pool.map(check,CFG['capacity_per_dc']) for r in rows]
    print('validated runs',len(records),'accepted jobs',sum(r['wins'] for r in records))
    pd.DataFrame(records).to_csv('results/verified_ledgers.csv',index=False)
