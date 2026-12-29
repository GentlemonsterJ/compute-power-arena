"""Audit, label and pair simulated paths. This module is offline only."""
from pathlib import Path
import json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import t
from arena_v4.run import digest
from .stages import ROOT

W={288:'Kestrel W1',552:'Kestrel W2',1320:'Alibaba W1',2160:'Alibaba W2'}
INDEX=['window','offset','seed','arm']
PAIR=['profit','coverage','old_coverage','ontime','util','ceiling','trades','declared_normal','normal','witness_trades','rescue',
      'normal_delivered','normal_multi','entry_miss','firm_miss','late_signed','multi','asks','penalties','electricity',
      'credit','purchased','transfer','unstarted','wait','late','terminated','fines_remote','peak','dc_peak','delivery_cost']
def percent(x):
    return 100*x.mean() if len(x)>0 else np.nan

def rowstats(job):
    ok=job.status.eq('on_time')
    hours=job.actual*job.gpu_count
    return dict(orders=len(job),reference=hours.sum(),customer=job.customer.sum(),penalties=job.fine.sum(),
                ontime=percent(ok),coverage=100*hours[ok].sum()/hours.sum(),
                old_coverage=100*hours[ok & (job.settled<=job.prev_due)].sum()/hours.sum(),
                ceiling=100*hours[job.arrival+job.actual<=job.due].sum()/hours.sum(),
                extended=(job.due>job.prev_due+1e-9).sum(),extension_h=(job.due-job.prev_due).mean(),
                hist90=percent(job.actual<=job.hist_p90),unstarted=job.start.isna().sum(),
                wait=(job.start-job.arrival).mean(),late=job.status.eq('late').sum(),terminated=job.status.eq('terminated').sum(),
                trades=job.outsourced.sum(),credit=job.credit.sum())

def one(args):
    root,ds,off,seed,cs=args
    path=root/f'{ds}_{off}'/str(seed)
    rr=[];ct=[];tt=[];classes=[];orders=[];cases=[];sigs={}
    ident=['job_id','arrival','actual','customer','contract','est','reserve','tier','prev_due','prev_hard','gpu_count','cpu','owner','transferable','input_data_size','output_data_size','samples_json']
    first=None
    for arm,c in cs.items():
        p=path/arm
        check=json.loads((p/'verified.json').read_text())
        assert check['verified'] and len(check['hashes'])==8
        if arm=='baseline':assert check['baseline_exact']
        for file,h in check['hashes'].items():
            if digest(p/file)!=h:raise RuntimeError(str(p/file))
        def read(k):return pd.read_parquet(p/(k+'.parquet'))
        j=read('jobs').query('arrival>=0').sort_values('job_id').reset_index(drop=True)
        a=read('orders').query('time>=0').sort_values('job_id').reset_index(drop=True)
        for k in ('target','start','end','b2b_due','unit_price'):
            j[k]=pd.to_numeric(j[k])
        for k in ('fallback_start','feasible_start','fallback_cost','ask_estimate','best_cost','risk_estimated','service_estimated','predicted_default'):
            a[k]=pd.to_numeric(a[k])
        b=read('bids')
        g=read('grid').query('q>=0 and q<672')
        centers=read('centers')
        assert j.job_id.equals(a.job_id)
        if first is None:first=j[ident]
        else:pd.testing.assert_frame_equal(j[ident],first,check_exact=True)
        meta=dict(window=W[off],offset=off,seed=seed,arm=arm)
        test=j.outsourced; on=j.status.eq('on_time')
        fail=j.status.eq('terminated')
        normal=a.route.eq('normal'); proof=a.feasible_start.notna()
        declared=~a.originally_rescue
        rescue=a.route.eq('rescue')
        assert ((normal|rescue)==a.ask).all()
        assert ((test&normal)|(test&rescue)).sum()==test.sum()
        if c['route_rule']=='proof':assert (normal==((a.ask)&proof)).all()
        firm=j.booking.eq('firm')
        missed=test&(j.start.isna()|(j.start>j.target+1e-8))
        okhours=(j.actual*j.gpu_count*on).sum()
        price=g[['price1','price2','price3','price4']].values
        s=centers
        reference=j.actual*j.gpu_count
        eta=b.loc[b.won,'finish']
        late_sig=(j.b2b_due>j.due+1e-9)
        assert len(eta)==test.sum()
        cost=s.electricity.sum()+s.transfer.sum()
        assert np.isclose(s.profit.sum(),j.customer.sum()-cost-j.fine.sum()-j.auction.sum())
        r=rowstats(j)
        r.update(eligible=j.transferable.sum(),declared_pool=(declared&j.transferable).sum(),
                 proved_pool=(proof&j.transferable).sum(),asks=a.ask.sum(),participants=(a.registered>0).sum(),
                 offers=(a.valid>0).sum(),multi=(a.valid>=2).sum(),multi_pct=percent(a.valid>=2),
                 declined=(a.decision=='owner_declined').sum(),declared_normal=(declared&test).sum(),
                 normal_asks=normal.sum(),normal=(test&normal).sum(),normal_multi=(test&normal&(a.valid>=2)).sum(),
                 normal_delivered=(test&normal&on).sum(),rescue=(test&rescue).sum(),
                 witness_trades=(test&proof).sum(),witness_asks=(proof&a.ask).sum(),
                 rescue_with_slot=(test&rescue&proof).sum(),normal_with_slot=(test&normal&proof).sum(),
                 delivered_trades=(test&~fail).sum(),timely_trades=(test&on).sum(),late_signed=late_sig.sum(),
                 credit_jobs=(j.credit>0).sum(),fines_remote=j.loc[test,'fine'].sum(),
                 spent_transfer=j.transfer.sum(),auction=j.auction.sum(),purchased=j.payment.sum(),
                 gross=(j.unit_price*j.contract*j.gpu_count).sum(),entry_miss=missed.sum(),firm_miss=(missed&firm).sum(),
                 soft=(j.booking=='soft').sum(),guarded=j.protected_wait.sum(),repaired=(j.repairs>0).sum(),
                 late_if_immediate=(j.arrival+j.actual>j.due).sum(),
                 tight_miss=((j.start+j.est<=j.due+1e-10)&(j.start+j.actual>j.due)&~on).sum(),
                 no_buffer=((j.start+j.est-j.due).abs()<1/3600).sum(),
                 traded_h=reference[test].sum(),moved_pct=100*reference[test].sum()/reference.sum(),
                 util=100*g[['busy_h1','busy_h2','busy_h3','busy_h4']].to_numpy().sum()/(168*s.gpus.sum()),
                 electricity=s.electricity.sum(),transfer=s.transfer.sum(),profit=s.profit.mean(),
                 profit_per_h=s.profit.sum()/reference.sum(),delivery_cost=cost/okhours if okhours else np.nan,
                 peak=(g.base_mw+g.dc_mw).max(),dc_peak=g.dc_mw.max(),backup_mwh=g.backup_mw.sum()*.25,
                 spread=np.ptp(price,axis=1).mean(),price_sd=price.std(axis=0).mean(),
                 overload_pct=percent(g.max_line_pct>100.000001),max_line=g.max_line_pct.max(),
                 energy=g.dc_mw.sum()*.25,checked_events=check['verified_events'],
                 price_error=check['max_price_error'],profit_error=check['max_profit_error'])
        rr.append({**meta,**r})
        for tier,u in j.groupby('tier'):
            classes.append({**meta,'tier':tier,**rowstats(u)})
        for i in range(4):
            z=j.owner==i; w=j.executor==i
            ct.append({**meta,**centers.iloc[i].to_dict(),'dc':i+1,'owned':z.sum(),
                       'bought_n':(z&test).sum(),'sold_n':(w&test).sum(),
                       'normal_out':(normal&test&z).sum(),'normal_in':(normal&test&w).sum(),
                       'both':int((z&test).any() and (w&test).any()),'offers':((b.bidder==i)&(b.status=='valid')).sum(),
                       'util':100*g['busy_h'+str(i+1)].sum()/168/centers.iloc[i].gpus,
                       'coverage':100*reference[z&on].sum()/reference[z].sum() if z.any() else np.nan})
        q=j[['job_id','tier','owner','executor','arrival','est','reserve','actual','customer','due','prev_due',
             'hard','b2b_due','booking','target','start','settled','status','fine','credit','payment','transfer','auction','hist_p90']].copy()
        for col in ['ask','route','decision','registered','valid','feasible_start','originally_rescue','fallback_start',
                    'fallback_cost','ask_estimate','best_cost','risk_estimated','service_estimated','predicted_default']:
            q[col]=a[col]
        q['owner']+=1;q['executor']+=1
        q=q.assign(**meta)
        tt.append(q[test])
        if seed==101 and off==288:cases.append(q[q.job_id.isin(['12711','16952'])])
        if arm in ('due90','credit','proof','visible'):
            keys=['grid','schedule','flow','bids','orders']
            sigs[arm]=[check['hashes'][n+'.parquet'] for n in keys]
        if arm in ('baseline','due90','proof','risk_time','risk','choice','risk_old_due','early'):
            orders.append(q)
    assert sigs['due90']==sigs['credit'] and sigs['proof']==sigs['visible']
    return rr,ct,pd.concat(tt),classes,pd.concat(orders),pd.concat(cases) if cases else None

def summarize(data,root):
    frame=pd.DataFrame(data)
    frame.to_csv(root/'paths.csv',index=False)
    group=['window','offset','arm']
    x=frame.drop(columns='seed').groupby(group,sort=False)
    x.mean().reset_index().to_csv(root/'mean.csv',index=False)
    x.std().reset_index().to_csv(root/'std.csv',index=False)
    return frame

def main(run,out):
    cs=json.loads((run/'configs.json').read_text())
    assert list(cs)[0]=='baseline'
    out.mkdir(exist_ok=False,parents=True)
    base=cs['baseline']
    tasks=[(run,d,o,s,cs) for d,offs in base['windows'].items() for o in offs for s in base['seeds']]
    with ProcessPoolExecutor(10) as pool:records=list(pool.map(one,tasks))
    def collect(i):return [row for record in records for row in record[i]]
    df=summarize(collect(0),out)
    centers=pd.DataFrame(collect(1))
    centers.to_csv(out/'centers.csv',index=False)
    centers.drop(columns='seed').groupby(['window','arm','dc'],sort=False).mean().reset_index().to_csv(out/'center_mean.csv',index=False)
    trades=pd.concat([u[2] for u in records],ignore_index=True)
    trades.to_csv(out/'trades.csv',index=False)
    pd.DataFrame(collect(3)).to_csv(out/'tiers.csv',index=False)
    pd.concat([u[4] for u in records],ignore_index=True).to_parquet(out/'trace.parquet',compression='zstd',index=False)
    pd.concat([u[5] for u in records if u[5] is not None]).to_csv(out/'cases.csv',index=False)
    contrasts=[(k,c['parent']) for k,c in cs.items() if c['parent']]
    contrasts+= [('risk','proof'),('risk','baseline'),('choice','baseline'),('risk','risk_old_due'),('risk','early'),('risk','risk_local')]
    results=[]
    for offset,name in W.items():
        table=df[df.offset==offset].set_index(['arm','seed']).sort_index()
        for left,right in contrasts:
            dif=table.loc[left][PAIR]-table.loc[right][PAIR]
            for k in PAIR:
                x=dif[k].dropna()
                avg=x.mean()
                half=t.ppf(.975,len(x)-1)*x.std()/np.sqrt(len(x)) if len(x)>=2 else np.nan
                results.append(dict(window=name,left=left,right=right,metric=k,n=len(x),delta=avg,lo=avg-half,hi=avg+half,**{str(i):x.get(i,np.nan) for i in range(101,106)}))
    pd.DataFrame(results).to_csv(out/'paired.csv',index=False)
    assert len(df)==len(cs)*20
    print('Verified',len(df),'paths',df.orders.sum(),'orders',df.checked_events.sum(),'ledger entries')
    print('max errors',df.price_error.max(),df.profit_error.max())
    print(df.groupby('arm',sort=False)[['trades','normal','witness_trades','rescue','timely_trades','entry_miss','firm_miss','soft','credit','fines_remote']].sum().round(3).to_string())
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
