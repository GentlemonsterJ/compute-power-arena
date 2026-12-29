"""Offline reconciliation only. Read recorded executions without loading any policy."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/'util_audit'
OUT.mkdir(exist_ok=True)
d=pd.read_csv(BASE/'archive/market_seeds.csv')
d=d.loc[d.stage.isin(['control','full']) & d.arm.isin(['park','fp','ewa'])]
assert len(d)==120
rows=[]
pairs=[]
for (stage,win,seed),z in d.groupby(['stage','window','seed']):
    site={'Kestrel W1':'kestrel_288','Kestrel W2':'kestrel_552','Alibaba W1':'alibaba_1320','Alibaba W2':'alibaba_2160'}[win]
    key=dict(stage=stage,window=win,dataset=win.split()[0],seed=seed)
    data={}
    for r in z.itertuples():
        p=BASE/'archive'/stage/site/str(seed)/r.arm
        j=pd.read_parquet(p/'jobs.parquet').set_index('job_id',verify_integrity=True).sort_index()
        g=pd.read_parquet(p/'grid.parquet').query('0<=q<672').sort_values('q')
        c=pd.read_parquet(p/'centers.parquet').sort_values('dc')
        cap=c.gpus.to_numpy()
        avail=cap.sum()*168
        meter=g[[f'busy_h{i}' for i in range(1,5)]].to_numpy()
        assert len(meter)==672 and (j.start.isna()==j.end.isna()).all()
        # Split the contribution of a job exactly at each quarter boundary.
        reconstruct=np.zeros_like(meter)
        for a,b,k,n in j.loc[j.start.notna(),['start','end','executor','gpu_count']].itertuples(index=False,name=None):
            left=max(0,int(np.floor(a*4)))
            right=min(672,int(np.ceil(b*4)))
            if left>=right: continue
            h=np.arange(left,right)*.25
            reconstruct[left:right,k]+=n*(np.minimum(h+.25,b)-np.maximum(h,a))
        np.testing.assert_allclose(reconstruct,meter,atol=1e-8,rtol=0)
        assert abs(meter.sum()/avail*100-r.gpu_util)<1e-8
        busy=j.gpu_count*(j.end.clip(0,168)-j.start.clip(0,168)).fillna(0)
        warm=busy.loc[j.arrival<0].sum()
        x=j[j.arrival>=0].copy()
        x['busy']=busy[x.index]
        x['ref']=x.actual*x.gpu_count
        x['run']=(x.end-x.start).fillna(0)*x.gpu_count
        x['tail']=x.run-x.busy
        x['never']=x.ref.where(x.start.isna(),0.)
        x['short']=x.ref-x.run-x.never
        assert x.short.min()>-1e-8 and x['tail'].min()>-1e-8
        assert abs(warm+x.ref.sum()-x.never.sum()-x.short.sum()-x['tail'].sum()-meter.sum())<1e-7
        data[r.arm]=x,meter,cap
        rows.append(dict(**key,arm=r.arm,cards=cap.sum(),capacity=avail,demand=x.ref.sum(),warm=warm,
              never=x.never.sum(),short=x.short.sum(),tail=x['tail'].sum(),busy=meter.sum(),util=r.gpu_util,
              jobs=len(x),n_never=x.start.isna().sum(),n_short=(x.short>1e-7).sum(),trades=x.outsourced.sum(),
              remote_gpu_h=x.busy[x.outsourced].sum(),rate=100*x.outsourced.mean(),
              err=np.abs(reconstruct-meter).max(),on_time_gpu_h=r.ontime_h))
    for a,b in combinations(['park','fp','ewa'],2):
        x,m,cap=data[a];y,n,cap2=data[b]
        np.testing.assert_array_equal(cap,cap2)
        cols=['arrival','actual','owner','due','hard','gpu_count','customer']
        pd.testing.assert_frame_equal(x[cols],y[cols],check_exact=True)
        both=x.start.notna() & y.start.notna()
        pairs.append(dict(**key,a=a,b=b,net_gpu_h=m.sum()-n.sum(),net_pp=(m.sum()-n.sum())*100/avail,
            absolute_pp=abs(m.sum()-n.sum())*100/avail,slot_site_abs_h=np.abs(m-n).sum(),
            mean_abs_site_pp=np.mean(np.abs((m-n).sum(axis=0)*100/(cap*168))),
            start_change_pct=100*((x.start[both]-y.start[both]).abs()>=1/60-1e-9).mean(),
            exec_change_pct=100*(x.executor[both]!=y.executor[both]).mean(),
            status_change_pct=100*(x.status!=y.status).mean(),same_work_pct=100*((x.busy-y.busy).abs()<1e-7).mean(),
            equals_full_pct=100*(((x.busy-x.ref).abs()<1e-7)&((y.busy-y.ref).abs()<1e-7)).mean(),
            slot_changed_pct=100*(np.abs(m-n).max(axis=1)>1e-7).mean()))
u=pd.DataFrame(rows);p=pd.DataFrame(pairs)
for k,f,cols in [('breakdown',u,['arm']),('pairs',p,['a','b'])]:
    f.to_csv(OUT/(k+'.csv'),index=False)
    for scope in ['window','dataset']:
        a=f.groupby(['stage',scope]+cols).mean(numeric_only=True).drop(columns='seed')
        a.to_csv(OUT/(k+'_'+scope+'.csv'))
print('Paths',len(u),'max error',u.err.max())
print(u.query("stage=='full'").groupby(['window','arm']).mean(numeric_only=True).drop(columns=['seed','err','jobs','remote_gpu_h']).round(3).to_string())
print(p.query("stage=='full' and a=='park' and b=='fp'").groupby('window').mean(numeric_only=True).round(3).to_string())
print(p.query("stage=='full' and a=='park' and b=='fp'").groupby('dataset').mean(numeric_only=True).round(3).to_string())
sites=pd.read_csv(BASE/'archive/center_seeds.csv')
z=sites.query("stage=='full' and window=='Kestrel W2' and arm in ('fp','park','ewa')").groupby(['arm','dc']).gpu_util.mean().unstack()
z.to_csv(OUT/'kestrel_w2_sites.csv')
bid_rows=[]
for s in range(101,106):
    root=BASE/'archive/full/alibaba_2160'/str(s)
    def bids(k):
        return pd.read_parquet(root/k/'bids.parquet').query("status=='valid'").set_index(['job_id','bidder'],verify_integrity=True).sort_index()
    def orders(k):
        return pd.read_parquet(root/k/'jobs.parquet').query('arrival>=0').set_index('job_id').sort_index()
    e,f=bids('ewa'),bids('fp')
    pd.testing.assert_index_equal(e.index,f.index)
    x,y=orders('ewa'),orders('fp')
    pd.testing.assert_frame_equal(x[['executor','start','end','status']],y[['executor','start','end','status']],check_exact=True)
    counts=e.groupby(level=0).size()
    bid_rows.append(dict(seed=s,offers=len(e),price_changed=(e.unit_price!=f.unit_price).sum(),
        won_changed=(e.won!=f.won).sum(),contracts=e.won.sum(),multi=(counts>1).sum(),
        multi_deals=counts.loc[e[e.won].index.get_level_values(0)].gt(1).sum(),n_jobs=len(x)))
k=pd.DataFrame(bid_rows)
k.to_csv(OUT/'alibaba_w2_bids.csv',index=False)
print(k.sum())
