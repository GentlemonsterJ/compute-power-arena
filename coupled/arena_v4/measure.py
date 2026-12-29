"""Read-only evaluator of both the pilot and firm-start scenarios."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t
import argparse
from .run import digest
from .inputs import hardware

def ratio(a,b):
    return a/b if b>0 else np.nan

def read(path,metadata,hours,cfg):
    suf=json.loads((path/'verified.json').read_text())
    if not suf['verified']:raise ValueError(path)
    for k,v in suf['checksums'].items():
        if digest(path/k)!=v:raise ValueError(path/k)
    def table(name):return pd.read_parquet(path/(name+'.parquet'))
    jobs=table('jobs')
    j=jobs[jobs.arrival>=0].sort_values('job_id').reset_index(drop=True)
    a=table('orders').query('time>=0').sort_values('job_id').reset_index(drop=True)
    c=table('centers')
    g=table('grid').query('q>=0')
    f=table('flow')
    b=table('bids')
    j["target"]=pd.to_numeric(j.target)
    for col in ("initial_target","best_cost","fallback_cost"):
        a[col]=pd.to_numeric(a[col])
    if not j.job_id.equals(a.job_id):raise ArithmeticError('order identity mismatch')
    assert np.allclose(f.opening+f.arrivals-f.exported+f.imported-f.settled,f.closing,atol=1e-6)
    assert abs(f.exported.sum()-f.imported.sum())<1e-6
    assert abs(f.arrivals.sum()-(jobs.est*jobs.gpu_count).sum())<1e-6
    assert (f.groupby('dc').closing.last().abs()<1e-6).all()
    assert (a.valid<=a.registered).all() and a.registered.max()<=3
    assert a.valid.sum()==(b.status=='valid').sum()
    assert a.ask.sum()*3==len(b) and b.won.sum()==j.outsourced.sum()
    assert b.loc[b.won,'job_id'].is_unique
    assert (a.published_through<(a.time*4).astype(int)).all()
    interval=g[g.q<hours*4]
    meta=metadata.copy()
    meta.update(arm=suf['arm'],variant=suf['variant'])
    hw=hardware(meta['dataset'],meta['offset'])
    # Report separately the fixed base burden, inherited work and test jobs.
    def power_cost_split(dc):
        r=g['price'+str(dc+1)].to_numpy()
        idle=r.sum()*.25*hw[0][dc]
        def amount(w):
            x=w[(w.executor==dc)&w.start.notna()&(w.end>0)]
            def val(times):
                u=4*np.maximum(0.,times.to_numpy())
                k=u.astype(int)
                return (np.r_[0.,r.cumsum()][k]+(u-k)*r[k])*.25
            return np.sum((val(x.end)-val(x.start))*x.gpu_count)*hw[1][dc]
        return idle,amount(jobs[jobs.arrival<0]),amount(j)
    splits=np.array([power_cost_split(i) for i in range(4)])
    np.testing.assert_allclose(splits.sum(axis=1),c.electricity,rtol=0,atol=1e-6)
    c[['idle_bill','warm_bill','test_increment']]=splits
    for key,value in meta.items():c[key]=value
    c['profit_ex_idle_warm']=c.profit+c.idle_bill+c.warm_bill
    c['owned']=[int((j.owner==i).sum()) for i in range(4)]
    c['out']=[int(((j.owner==i)&j.outsourced).sum()) for i in range(4)]
    c['in']=[int(((j.executor==i)&j.outsourced).sum()) for i in range(4)]
    c['busy_pct']=[interval['busy_h'+str(i+1)].sum()*100/(hours*hw[2][i]) for i in range(4)]
    c['invited']=[int((b.bidder==i).sum()) for i in range(4)]
    c['offered']=[int(((b.bidder==i)&(b.status=='valid')).sum()) for i in range(4)]
    c['bid_wins_pct']=100*c['in']/c.offered.replace(0,np.nan)
    c['dc']+=1
    tr=j.outsourced
    ok=j.status=='on_time';delivered=j.status!='terminated'
    missed=tr&(j.start.isna()|(j.start>j.target+1e-8))
    if meta['protocol']=='firm' and missed.any():raise ArithmeticError('broken start')
    pre=(j.arrival+j.actual<=j.due)
    ref=j.actual*j.gpu_count
    # Disjoint ex-post bounds. A target can be revised for local jobs; for remote it is signed.
    ret=(((j.output_data_size*8000/np.asarray(cfg['network_mbps'])[j.executor])+np.asarray(cfg['rtt_s'])[j.executor]/2)/3600)*tr*(j.output_data_size>0)
    achievable=j.target.fillna(j.arrival)+j.actual+ret<=j.due
    floor=ref[~pre].sum()
    aim=ref[(~ok)&pre&(~achievable)].sum()
    other=ref[(~ok)&pre&achievable].sum()
    np.testing.assert_allclose(floor+aim+other,ref[~ok].sum(),atol=1e-6)
    price=interval[['price1','price2','price3','price4']].to_numpy()
    info=dict(**meta,orders=len(j),eligible=j.transferable.sum(),asks=a.ask.sum(),participants=(a.registered>0).sum(),
       offered=(a.valid>0).sum(),no_partner=(a.ask&(a.registered==0)).sum(),
       multi=(a.valid>=2).sum(),multi_pct=(a.valid>=2).mean()*100,declined=(a.decision=='owner_declined').sum(),
       trades=tr.sum(),multi_trades=(tr&(a.valid>=2)).sum(),on_time_trade=(tr&ok).sum(),
       delivered_trade=(tr&delivered).sum(),expensive=(a.ask&(a.valid>0)&(a.best_cost>=a.fallback_cost)).sum(),
       remote_actual_h=(j.end[tr]-j.start[tr]).sum(),remote_h=(j.est*tr).sum(),
       committed_h=(j.contract*tr).sum(),entry_conflict=missed.sum(),repaired=(j.repairs>0).sum(),
       guard_wait=j.get('protected_wait',pd.Series(dtype=bool)).sum(),revised=(j.revisions>0).sum(),
       timeshift=(a.initial_target>a.time+1e-8).sum(),standby=a.initial_target.isna().sum(),
       never=j.start.isna().sum(),late=(j.status=='late').sum(),terminated=(~delivered).sum(),
       reference_h=ref.sum(),coverage=100*ref[ok].sum()/ref.sum(),on_time_pct=ok.mean()*100,
       zero_wait=100*ref[pre].sum()/ref.sum(),ceiling_loss=100*floor/ref.sum(),target_loss=100*aim/ref.sum(),
       queue_loss=100*other/ref.sum(),util=100*interval[['busy_h1','busy_h2','busy_h3','busy_h4']].to_numpy().sum()/(hours*sum(hw[2])),
       profit=c.profit.mean(),profit_ex_idle_warm=c.profit_ex_idle_warm.mean(),profit_per_h=c.profit.sum()/ref.sum(),
       cost_per_on_time_h=ratio(c.electricity.sum()+c.transfer.sum(),ref[ok].sum()),
       electricity=c.electricity.sum(),customer=c.revenue.sum(),idle=c.idle_bill.sum(),warm=c.warm_bill.sum(),bid_cost=c.auction.sum(),
       payment=c.bought.sum(),transfer=c.transfer.sum(),fines=c.fines.sum(),dc_peak=interval.dc_mw.max(),
       peak=(interval.dc_mw+interval.base_mw).max(),grid_max=interval.max_line_pct.max(),
       backup_mwh=.25*interval.backup_mw.sum(),spread_pct=100*(np.ptp(price,axis=1)>1e-6).mean(),
       mean_spread=np.ptp(price,axis=1).mean(),posted_paid_diff=(a.best_cost-a.fallback_cost).dropna().mean(),
       nprice=len(g),max_meter_error_h=suf['max_meter_error_h'],max_price_error=suf['max_price_error'],
       max_profit_error=suf['max_profit_error'])
    for key in ['profit','coverage','util']:assert np.isfinite(info[key])
    assert info['declined']+info['trades']==info['offered']
    return info,c,j

def main(old,new,out):
    out.mkdir(exist_ok=True,parents=True)
    rows=[];allc=[];probes=[];actions=[]
    for protocol,folder in (('estimated',old),('firm',new)):
        cfg=json.loads((folder/'effective.json').read_text())
        public=pd.read_csv(folder/'probes.csv')
        public['protocol']=protocol
        probes.append(public)
        for ds,offsets in cfg['windows'].items():
            for off in offsets:
                for seed in cfg['seeds']:
                    jobs={}
                    tag=dict(protocol=protocol,dataset=ds,offset=off,seed=seed)
                    for arm in cfg['experiments']:
                        folder0=folder/f'{ds}_{off}'/str(seed)/arm
                        info,c,j=read(folder0,tag,cfg['hours'],cfg)
                        rows.append(info);allc.append(c);jobs[arm]=j
                    for k,y in jobs.items():
                        z=jobs['market']
                        fields=['job_id','arrival','cpu','gpu_count','actual','tier']
                        if k in ('local','standby','blind','cost'):fields+='owner est due hard contract reserve customer delay_penalty_rate termination_penalty transferable input_data_size output_data_size'.split()
                        pd.testing.assert_frame_equal(y[fields],z[fields],check_exact=True)
                        if k=='market':continue
                        actions.append(dict(**tag,arm=k,changed_start=(~np.isclose(y.start,z.start,equal_nan=True,atol=1/3600,rtol=0)).sum(),
                            changed_place=(y.executor!=z.executor).sum(),changed_status=(y.status!=z.status).sum(),
                            ask_changed=(y.asked!=z.asked).sum()))
    paths=pd.DataFrame(rows);ct=pd.concat(allc,ignore_index=True)
    assert len(paths)==320
    def save(x,name):x.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    save(paths,'paths');save(ct,'centers');save(pd.concat(probes),'direct');save(pd.DataFrame(actions),'actions')
    keys=['protocol','dataset','offset','arm']
    mean=paths.drop(columns='seed').groupby(keys).mean(numeric_only=True).reset_index()
    save(mean,'mean')
    save(paths.drop(columns='seed').groupby(keys).std(numeric_only=True).reset_index(),'std')
    save(ct.drop(columns='seed').groupby(keys+['dc']).mean(numeric_only=True).reset_index(),'center_means')
    diffs=[]
    for left,right in [('market','local'),('market','blind'),('market','cost'),('local','standby'),
                       ('clock_history','market'),('id_only','market'),('causal','market'),('firm','estimated')]:
        for off in paths.offset.unique():
            baseline=(paths.protocol=='firm')&(paths.offset==off)
            def find(label):
                if label in ('firm','estimated'):
                    sel=(paths.protocol==label)&(paths.arm=='market')&(paths.offset==off)
                else:sel=baseline&(paths.arm==label)
                return paths[sel].set_index('seed').sort_index()
            for field in ['profit','profit_per_h','coverage','on_time_pct','util','trades','multi','entry_conflict','fines','electricity','customer']:
                delta=find(left)[field]-find(right)[field]
                assert len(delta)==5 and delta.notna().all()
                ci=t.ppf(.975,4)*delta.std()/np.sqrt(5)
                diffs.append(dict(offset=off,left=left,right=right,metric=field,delta=delta.mean(),lo=delta.mean()-ci,hi=delta.mean()+ci,**{str(k):v for k,v in delta.items()}))
    save(pd.DataFrame(diffs),'paired')
    print(mean.query("arm=='market'").sort_values(['protocol','offset'])['protocol offset asks offered multi trades declined entry_conflict on_time_trade coverage on_time_pct util profit'.split()].round(3).to_string(index=False))
    print('PASS',len(paths),'checks,',paths.orders.sum(),'orders,',paths.nprice.sum(),'test+tail quarters, maximum price and profit error',paths.max_price_error.max(),paths.max_profit_error.max())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for x in ('old','new','out'):p.add_argument(x,type=Path)
    main(**vars(p.parse_args()))
