"""Causal, delayed-report V2 runtime estimates and offline checks. No model fitting.

Run from coupled/arena_stages. Only forecast columns (never truth or a later report
date) are exported into the replay adapter. All computations use integer seconds for
ordering, including the strict publication boundary.
"""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'V2'
CFG = json.loads((OUT/'pred_config.json').read_text())
Q = np.array(CFG['quantiles'])
MODELS = dict(hist='global_cap', med='global', p95='global', nocap='global',
              condcap='conditional_cap', cond='conditional', cond50='conditional',
              knn='nearest', knn85='nearest', knnmean='nearest', prior='global_prior',
              cold='reset', coldprior='reset_prior', coldcond='reset_cond')
BASE_FIELDS = ['job_id','arrival','est','q50','q85','q95','cold','prior','hist','cond','nocap',
               'med','p95','knn','condcap','coldprior','c50','c85','c95','cond50','knn85','knnmean','coldcond']
NAMES = {'kestrel':'Kestrel', 'alibaba':'Alibaba'}

def read_data(ds):
    data = ROOT.parent.parent/'data/raw'
    config = json.loads((ROOT.parent/'configs/model.json').read_text())
    if ds=='kestrel':
        source=data/'01_Kestrel_GPU_202501.csv'
        raw=pd.read_csv(source, usecols=['sample_no','submit_utc','partition','gpu_req','nodes_req','req_limit_s',
                                         'runtime_s','processors_req','qos'])
        x=raw[(raw.partition=='gpu-h100') & (raw.gpu_req==1) & (raw.nodes_req==1)].copy()
        t=pd.to_datetime(x.submit_utc, utc=True).astype('int64')//10**9
        b=pd.DataFrame(dict(job_id=x.sample_no, t=t-t.min()+config[ds]['offset_s'],cpu=x.processors_req,
                             grp=x.qos,req=x.req_limit_s,y=x.runtime_s))
    else:
        source=data/'job_info_df.csv'
        raw=pd.read_csv(source)
        x=raw[(raw.job_type=='Spot')&(raw.gpu_model=='A100-SXM4-80GB')&(raw.gpu_request==1)&(raw.worker_num==1)].copy()
        b=pd.DataFrame(dict(job_id=x.job_name,t=x.submit_time-x.submit_time.min()+config[ds]['offset_s'],
                            cpu=x.cpu_request,grp=x.organization,req=np.inf,y=x.duration))
    b=b.sort_values(['t','job_id'],kind='stable').reset_index(drop=True)
    assert not b.isna().any().any() and b.job_id.is_unique and b.y.min()>0 and b.req.min()>0
    assert np.all(b.t%1==0) and np.all(b.y%1==0) and b.cpu.min()>=0
    b['job_id']=b.job_id.astype(str)
    for k in ['t','y']: b[k]=b[k].astype('int64')
    old=pd.read_parquet(ROOT.parent/'inputs'/f'{ds}_101.parquet',columns=['job_id','actual_runtime','forecast','arrival_time'])
    assert np.array_equal(b.job_id,old.job_id.astype(str)) and np.array_equal(b.y,old.actual_runtime)
    assert np.array_equal(b.t,old.arrival_time+config[ds]['offset_s'])
    b['v1']=old.forecast
    info=dict(raw_filename=source.name,raw_count=len(raw),raw_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              selected=len(b),cpu_levels=b.cpu.nunique(),cpu_min=float(b.cpu.min()),cpu_max=float(b.cpu.max()),
              group_levels=b.grp.nunique(),request_levels=b.req.nunique() if ds=='kestrel' else None,
              observed_over_limit=int((b.y>b.req).sum()) if ds=='kestrel' else None,
              qos_counts=b.grp.value_counts().to_dict() if ds=='kestrel' else None)
    return b,info

def quant(values):
    ids=((len(values)-1)*Q).astype(int)
    return np.partition(values,ids)[ids].astype(float)

def rolling_predict(x,ds,resets=None):
    """The replay emits reports containing outcomes strictly before each query.
    np.searchsorted finds exactly the prefix of published outcomes. Within a tie
    sort on runtime, as in the V1 report heap. IDs do not enter the metric.
    """
    t=x.t.to_numpy()
    y=x.y.to_numpy()
    req=x.req.to_numpy()
    grp=x.grp.to_numpy()
    cpu=np.log2(1+x.cpu.to_numpy())
    bucket=np.searchsorted(CFG['cpu_bins'],x.cpu.to_numpy())
    hour=t%86400/3600
    reqlog=np.log2(req) if ds=='kestrel' else np.zeros(len(t))
    published=t+y+CFG['report_delay_s']
    order=np.lexsort((y,published))
    cut=np.searchsorted(published[order],t,side='left')
    global_q=np.empty((len(t),3))
    prior_q=global_q.copy()
    conditional=global_q.copy()
    knear=global_q.copy()
    reset=global_q.copy()
    reset_prior=global_q.copy()
    reset_cond=global_q.copy()
    kmean=np.empty(len(t))
    sizes=np.empty((len(t),3),dtype=int)
    cap=CFG['cap_h']*3600
    fallback=CFG['cold_fallback_h']*3600
    minimum=CFG['min_global']
    nmin=CFG['min_cond']
    w=CFG['distance_weights']
    reset_hours=CFG[ds]['evaluation_offsets'] if resets is None else resets
    edges=[(s*3600,(s+CFG['hours'])*3600) for s in reset_hours]
    # No outcome-dependent constants. Explicit synthetic zero-record sensitivity.
    a_prior=-np.log1p(-Q)/np.log(2)*CFG['spot_prior_median_h']*3600
    def grouped(i,h,q):
        if len(h)<nmin:return q,0
        g=grp[h]==grp[i]
        c=bucket[h]==bucket[i]
        if ds=='kestrel':
            bound=req[h]==req[i]
            masks=(g & c & bound, g & bound, bound)
        else:
            slot=hour[h]//6==hour[i]//6
            masks=(g & c & slot, g & c, g, c)
        for mask in masks:
            if mask.sum()>=nmin:return quant(y[h[mask]]),int(mask.sum())
        return q,0
    for i,n in enumerate(cut):
        h=order[max(0,n-CFG['history_size']):n]
        maximum=req[i]
        prior=Q*maximum if ds=='kestrel' else a_prior
        plain=quant(y[h]) if len(h)>=minimum else np.full(3,fallback)
        global_q[i]=np.minimum(plain,maximum)
        prior_q[i]=np.minimum(prior if len(h)<minimum else plain,maximum)
        same,count=grouped(i,h,prior_q[i])
        conditional[i]=np.minimum(same,maximum)
        if len(h)>=minimum:
            delta=abs(hour[h]-hour[i])
            distance=(w['cpu_log2']*abs(cpu[h]-cpu[i])+w['group_mismatch']*(grp[h]!=grp[i])
                     +w['request_log2']*abs(reqlog[h]-reqlog[i])+w['cyclic_hour']*np.minimum(delta,24-delta)/12)
            # More recent publication preferred if distances are identical.
            ids=h[::-1][np.argsort(distance[::-1],kind='stable')[:CFG['knn_size']]]
            knear[i]=np.minimum(quant(y[ids]),maximum)
            kmean[i]=min(np.mean(y[ids]),maximum)
        else:
            knear[i]=prior_q[i]
            kmean[i]=np.mean(prior_q[i])
        hr=h
        for start,end in edges:
            if start<=t[i]<end:
                # Include only reports from orders arriving since the reset, not
                # retroactive reports from before the current simulation window.
                hr=h[t[h]>=start]
                break
        sizes[i]=[len(h),count,len(hr)]
        if len(hr)==len(h):
            reset[i]=global_q[i]
            reset_prior[i]=prior_q[i]
            reset_cond[i]=conditional[i]
        else:
            rolling=quant(y[hr]) if len(hr)>=minimum else np.full(3,fallback)
            reset[i]=np.minimum(rolling,maximum)
            reset_prior[i]=np.minimum(prior if len(hr)<minimum else rolling,maximum)
            reset_cond[i]=np.minimum(grouped(i,hr,reset_prior[i])[0],maximum)
    families={'global':global_q,'global_cap':global_q.clip(max=cap),'conditional':conditional,
              'conditional_cap':conditional.clip(max=cap),'nearest':knear,'global_prior':prior_q.clip(max=cap),
              'reset':reset.clip(max=cap),'reset_prior':reset_prior.clip(max=cap),'reset_cond':reset_cond}
    pred=pd.DataFrame(dict(job_id=x.job_id.astype(str),arrival=t/3600,
            hist=families['global_cap'][:,1]/3600,med=global_q[:,0]/3600,p95=global_q[:,2]/3600,
            nocap=global_q[:,1]/3600,cond=conditional[:,1]/3600,cond50=conditional[:,0]/3600,
            condcap=families['conditional_cap'][:,1]/3600,knn=knear[:,0]/3600,
            knn85=knear[:,1]/3600,knnmean=kmean/3600,cold=families['reset'][:,1]/3600,
            coldprior=families['reset_prior'][:,1]/3600,coldcond=families['reset_cond'][:,1]/3600,
            prior=families['global_prior'][:,1]/3600))
    for idx,q in enumerate((50,85,95)):
        pred[f'q{q}']=conditional[:,idx]/3600
        pred[f'c{q}']=conditional[:,idx]/3600
    for k,v in families.items():
        for i,q in enumerate((50,85,95)):pred[f'{k}_{q}']=v[:,i]/3600
    pred[['reports','similar_reports','reports_since_reset']]=sizes
    assert np.all(pred[list(MODELS)].to_numpy()>0)
    assert np.all(pred[list(MODELS)].to_numpy()<=req[:,None]/3600+1e-8)
    return pred

def evaluate(pred,actual,method,mask):
    y=actual[mask]
    a=pred[method].to_numpy()[mask]
    family=MODELS[method]
    q=pred[[f'{family}_{k}' for k in (50,85,95)]].to_numpy()[mask]
    err=a-y
    def mean(x):return x.mean() if len(x) else np.nan
    def rate(x):return 100*mean(x)
    def ratio(x):return x.sum()/y.sum() if len(y) else np.nan
    g=err>1e-9
    u=err< -1e-9
    return dict(method=method,quantile_source=family,n=len(a),actual_h=y.sum(),estimated_h=a.sum(),
                mae_h=mean(abs(err)),rmse_h=np.sqrt(mean(err*err)),
                median_ae_h=np.median(abs(err)) if len(y) else np.nan,
                p50_cov_pct=rate(y<=q[:,0]+1e-9),p85_cov_pct=rate(y<=q[:,1]+1e-9),
                p95_cov_pct=rate(y<=q[:,2]+1e-9),point_cov_pct=rate(~u),
                mean_over_h=mean(err[g]),mean_under_h=mean(-err[u]),
                work_ratio=ratio(a),under_reserved_pct=rate(u),over_reserved_pct=rate(g),
                shortage_ref_pct=100*ratio(-err[u]),surplus_ref_pct=100*ratio(err[g]),
                weighted_mae_h=ratio(abs(err)*y),weighted_under_pct=100*ratio(y[u]),
                weighted_over_pct=100*ratio(y[g]))

def validation(ds,x,p):
    t=x.t.to_numpy()
    y=x.y.to_numpy()/3600
    left,right=CFG[ds]['validation']
    cutoff=CFG[ds]['freeze']*3600
    assert cutoff<=(min(CFG[ds]['evaluation_offsets'])-CFG['warm_hours'])*3600
    visible=t+x.y.to_numpy()+CFG['report_delay_s']<cutoff
    rows=[]
    s=CFG['score_weights']
    for k in CFG['candidate_point']:
        for fold,(lo,hi) in enumerate([(left,(left+right)/2),((left+right)/2,right)]):
            group=(t>=lo*3600)&(t<hi*3600)
            selected=group&visible
            z=evaluate(p,y,k,selected)
            assert z['n']>0
            mean=y[selected].mean()
            gap=np.abs([z[f'p{q}_cov_pct']/100-q/100 for q in (50,85,95)]).mean()
            v=(s['relative_mae']*z['mae_h']/mean+s['relative_rmse']*z['rmse_h']/mean+
               s['abs_log_work_ratio']*abs(np.log(z['work_ratio']))+s['mean_abs_calibration_gap']*gap)
            rows.append(dict(dataset=ds,fold=fold+1,left_h=lo,right_h=hi,cutoff_h=cutoff/3600,
                             excluded_unpublished=int((group&~visible).sum()),loss=v,**z))
    scores=pd.DataFrame(rows)
    group=scores.groupby('method',sort=False).loss
    by=group.mean()+s['fold_sd']*group.std(ddof=0)
    scores['score']=scores.method.map(by)
    scores['selected']=scores.method==by.idxmin()
    return by.idxmin(),scores

def smoke():
    """Synthetic traces before any real-data computation."""
    for ds in NAMES:
        t=np.array([0]*32+[30*3600,30*3600+1,48*3600,56*3600,80*3600])
        n=len(t)
        b=pd.DataFrame(dict(job_id=list(map(str,range(n))),t=t,grp=np.ones(n),cpu=np.ones(n),
                             req=100*3600 if ds=='kestrel' else np.inf,y=np.full(n,6*3600)))
        a=rolling_predict(b,ds,[48])
        assert a["hist"][32]==1 and a["hist"][33]==6 and a["hist"][34]==6 and a.cold[34]==1
        assert a.cond[34]==6 and a.knn[34]==6 and a.reports[32]==0 and a.reports[33]==32
        b.loc[33:,'y']=500000
        pd.testing.assert_frame_equal(rolling_predict(b,ds,[48]).iloc[:34],a.iloc[:34])
        pd.testing.assert_frame_equal(rolling_predict(b.iloc[:34],ds,[48]),a.iloc[:34])
        b.y=30*3600
        b.loc[36,'req']=27*3600
        c=rolling_predict(b,ds,[])
        assert c.nocap[35]==30 and c["hist"][35]==24 and c.nocap[36]==27
        # Change only covariates of future requests.
        b.loc[34:,'grp']=42
        pd.testing.assert_frame_equal(rolling_predict(b,ds,[]).iloc[:34],c.iloc[:34])
    print('smoke passed (delayed publication, reset, prefix invariance, no current truth, caps)',flush=True)

def run():
    metrics=[]; cold=[]; val=[]; info={}
    for ds in NAMES:
        print('loading',ds,flush=True)
        start=time.monotonic()
        x,raw=read_data(ds)
        p=rolling_predict(x,ds)
        np.testing.assert_array_equal(p['hist'],x.v1/3600)
        selected,scores=validation(ds,x,p)
        val.append(scores)
        cfg=CFG[ds]
        p['est']=np.where(p.arrival<cfg['freeze'],p['hist'],p[selected])
        t=p.arrival.to_numpy()
        y=x.y.to_numpy()/3600
        info[ds]=dict(**raw,chosen=selected,freeze_h=cfg['freeze'],
                      v1_exact_match=int((p['hist']==x.v1/3600).sum()))
        for s in cfg['evaluation_offsets']:
            assert np.array_equal(p.loc[(t>=s)&(t<s+24),'reports_since_reset'],np.zeros(((t>=s)&(t<s+24)).sum()))
        p[BASE_FIELDS].to_parquet(OUT/f'pred_{ds}.parquet',index=False)
        p.to_parquet(OUT/f'families_{ds}.parquet',index=False)
        print(ds,selected,len(x),'elapsed',round(time.monotonic()-start,2),flush=True)
        windows=[('original',0,cfg['original_hours'])]+[(f'W{i+1}',s,CFG['hours']) for i,s in enumerate(cfg['evaluation_offsets'])]
        cuts=np.searchsorted(CFG['real_duration_bins_h'],y,side='left')
        bins=['le1','1to6','6to24','24to72','gt72']
        for tag,s,length in windows:
            use=(t>=s)&(t<s+length)
            for k in MODELS:
                for b,bname in enumerate(['all']+bins):
                    m=use if not b else (use & (cuts==b-1))
                    metrics.append(dict(dataset=ds,window=tag,offset=s,interval_h=length,real_bin=bname,
                                        **evaluate(p,y,k,m)))
                for n in CFG['cold_eval_h']:
                    for anchor,first in [('window',s),('first_order',t[use].min())]:
                        # Censor to selected arrival window to avoid accidental cross-window counts.
                        m=use&(t<first+n)
                        cold.append(dict(dataset=ds,window=tag,offset=s,origin=anchor,first_h=first,interval_h=n,
                                         end_h=min(s+length,first+n),**evaluate(p,y,k,m)))
    (OUT/'pred_selection.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    pd.concat(val,ignore_index=True).to_csv(OUT/'pred_validation.csv',index=False)
    pd.DataFrame(metrics).to_csv(OUT/'pred_metrics.csv',index=False)
    pd.DataFrame(cold).to_csv(OUT/'pred_cold.csv',index=False)

if __name__=='__main__':
    smoke()
    if '--smoke' not in sys.argv: run()
