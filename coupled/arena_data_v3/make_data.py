"""Build separate synthetic traces. No simulator calls, order acceptance or profit data here."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
from predict import read_data, rolling_predict, CFG
from calibrate import candidates
from stream import MODEL

ROOT=Path(__file__).resolve().parent
C=json.loads((ROOT/'config.json').read_text())
DATA=ROOT/'data'
def select(t,c):
    return (t>=c['min']) & ((t<=c['max']) if c['max'] is not None else True)
def blocks(ds):
    end=MODEL[ds]['days']*24
    cuts=sorted({0,end,*C['windows'][ds],*(v+C['h'] for v in C['windows'][ds])})
    for a,b in zip(cuts,cuts[1:]):
        while a<b:
            nxt=min(a+C['h'],b)
            yield a,nxt
            a=nxt
def spread(original_s,ds,seed):
    # One arrival in each equal stratum, randomize IDs before trimming.
    # No knowledge of runtime, price, ownership or future load is needed by operating agents.
    result=np.full(len(original_s),-1,dtype=np.int64)
    for a,b in blocks(ds):
        ix=np.flatnonzero((original_s>=a*3600)&(original_s<b*3600))
        if not len(ix):continue
        rng=np.random.default_rng([C['demand_stream'],seed,int(ds=='alibaba'),a])
        times=a*3600+np.floor((np.arange(len(ix))+rng.random(len(ix)))*((b-a)*3600/len(ix))).astype(np.int64)
        result[rng.permutation(ix)]=times
    assert min(result)>=0
    return result
def snapshot(x,ds,off):
    # Only published reports and submission features. No test truth in the query rows.
    now=off*3600
    prev=x.loc[x.t<now].copy()
    published=prev.t+prev.y+CFG['report_delay_s']
    history=prev.loc[published<now].copy()
    mask=(x.t>=now)&(x.t<now+C['h']*3600)
    query=x.loc[mask,['job_id','cpu','grp','req']].assign(t=now,y=1)
    batch=pd.concat([history,query],ignore_index=True)
    pred=rolling_predict(batch,ds,resets=[]).iloc[-len(query):].copy()
    assert pred.reports.eq(min(len(history),CFG['history_size'])).all()
    pts,res=candidates(pred)
    method=json.loads((ROOT.parent/'arena_v2/calibration/selection.json').read_text())[ds]['selected']
    est=pts[method['est']]
    out=pred[['job_id','q50','q85','reports']].copy()
    out['est']=est
    out['reserve']=np.maximum(est,res[method['reserve']])
    out['offset']=off
    assert set(out.job_id)==set(query.job_id)
    return out.reset_index(drop=True)
def summarize(part,ds,off):
    rows=[]
    for label,lo,hi in [('all',0,None),('no_short',300,None),('no_long',0,86400),('5m-24h',300,86400),('15m-24h',900,86400),('5m-48h',300,172800),('5m-12h',300,43200),('15m-6h',900,21600)]:
        keep=select(part.duration_s,{'min':lo,'max':hi})
        y=part[keep]
        rows.append(dict(dataset=ds,offset=off,scope=label,kept_jobs=len(y),kept_hours=y.duration_s.sum()/3600,
            retained_jobs_pct=100*len(y)/len(part),retained_work_pct=100*y.duration_s.sum()/part.duration_s.sum(),
            short_excluded=(part.duration_s<lo).sum(),long_excluded=0 if hi is None else (part.duration_s>hi).sum(),
            peak_original=y.groupby(y.original_s//3600).size().max(),peak_uniform=y.groupby(y.uniform_s//3600).size().max()))
    return rows
def generate():
    DATA.mkdir(exist_ok=True)
    summary=[];sources={}
    for ds,offs in C['windows'].items():
        source=ROOT.parent.parent/'data/raw'/('job_info_df.csv' if ds=='alibaba' else '01_Kestrel_GPU_202501.csv')
        compact=DATA/(ds+'_source.parquet')
        if source.exists():
            x,info=read_data(ds);sources[ds]=info
            x=x[['job_id','t','cpu','grp','req','y']]
            x.to_parquet(compact,index=False)
        else:
            x=pd.read_parquet(compact)
            sources[ds]=json.loads((DATA/'sources.json').read_text())[ds]
        assert len(x)=={'kestrel':9868,'alibaba':14514}[ds] and x.job_id.is_unique
        f=pd.DataFrame(dict(job_id=x.job_id,original_s=x.t,duration_s=x.y,cpu_count=x.cpu,gpu_count=1,
            gpu_type='H100' if ds=='kestrel' else 'A100-SXM4-80GB',declared_limit_s=x.req.replace(np.inf,np.nan)))
        for seed in C['seeds']:
            f['uniform_s_'+str(seed)]=spread(f.original_s.to_numpy(),ds,seed)
        f['uniform_s']=f.uniform_s_101
        f['keep_5m_24h']=f.duration_s.between(300,86400)
        f['exclusion']=np.select([f.duration_s<300,f.duration_s>86400],['under_5m','over_24h'],default='kept')
        f.to_parquet(DATA/(ds+'_full.parquet'),index=False)
        f.to_csv(DATA/(ds+'_audit.csv'),index=False)
        cols=['job_id','original_s','uniform_s','gpu_type','gpu_count','cpu_count','declared_limit_s','duration_s']
        for name,sub in [('uniform_all',f),('uniform_5m_24h',f[f.keep_5m_24h])]:
            a=sub[cols].rename(columns={'uniform_s':'arrival_s','duration_s':'reference_runtime_s'}).sort_values(['arrival_s','job_id'])
            a.to_csv(DATA/(ds+'_'+name+'.csv'),index=False)
            a.to_parquet(DATA/(ds+'_'+name+'.parquet'),index=False)
        summary+=summarize(f,ds,'full')
        xx=[]
        for off in offs:
            sel=f.original_s.between(off*3600,(off+C['h'])*3600-1)
            summary+=summarize(f.loc[sel],ds,off)
            z=snapshot(x,ds,off);xx.append(z)
            print(ds,off,len(z),z.reports.min(),z[['est','reserve','q50','q85']].mean().round(3).to_dict(),flush=True)
        pd.concat(xx).to_parquet(DATA/(ds+'_snapshot.parquet'),index=False)
    pd.DataFrame(summary).to_csv(DATA/'retention.csv',index=False)
    (DATA/'sources.json').write_text(json.dumps(sources,indent=2))
if __name__=='__main__':generate()

