"""V2.1 time-blocked point and reservation calibration from previously published predictions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'arena_stages/V2'
C=json.loads((OLD/'pred_config.json').read_text())
MODEL=json.loads((ROOT.parent/'configs/model.json').read_text())
OUT=ROOT/'calibration'
SIZES={'kestrel':9868,'alibaba':14514}
FIELDS=['job_id','arrival','est','reserve']
def load(ds):
    p=pd.read_parquet(OLD/f'pred_{ds}.parquet')
    j=pd.read_parquet(ROOT.parent/f'inputs/{ds}_101.parquet',columns=['job_id','arrival_time','actual_runtime'])
    p.job_id=p.job_id.astype(str)
    assert p.job_id.is_unique and len(p)==SIZES[ds] and np.array_equal(p.job_id,j.job_id.astype(str))
    assert np.allclose(p.arrival*3600,j.arrival_time+MODEL[ds]['offset_s'],rtol=0,atol=1e-6)
    return p,j.actual_runtime.to_numpy()/3600

def candidates(p):
    points={k:p[k].to_numpy() for k in ['hist','med','knn','knnmean','cond50','cond']}
    points['median3']=np.median([points[k] for k in ['med','knn','cond50']],axis=0)
    reserves={}
    for name,lo,hi in [('conditional','q50','q85'),('nearest','knn','knn85'),('global','med','nocap')]:
        for q in (70,75,85):
            reserves[f'{name}_{q}']=p[lo].to_numpy()+((q-50)/35)*(p[hi].to_numpy()-p[lo].to_numpy())
    return points,reserves

def select(ds,p,y):
    conf=C[ds]
    start,end=conf['validation']
    freeze=conf['freeze']
    t=np.rint(p.arrival.to_numpy()*3600)
    visible=t+np.rint(y*3600)+C['report_delay_s']<freeze*3600
    result=[]
    def best(role,choices,tau):
        scores={}
        for name,values in choices.items():
            losses=[]
            details=[]
            for a,b in [(start,(start+end)/2),((start+end)/2,end)]:
                m=(t>=a*3600)&(t<b*3600)&visible
                err=y[m]-values[m]
                score=np.maximum(tau*err,(tau-1)*err).mean()/y[m].mean()
                losses.append(score)
                details.append(dict(dataset=ds,role=role,name=name,tau=tau,start=a,stop=b,n=int(m.sum()),
                                    coverage=(err<=0).mean(),scaled_pinball=score))
            scores[name]=np.mean(losses)+0.25*np.std(losses)
            result.extend(dict(row,score=scores[name]) for row in details)
        chosen=min(scores,key=scores.get)
        return chosen,choices[chosen]
    points,res=candidates(p)
    pn,e=best('est',points,.50)
    rn,r=best('reserve',{name:np.maximum(val,e) for name,val in res.items()},.75)
    selected={'est':pn,'reserve':rn}
    result=pd.DataFrame(result)
    result['selected']=result.name==result.role.map(selected)
    active=t>=3600*freeze
    out=p[['job_id','arrival']].copy()
    out['est']=np.where(active,e,p.est)
    out['reserve']=np.where(active,r,np.maximum(p.est,p.q85))
    assert out.columns.tolist()==FIELDS and np.isfinite(out[['est','reserve']]).all().all()
    assert (out.est>0).all() and (out.reserve>=out.est).all()
    return out,selected,result

def report(ds,p,y,out):
    scores=[]
    for offset in C[ds]['evaluation_offsets']:
        for hours in [48,168]:
            m=(p.arrival>=offset)&(p.arrival<offset+hours)
            for method,e,r in [('base',p.est,np.maximum(p.est,p.q85)),('calibrated',out.est,out.reserve)]:
                err=e[m].to_numpy()-y[m]
                diff=r[m].to_numpy()-y[m]
                scores.append(dict(dataset=ds,offset=offset,hours=hours,method=method,n=int(m.sum()),
                   actual_h=y[m].sum(),est_h=e[m].sum(),ratio=e[m].sum()/y[m].sum(),mae=abs(err).mean(),
                   rmse=np.mean(err**2)**.5,median_absolute_error=np.median(abs(err)),reserve_h=r[m].sum(),
                   under_pct=100*np.mean(diff<0),under_h=np.maximum(0,-diff).sum(),over_h=np.maximum(0,diff).sum()))
    return scores

def tail_burden(ds,p,y,out):
    groups=np.searchsorted(np.asarray([1,6,24,72]),y,side='left')
    rows=[]
    for offset in C[ds]['evaluation_offsets']:
        for hours in (48,168):
            mask=(p.arrival>=offset)&(p.arrival<offset+hours)
            for g,label in enumerate(['(0,1]','(1,6]','(6,24]','(24,72]','(72,inf)']):
                take=mask&(groups==g)
                rows.append(dict(dataset=ds,offset=offset,hours=hours,actual_bin=label,
                    n=int(take.sum()),n_pct=100*take.sum()/mask.sum(),
                    reference_pct=100*y[take].sum()/y[mask].sum(),actual_h=y[take].sum(),
                    prev_h=p.est[take].sum(),new_h=out.est[take].sum(),reserve_h=out.reserve[take].sum(),
                    shortfall_h=np.maximum(0,y[take]-out.reserve[take].to_numpy()).sum()))
    return rows

def main():
    OUT.mkdir(exist_ok=True)
    res=[];audit=[];meta={};tails=[]
    for ds in SIZES:
        p,y=load(ds)
        out,selected,vals=select(ds,p,y)
        print(ds,selected,flush=True)
        out.to_parquet(OUT/f'{ds}.parquet',index=False)
        meta[ds]=dict(selected=selected,source_sha256=hashlib.sha256((OLD/f'pred_{ds}.parquet').read_bytes()).hexdigest(),**C[ds])
        audit.extend(report(ds,p,y,out));res.append(vals)
        tails.extend(tail_burden(ds,p,y,out))
    pd.DataFrame(tails).to_csv(OUT/'tail.csv',index=False)
    pd.concat(res).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'evaluation.csv',index=False)
    (OUT/'selection.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
