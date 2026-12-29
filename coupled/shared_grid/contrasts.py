from inputs_sg import CFG,R,pd,np
from sim import path
from scipy.stats import t
from itertools import product
METRICS='profit cost coverage peak plan_over dc_peak electricity traded pre_mwh price_mae binding_pct utilization sla actual_over convergence'.split()
def compute(hold):
    label='holdout' if hold else 'main'
    a=pd.read_csv(R/(label+'.csv'))
    effects=[];changes=[];raw=[]
    for ds in CFG['datasets']:
        re={}
        def read(tier,m,seed):
            key=(tier,m,seed)
            if key not in re:
                p=path(ds,tier,seed,m,hold)
                j=pd.read_parquet(p/'jobs.parquet',columns=['id','executor','start'],use_threads=False)
                with np.load(p/'hourly.npz') as z:
                    re[key]=(j,z['actual'],z['actual_rate'],z['delay'],z['w'],z['offer'],z['confirmed'])
            return re[key]
        for tier in ['original',*CFG['capacity_quantiles']]:
            comp={'trade':[(tier,'S4',1),(tier,'S3',-1)],
                  'feedback':[(tier,'S4',1),(tier,'S2',-1)],
                  'interaction':[(tier,'S4',1),(tier,'S3',-1),(tier,'S2',-1),(tier,'S1',1)],
                  'ND-S3':[(tier,'ND',1),(tier,'S3',-1)]}
            if tier!='original':
                comp.update({m+'-original':[(tier,m,1),('original',m,-1)] for m in CFG['methods']})
            for name,terms in comp.items():
                key=dict(dataset=ds,tier=tier,contrast=name)
                points=sum(v*a[(a.dataset==ds)&(a.tier==tr)&(a.method==m)].set_index('seed')[METRICS] for tr,m,v in terms)
                assert len(points)==len(CFG['seeds']) and points.notna().all().all()
                for metric,y in points.items():
                    mu=y.mean();sd=y.std()
                    half=t.ppf(.975,len(y)-1)*sd/len(y)**.5
                    effects.append(dict(**key,metric=metric,mean=mu,sd=sd,low=mu-half,high=mu+half))
                raw.extend([dict(**key,seed=seed,**row) for seed,row in points.to_dict('index').items()])
                if len(terms)>2:continue
                for seed in CFG['seeds']:
                    (j,x,p,d,w,o,c),(l,y,q,e,b,r,h)=[read(tr,m,seed) for tr,m,v in terms]
                    assert np.array_equal(j.id,l.id)
                    changes.append(dict(**key,seed=seed,location_pct=100*(j.executor!=l.executor).mean(),
                        time_pct=100*(~np.isclose(j.start,l.start,atol=1e-8,rtol=0,equal_nan=True)).mean(),
                        power_mae=abs(x-y).mean(),price_mae=abs(p-q).mean(),delay_l1=abs(d-e).sum(),
                        bid_mae=abs(o-r).mean(),trade_l1=abs(w-b).sum()*.5,rights_mae=abs(c-h).mean()))
    for k,v in [('effects',effects),('actions',changes),('paired_raw',raw)]:
        pd.DataFrame(v).to_csv(R/(('holdout_' if hold else '')+k+'.csv'),index=False)
if __name__=='__main__':compute(False);compute(True)
