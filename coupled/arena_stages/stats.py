"""Matched estimands. Average the two windows *within* seed for across-window inference."""
from pathlib import Path
import json,sys
import pandas as pd,numpy as np
from scipy.stats import t
from scenarios import ROOT,PROTO
MAIN=['V1_Comparable','V2_B','V3_Full','V4_Open','V5_F','V6_D']
STEPS=['V'+str(i) for i in range(1,7)]
LAND=ROOT/'summary'
def means(a,keys):
    b=a.groupby(keys,dropna=False,observed=True)
    return b.mean(numeric_only=True),b.std(numeric_only=True)
def labels(v):
    main=MAIN[STEPS.index(v)]
    refs=dict(V2_Cold='V1_History',V2_Prior='V2_Cold',V2_Condition='V1_History',
       V3_B='V3_A',V3_C='V3_B',V3_Full='V3_C',V3_Urgent='V3_Full',V3_Flexible='V3_Full',
       V3_SameIncome='V3_Full',V3_Norm='V3_Full',V4_Open='V3_Full',V4_AdmissionOnly='V3_Full',
       V6_C='V6_Coff',V6_B='V6_A',V6_D='V6_Doff',V6_Coff='V6_A',V6_Doff='V6_A',V6_Opf='V6_B',
       V6_OriginalCost='V6_B',V6_OriginalMarkup='V6_B')
    ls=list(json.loads((ROOT/v/'config.json').read_text()))
    prev={'V1':'V1_Comparable','V2':'V1_Comparable','V3':'V2_B','V4':'V4_Open','V5':'V5_A','V6':'V6_D'}[v]
    pairs=[(k,refs[k] if k in refs else ('V5_F' if k.startswith('V5_Rotate') else prev)) for k in ls]
    if v!='V1':pairs.append((main,MAIN[STEPS.index(v)-1]))
    if v=='V6':pairs.extend([('V6_D','V1_Comparable'),('V6_B','V5_F'),('V6_D','V6_B'),('V6_C','V6_B')])
    if v=='V2':pairs.append(('V2_B','V2_A'))
    if v=='V4':pairs.append(('V4_Open','V4_AdmissionOnly'))
    return list(dict.fromkeys((a,b) for a,b in pairs if a!=b))

def pair(a,ls,extra=[]):
    values=a.select_dtypes(include=['number','bool']).columns.difference(['seed','offset','dc']+extra)
    keys=['dataset','offset','seed']+extra
    groups=['dataset','offset']+extra
    frames=[]
    for x,y in ls:
        u=a[a.tag==x].set_index(keys)[values].astype(float).sort_index()
        v=a[a.tag==y].set_index(keys)[values].astype(float).sort_index()
        assert len(u)>0 and u.index.equals(v.index) and u.index.is_unique,(x,y)
        delta=(u-v).reset_index()
        m=delta.drop(columns='offset').groupby(['dataset','seed']+extra).mean(numeric_only=True).reset_index()
        m['offset']=-1
        df=pd.concat([delta,m],ignore_index=True)
        g=df.groupby(groups,dropna=False)
        y1=g[values].mean().stack(future_stack=True).rename('delta')
        sd=g[values].std().stack(future_stack=True).rename('sd')
        n=g[values].count().stack(future_stack=True).rename('pairs')
        z=pd.concat([y1,sd,n],axis=1)
        z.index.names=groups+['metric']
        z=z[z.pairs>0].reset_index()
        e=z.sd*t.ppf(.975,z.pairs-1)/np.sqrt(z.pairs)
        z['low']=z.delta-e;z['high']=z.delta+e
        frames.append(z.assign(arm=x,reference=y))
    return pd.concat(frames,ignore_index=True)
def prepare():
    LAND.mkdir(exist_ok=True)
    a=pd.concat([pd.read_csv(ROOT/v/'runs.csv') for v in STEPS],ignore_index=True)
    c=pd.concat([pd.read_parquet(ROOT/v/'centers.parquet') for v in STEPS],ignore_index=True)
    c['dc']+=1
    assert (a.groupby(['dataset','offset','seed']).reference_h.agg(np.ptp)<1e-6).all()
    assert (a.groupby(['dataset','offset','seed']).jobs.nunique()==1).all()
    assert a.shape[0]==20*a.tag.nunique()
    assert (a.trade_lost_unclassified==0).all()
    log=[]
    for v in STEPS:
        for f in sorted((ROOT/v/'runs').glob('*/*/*/ok.json')):
            jj=json.loads(f.read_text())
            log.append({k:jj[k] for k in ['tag','dataset','offset','seed','inputs','order_hash','owner_hash','contract_hash']})
    z=pd.DataFrame(log)
    assert len(z)==len(a)
    z.to_csv(LAND/'hashes.csv',index=False)
    assert (z.groupby(['dataset','offset','seed']).order_hash.nunique()==1).all()
    for pairs,col in [(['V1_Comparable','V2_A'],'contract_hash'),(['V3_Full','V4_Open','V5_F','V6_D'],'contract_hash'),
                      (MAIN[:4],'owner_hash'),(MAIN[-2:],'owner_hash')]:
        assert (z[z.tag.isin(pairs)].groupby(['dataset','offset','seed'])[col].nunique()==1).all()
    for v in STEPS:
        p=ROOT/v
        alltags=list(json.loads((p/'config.json').read_text()))
        curr=a[a.tag.isin(alltags)]
        # across independent windows within seed, then over seeds
        ag=curr.drop(columns='offset').groupby(['dataset','tag','seed']).mean(numeric_only=True).reset_index()
        for name,g,keys in [('window',curr,['dataset','tag','offset']),('all',ag,['dataset','tag'])]:
            mean,sd=means(g.drop(columns='seed'),keys)
            mean.to_csv(p/(name+'_mean.csv'));sd.to_csv(p/(name+'_sd.csv'))
        for name,keys in [('strata',['stratum','label']),('centers',['dc']),('trade_flows',['owner','executor']),('funnel',['step'])]:
            gr=pd.read_parquet(p/(name+'.parquet'))
            mn,sd=means(gr.drop(columns='seed'),['dataset','tag','offset']+keys)
            mn.to_csv(p/(name+'_mean.csv'));sd.to_csv(p/(name+'_sd.csv'))
        q=pair(a,labels(v))
        q.to_parquet(p/'paired.parquet',index=False)
        q[q.metric.isin('profit life_profit profit_per_ref profit_margin_pct mae ratio zero_work_pct sla_n sla_h unstarted_n sla_penalty utilization ontime_pct ontime_work_pct post_pct trade_call_pct trade_deal_pct trade_deal_n trade_multi_pct trade_competitive_pct dual_roles peak price_delta feeder_pct'.split())].to_csv(p/'paired.csv',index=False)
        pair(c,labels(v),['dc']).to_parquet(p/'paired_center.parquet',index=False)
    agg=pd.concat([pd.read_csv(ROOT/v/'all_mean.csv') for v in STEPS],ignore_index=True)
    agg.to_csv(LAND/'all_variants.csv',index=False)
    a.to_parquet(LAND/'runs.parquet',index=False)
    c.to_parquet(LAND/'centers.parquet',index=False)
    allpair=pd.concat([pd.read_parquet(ROOT/v/'paired.parquet') for v in STEPS],ignore_index=True)
    allpair.to_parquet(LAND/'paired.parquet',index=False)
    summaries=agg[agg.tag.isin(MAIN)].sort_values(['dataset','tag'])
    summaries.to_csv(LAND/'main.csv',index=False)
    allpair[allpair.arm.isin(MAIN)&allpair.reference.isin(MAIN)].to_csv(LAND/'paired_main.csv',index=False)
    # robustness to simple rules relative only to tested strategies
    levels=[]
    for grid,methods in [('original',['V6_B','V6_OriginalCost','V6_OriginalMarkup']),('feeder',['V6_D','V6_Cost','V6_Markup'])]:
        x=a[a.tag.isin(methods)].pivot(index=['dataset','offset','seed'],columns='tag',values='profit')
        for k in methods:
            f=x.max(axis=1);gap=(f-x[k])/f.abs().clip(lower=1e-8)
            levels.append(pd.DataFrame(dict(gap=gap,best=f,profit=x[k],grid=grid,method=k,
              near1=gap<=.01,near5=gap<=.05,near10=gap<=.10)).reset_index())
    pd.concat(levels).to_csv(LAND/'near.csv',index=False)
    print(len(a),'paired simulation runs',len(allpair),'paired statistic rows')
def diagnosis():
    z=ROOT/'Diagnostic'
    a=pd.read_csv(z/'runs.csv')
    a.tag=a.tag.str.replace('Diagnostic_','',regex=False).str.replace('_(kestrel|alibaba)$','',regex=True)
    # No finite physical capacity in the mechanism-only unlimited cases.
    isinf=a.tag.isin(['Zero','Unlimited'])
    a.loc[~isinf,'demand_vs_capacity_pct']=a.loc[~isinf,'utilization']
    a.loc[isinf,['utilization','active_utilization','profit_per_card','fleet_cards']]=np.nan
    chosen=['jobs','sla_n','sla_h','sla_penalty','unstarted_n','utilization','demand_vs_capacity_pct','profit','life_profit','ontime_pct','ontime_work_pct','trade_call_pct','trade_deal_n','post_pct','unit_delivery_cost','zero_work_pct','zero_late_fines','unstarted_fines']
    for name,g in [('original',a[a.offset==0]),('test',a[a.offset>0])]:
        g=g[['dataset','tag','offset','seed']+chosen].copy()
        g.to_csv(z/f'{name}_raw.csv',index=False)
        m=g.drop(columns='offset').groupby(['dataset','tag','seed']).mean().reset_index()
        for n,tab,by in [('window',g,['dataset','tag','offset']),('seed',m,['dataset','tag'])]:
            mn,sd=means(tab.drop(columns='seed'),by)
            mn.to_csv(z/f'{name}_{n}_mean.csv');sd.to_csv(z/f'{name}_{n}_sd.csv')
        pairs=[(k,'Reference') for k in g.tag.unique() if k!='Reference']+[('Perfect','Local'),('EDF','Local')]
        if name=='test':pairs.extend([('History','Cold'),('Prior','Cold')])
        b=pair(g,pairs)
        b.to_csv(z/f'{name}_paired.csv',index=False)
    original=pd.read_csv(ROOT/'V1/original.csv')
    ref=a[(a.offset==0)&(a.tag=='Reference')].merge(original,on=['dataset','seed'])
    assert len(ref)==10 and np.allclose(ref.profit_x,ref.profit_y)
    match=[]
    for d,hr in [('alibaba',336),('kestrel',168)]:
        for seed in PROTO['seeds']:
            for off in [0]+PROTO['offsets'][d]:
                left=ROOT/'Diagnostic/runs'/('Diagnostic_Reference'+('_'+d if not off else ''))/f'{d}_{off}'/str(seed)
                right=ROOT/'V1/runs/V1_Comparable'/f'{d}_{off}'/str(seed) if off else ROOT.parent/'arena_v1/outputs/runs'/f'{d}_{hr}h'/str(seed)/'adaptive'
                j,b=[pd.read_parquet(i/'jobs.parquet') for i in (left,right)]
                cols=['owner','executor','arrival','actual','est','start','worked_h','customer','fine','service']
                assert (j.job_id==b.job_id).all()
                assert np.allclose(j[cols],b[cols],atol=1.e-8,rtol=0,equal_nan=True),(d,off,seed)
                match.append(dict(dataset=d,offset=off,seed=seed,n=len(j),order_replay_match=True))
    pd.DataFrame(match).to_csv(z/'replay_check.csv',index=False)
if __name__=='__main__':
    if 'd' not in sys.argv:prepare()
    if 'p' not in sys.argv:diagnosis()
