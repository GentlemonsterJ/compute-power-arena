"""Summary over matched D scenarios. One observation per seed after layout averaging."""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from .runner import ARCH,HERE,HOM,W,digest

KEY=['window','seed','layout','arm']
WIN=['Kestrel W1','Kestrel W2','Alibaba W1','Alibaba W2']
def receipt(root,rec):
    off={w:k for k,w in W.items()}[rec.window]
    loc=root/rec.layout/(rec.window.split()[0].lower()+'_'+str(off))/str(rec.seed)/rec.arm
    v=json.loads((loc/'verified.json').read_text())
    assert v['verified'] and v['public_lottery_checked'] and v['verified_arrivals']==rec.jobs
    def read(n):
        path=loc/(n+'.parquet')
        assert digest(path)==v['hashes'][n]
        return pd.read_parquet(path)
    a=read('orders').query('route=="public"').set_index('job_id')
    won=read('feedback').query('public and won').set_index('job_id')
    screen=read('screen').groupby('job_id').size()
    assert len(won)==rec.awarded and len(a)==rec.public_n and np.isclose(won.reward.sum(),rec.public_margin)
    multi=a.valid>=2
    good=won.reward.reindex(a.index)>1e-7
    no=a.registered==0
    return {**{k:getattr(rec,k) for k in KEY},'no_screen':int((no&~a.index.isin(screen.index)).sum()),
            'quota_or_reserve':int((no&a.index.isin(screen.index)).sum()),
            'profitable_contests':int((good&multi).sum()),'multi_won':int((multi&a.executor.ge(0)).sum())}

def schemes(z,extra=()):
    keys=['window','arm','seed',*extra]
    seed=z.drop(columns='layout',errors='ignore').groupby(keys).mean(numeric_only=True).reset_index()
    d=seed.assign(window=seed.window.str.split().str[0]).groupby(keys).mean(numeric_only=True).reset_index()
    both=pd.concat([seed,d],ignore_index=True)
    ks=['window','arm',*extra]
    group=both.drop(columns='seed').groupby(ks)
    assert group.size().eq(5).all()
    avg,sd=group.mean(),group.std()
    err=sd*t.ppf(.975,4)/np.sqrt(5)
    ci=pd.concat([avg.stack().rename('mean'),sd.stack().rename('sd'),(avg-err).stack().rename('lo'),(avg+err).stack().rename('hi')],axis=1)
    ci.index.names=[*ks,'metric']
    return both,avg.reset_index(),ci.reset_index()

def main_tables(root,out,m,c):
    core=m[m.arm.isin(HOM)].copy()
    assert len(core)==225
    with ThreadPoolExecutor(6) as ex:
        probes=pd.DataFrame(ex.map(lambda r:receipt(root,r),core.itertuples()))
    core=core.merge(probes,on=KEY,validate='1:1')
    assert (core.no_screen+core.quota_or_reserve==core.no_registration).all()
    old=pd.read_csv(ARCH/'data/market.csv')
    keep='jobs reference_h profit profit_total coverage ontime gpu_util delivery_cost multi ask trades planned_overload peak fines electricity transfer auction service'.split()
    z=core.merge(old[KEY+keep],on=KEY,suffixes=('','_old'),validate='1:1')
    assert len(z)==225
    np.testing.assert_allclose(z.reference_h,z.reference_h_old)
    assert (z.jobs==z.jobs_old).all()
    z['multi_rate']=100*z.multi/z.jobs
    z['multi_old_rate']=100*z.multi_old/z.jobs
    z['award_rate']=100*z.awarded/z.public_n
    z['public_multi_rate']=100*z.public_multi/z.public_n
    z['workshare']=100*z.public_h/z.reference_h
    z['unsigned_per_dc']=z.lost_unsigned/4
    z['discount_per_dc']=z.price_gap/4
    z['other_savings']=(z.fines_old-z.fines+z.electricity_old-z.electricity+z.transfer_old-z.transfer+z.auction_old-z.auction)/4
    for k in keep+['multi_rate']:
        z['delta_'+k]=z[k]-z[k+'_old' if k!='multi_rate' else 'multi_old_rate']
    np.testing.assert_allclose(z.delta_profit,-z.unsigned_per_dc-z.discount_per_dc+z.other_savings,atol=1e-7)
    z.to_csv(out/'paired_layout.csv',index=False)
    by,summary,ci=schemes(z)
    summary['public_pct_receipts']=100*summary.public_rev/(summary.local_rev+summary.public_rev)
    summary['margin_per_award']=summary.public_margin/summary.awarded
    summary['unit_award']=summary.public_rev/summary.public_bid_h
    summary['budget_unit_signed']=(summary.public_rev+summary.price_gap)/summary.public_bid_h
    summary['positive_contest_pct']=100*summary.profitable_contests/summary.multi_won
    by.to_csv(out/'paired_seed.csv',index=False)
    summary.to_csv(out/'by_method.csv',index=False)
    ci.to_csv(out/'uncertainty.csv',index=False)
    oldc=pd.read_csv(ARCH/'data/centers.csv')
    centers=c[c.arm.isin(HOM)].merge(oldc[KEY+['dc','profit','gpu_util','revenue','electricity','fines']],on=KEY+['dc'],suffixes=('','_old'),validate='1:1')
    centers['delta_profit']=centers.profit-centers.profit_old
    sc,dc,dc_ci=schemes(centers,['dc'])
    dc.to_csv(out/'by_center.csv',index=False)
    dc_ci.to_csv(out/'uncertainty_dc.csv',index=False)
    return summary,ci,dc,by

def responses(out,centers):
    d=centers[~centers.arm.eq('ewa')].copy()
    d=d[(~d.arm.str.contains('_dc'))|(d.arm.str[-1]==d.dc.astype(str))].copy()
    d['own']=d.arm.str.split('_').str[0]
    d['others']=np.where(d.arm.str.contains('_dc'),d.own.map({'park':'fp','fp':'park'}),d.own)
    idx=['window','seed','layout','dc']
    g=d.groupby(idx)
    assert len(d)==1200 and g.size().eq(4).all()
    for k in ['gpus','cpus','local_n','local_rev']:
        assert (g[k].max()-g[k].min()).abs().max()<1e-6
    d.to_csv(out/'payoffs.csv',index=False)
    fields='profit public_n public_rev public_margin public_fine public_electricity sold bought credit_in credit_out electricity fines auction transfer gpu_util'.split()
    w=d.pivot(index=idx,columns=['own','others'],values=fields)
    pairs=pd.DataFrame(index=w.index)
    for opp in ['park','fp']:
        for own in ['park','fp']:pairs[own+'_vs_'+opp]=w['profit',own,opp]
        for k in fields:pairs['delta_'+k+'_vs_'+opp]=w[k,'fp',opp]-w[k,'park',opp]
    raw=pairs.reset_index()
    results=[]
    for level,r in [('layout',raw),('seed',raw.drop(columns='layout').groupby(['window','seed','dc']).mean().reset_index()),
            ('center',raw.drop(columns=['layout','seed']).groupby(['window','dc']).mean().reset_index())]:
        x,y=r.delta_profit_vs_park,r.delta_profit_vs_fp
        r['min_gap']=np.minimum(x.abs(),y.abs())
        r['max_gap']=np.maximum(x.abs(),y.abs())
        for n in [0,1,5,10]:r[f'flip_{n}']=(x*y<0)&(r.min_gap>n+1e-7)
        r['value_of_type']=np.where(r.flip_0,r.min_gap/2,0)
        r['fp_better_both']=(x>1e-7)&(y>1e-7)
        r['park_better_both']=(x< -1e-7)&(y< -1e-7)
        r.to_csv(out/f'response_{level}.csv',index=False)
        base=pd.read_csv(ARCH/f'deviation_check/paired_{level}.csv')
        index=[k for k in idx if k in r]
        assert len(base)==len(r)==len(r.merge(base,on=index,validate='1:1'))
        for label,table in [('0%',base),('50%',r)]:
            table=table.copy()
            a,b=table.delta_profit_vs_park,table.delta_profit_vs_fp
            table['fp_better_both']=(a>1e-7)&(b>1e-7)
            table['park_better_both']=(a< -1e-7)&(b< -1e-7)
            g=table.groupby('window')
            h=g[['flip_0','flip_1','flip_5','flip_10','fp_better_both','park_better_both']].sum()
            h['n']=g.size()
            h['mean_value']=g.value_of_type.mean()
            h['median_max_gap']=g.max_gap.median()
            results.append(h.reset_index().assign(level=level,share=label))
    tab=pd.concat(results,ignore_index=True)
    tab.to_csv(out/'game.csv',index=False)
    return tab

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--main-only',action='store_true')
    opt=p.parse_args()
    root=opt.root.resolve()
    out=root/'summary'
    out.mkdir(exist_ok=True)
    m=pd.read_csv(root/'market.csv')
    c=pd.read_csv(root/'centers.csv')
    summary,ci,dc,by=main_tables(root,out,m,c)
    print(summary[['window','arm','profit_old','profit','coverage_old','coverage','gpu_util','multi_old','multi','public_pct_receipts','public_margin','profitable_contests']].round(3).to_string(index=False))
    if not opt.main_only:
        assert len(c)==3300 and len(m)==825
        tab=responses(out,c)
        print(tab[tab.level=='seed'].round(3).to_string(index=False))
