"""Read-only V6 public-order audit. Run from coupled after source benchmark_v2/env.sh."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from arena_v6.half_market.market import award

out = Path(__file__).resolve().parent
root = out.parents[1]/'arena_v6'/'paper_adaptations'
chart = root/'results'/'round_charts'
df = pd.read_parquet(chart/'source_rounds.parquet')
plan = pd.read_csv(root/'evaluation_plan.csv')
names = dict(fp='FP', decstream='MAS-DecStream + FP', ewa='EWA', mahrl='MAHRL',
             park='Park', dron='DRON-D3QN', nfsp='NFSP-D3QN')
key = ['window','seed','layout']
idx = key + ['job_id','round']
assert not df.duplicated(idx+['arm']).any()
assert np.allclose(df.margin, df.paid-df.penalty-df.incremental_energy_cost)
df['sold'] = df.winner_dc>0
df['hours'] = df.contract_h*df.sold
price=(df.paid/df.contract_h).round(8)
df['at10']=price.eq(.10)
df['at40']=price.eq(.40)
df['overbudget']=df.decision.eq('over_budget')
df['no_registration']=df.decision.eq('no_registration')
df['invites']=1
def avg(d):
    return d.groupby(['window','arm','seed']).mean(numeric_only=True).groupby(level=[0,1]).mean()
sums=df.groupby(key+['arm'])[['invites','sold','paid','penalty','incremental_energy_cost','margin','hours','at10','at40','overbudget','no_registration']].sum()
m=avg(sums)
m['billed_rate']=m.paid/m.hours
for c in ['at10','at40']: m[c+'_pct']=100*m[c]/m.sold
m['signed_pct']=100*m.sold/m.invites
ep=pd.read_csv(chart/'seven_methods'/'endpoints_aud.csv').set_index('window')
for (w,a),v in m.margin.items():
    assert abs(v-ep.loc[w,names[a]])<1e-7
sums.to_csv(out/'each_path.csv')
m.to_csv(out/'market.csv')
f=df[df.arm=='fp'].set_index(idx).sort_index()
pairs=[]
for arm in ['dron','nfsp','mahrl','ewa','park','decstream']:
    r=df[df.arm==arm].set_index(idx).sort_index()
    assert f.index.equals(r.index)
    assert np.allclose(f[['invitation_h','contract_h','budget']],r[['invitation_h','contract_h','budget']])
    both=f.sold & r.sold
    diff=f.margin-r.margin
    p=pd.DataFrame(dict(shared=both,higher_price=both&(f.paid>r.paid+1e-8),
        delta_revenue_same=(f.paid-r.paid)*both,delta_margin_same=diff*both,
        delta_margin_rest=diff*~both,delta_margin=diff)).groupby(key).sum()
    p['arm']=arm
    pairs.append(p)
p=pd.concat(pairs).reset_index()
p.to_csv(out/'matched_by_path.csv',index=False)
a=avg(p)
a['fp_higher_pct']=100*a.higher_price/a.shared
a.to_csv(out/'matched.csv')
# Re-clear with the original rule and lottery. Hold all rival bids and schedules fixed.
# This changes only the original winning bid on 0.10 contracts. No future state replay.
raw=[]
for path in plan[plan.window.eq('Kestrel W2')].itertuples():
    for arm in ['dron','nfsp','fp']:
        sub=Path(path.layout)/f'{path.dataset}_{path.offset_h}'/str(path.seed)
        loc=(root.parent/'half_pricing/results/full'/sub/'fp' if arm=='fp'
             else root/'results'/arm/'paths'/sub)
        b=pd.read_parquet(loc/'bids.parquet')
        b=b[(b.owner==-1)&(b.status=='valid')].sort_values(['job_id','bidder'])
        ss=df[(df.window==path.window)&(df.seed==path.seed)&(df.layout==path.layout)&(df.arm==arm)]
        jobs={str(row.job_id):row for row in ss.itertuples()}
        assert len(b)==ss.valid.sum()
        path_counts=dict(window=path.window,seed=path.seed,layout=path.layout,arm=arm,
            valid=len(b),offers10=sum(np.isclose(b.unit_price,.1)),signed=0,zero_one=0,all4_40=0,
            rival10=0,below40=0,above_budget40=0,survive20=0,survive40=0)
        records={}
        for q in b.itertuples():
            records.setdefault(q.job_id,[]).append(SimpleNamespace(seller=q.bidder,payment=q.all_in,unit=q.unit_price))
        for jid,offers in records.items():
            j=jobs[str(jid)]
            def clear():
                win,_=award(offers,j.budget,path.seed,jid,9)
                return win.seller+1 if win else 0
            assert clear()==j.winner_dc, (path,arm,jid,clear(),j.winner_dc)
            if not j.sold:continue
            path_counts['signed']+=1
            path_counts['all4_40']+=int(len(offers)==4 and all(abs(t.unit-.4)<1e-7 for t in offers))
            if abs(j.paid/j.contract_h-.1)>1e-7:continue
            win=next(t for t in offers if t.seller+1==j.winner_dc)
            path_counts['zero_one']+=1
            others=[t.unit for t in offers if t is not win]
            path_counts['rival10']+=int(.1 in others)
            path_counts['below40']+=int(any(x<.4-1e-8 for x in others))
            path_counts['above_budget40']+=int(.4*j.contract_h>j.budget+1e-8)
            for cents in (20,40):
                win.payment=cents/100*j.contract_h
                win.unit=cents/100
                path_counts[f'survive{cents}']+=int(clear()==j.winner_dc)
        assert path_counts['signed']==ss.sold.sum()
        raw.append(path_counts)
z=pd.DataFrame(raw)
z.to_csv(out/'price_replay_by_path.csv',index=False)
q=avg(z)
q['all_bid_10_pct']=100*q.offers10/q.valid
for c in ['rival10','below40','above_budget40','survive20','survive40']:
    q[c+'_pct']=100*q[c]/q.zero_one
q.to_csv(out/'price_replay.csv')
print('Validated',len(df),'rounds and all chart endpoints.')
print(m.loc['Kestrel W2'].round(3).to_string())
print(a.loc['Kestrel W2'].round(3).to_string())
print(q.round(3).T.to_string())
