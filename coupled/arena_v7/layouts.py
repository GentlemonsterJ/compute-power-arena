"""Compare the pre-selected single placement with full, equal-weight hardware permutations."""
from .results import BASE, read, METRICS
import pandas as pd
from pathlib import Path
origin=BASE.parent/'arena_v6/paper_adaptations/evaluation_plan.csv'
plan=pd.read_csv(origin)
out=BASE/'layouts'
out.mkdir(exist_ok=True)
data=[]
for r in plan.itertuples():
    for phase,arms in [('A',['fp','ewa','park','mahrl','dron','nfsp']),('B',['mahrl','dron','nfsp'])]:
        for arm in arms:
            rel=Path(r.layout)/f'{r.dataset}_{r.offset_h}'/str(r.seed)/arm
            root=BASE/'runs'/phase/rel
            selected=root.exists()
            if not selected:root=BASE/'runs'/('layouts_'+phase)/rel
            v=read(root/'verified.json')
            m,dc=read(root/'metrics.json')
            assert v['verified'] and v['input_reference_match'] and m['phase']==phase and m['jobs']==r.test_orders
            data.append(dict(**m,selected=selected))
df=pd.DataFrame(data)
assert len(df)==675 and df.selected.sum()==180
df.to_csv(out/'paths.csv',index=False)
key=['window','phase','arm','seed']
assert df.groupby(key).selected.sum().eq(1).all()
cols=METRICS+['public_margin','public_multi_rate','public_signed_rate']
a=df.groupby(key)[cols].mean()
s=df[df.selected].set_index(key)[cols]
change=a-s
change.to_csv(out/'delta.csv')
a.to_csv(out/'seed.csv')
a.groupby(level=[0,1,2]).mean().to_csv(out/'all_balanced.csv')
change.groupby(level=[0,1,2]).mean().to_csv(out/'mean_shift.csv')
print('n, max absolute change to five-seed mean by metric',len(df),change.groupby(level=[0,1,2]).mean().abs().max())
