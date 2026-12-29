"""Cross-check that the 48 original decisions and legal prices are aligned."""
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
o=p/'results/competition'
x=pd.read_csv(o/'label_vs_position.csv')
y=pd.read_csv(p/'logs/llm_order_fla.csv')
key=['dataset','job','dc']
assert len(x)==192 and x.groupby(key).variant.nunique().eq(4).all()
assert len(y)==144
assert x.groupby(['dataset','variant']).size().eq(24).all()
for variant,tag in [('original','forward'),('prices_only','rotate5')]:
    a=x[x.variant==variant].copy().set_index(key)
    b=y[y.order==tag].rename(columns={'job_id':'job'}).copy()
    b['dc']+=1
    b=b.set_index(key)
    assert set(a.index)==set(b.index)
    print(variant,'agreement with GPU',sum(a.price==b.unit_price.reindex(a.index)))
for k in ('letter','position','price'):
    m=x.pivot(index=key,columns='variant',values=k)
    print(k,'changes',m.ne(m.original,axis=0).sum().to_dict())
result=x.groupby(['variant','letter','position','price']).size().rename('decisions').reset_index()
result.to_csv(o/'label_summary.csv',index=False)
print(result.to_string(index=False))
