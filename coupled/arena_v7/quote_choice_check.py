"""Read-only price aggregation for the V7 decision and scoring audit. No model required."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/competition'
def quotes(group,kind):
    paths=sorted((ROOT/'runs'/group).glob('*/*/*/'+kind+'/quotes.parquet'))
    assert len(paths)==20
    cols={'llm':['llm_response'],'fp':['fp_cost_type'],'park':['raw_price']}[kind]
    q=pd.concat([pd.read_parquet(p,columns=['observation','unit_price','n_registered','public']+cols).query('public') for p in paths],ignore_index=True)
    q['breakeven']=[json.loads(s)['obs'][15] for s in q.observation]
    return q
def summarize(q,phase):
    responses=list(map(json.loads,q.llm_response))
    scores=np.array([a['logits'] for a in responses])
    probs=np.array([a['probabilities'] for a in responses])
    sums=np.exp(scores-scores.max(axis=1,keepdims=True))
    np.testing.assert_allclose(probs,sums/sums.sum(axis=1,keepdims=True),atol=1e-8,rtol=0)
    np.testing.assert_allclose(q.unit_price,(scores.argmax(axis=1)+1)/10,atol=1e-8,rtol=0)
    q['tie']=(scores==scores.max(axis=1,keepdims=True)).sum(axis=1)>1
    q['C_alone']=(~q.tie)&q.unit_price.eq(.30)
    q['pC'],q['pD']=probs[:,2],probs[:,3]
    q['prompt_hash']=[a['prompt_sha256'] for a in responses]
    q['select_C']=q.unit_price.eq(.30)
    q['select_D']=q.unit_price.eq(.40)
    res=[]
    for n,r in [('all',q),*q.groupby('n_registered')]:
        res.append(dict(phase=phase,participants=n,quotes=len(r),distinct_prompts=r.prompt_hash.nunique(),chosen_C=r.select_C.sum(),chosen_D=r.select_D.sum(),C_unique=r.C_alone.sum(),top_ties=r.tie.sum(),avg_mass_C=r.pC.mean(),avg_mass_D=r.pD.mean(),breakeven_median=r.breakeven.median()))
    return res
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    data=pd.DataFrame([r for group in ['A','B'] for r in summarize(quotes(group,'llm'),group)])
    data.to_csv(OUT/'qwen_choice.csv',index=False)
    fp=quotes('A','fp')
    out=fp.groupby(['n_registered','fp_cost_type','unit_price']).agg(n=('breakeven','size'),minimum=('breakeven','min'),maximum=('breakeven','max')).reset_index()
    out.to_csv(OUT/'fp_costs.csv',index=False)
    print(data.query('participants=="all"').to_string(index=False))
    print('FP',fp.fp_cost_type.value_counts().to_dict(),fp.breakeven.quantile([.5,.99]).to_dict())
    print('two participants',fp[fp.n_registered==2].unit_price.value_counts().to_dict())
