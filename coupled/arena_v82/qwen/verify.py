"""Audit sealed public choices against prompt hash and Qwen scores offline."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import argparse, json, hashlib, math, csv
import pandas as pd
from arena_v7.llm_client import LABELS, prompt, PROTOCOL

HERE=Path(__file__).resolve().parent
GRID=[i/10 for i in range(1,16)]

def one(path):
    run=json.loads((path/'ok.json').read_text())
    m=run['metrics']
    raw=path/'quotes.parquet'
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==run['checksums'][raw.name]
    q=pd.read_parquet(raw)
    u=q[q.public & q.method.eq('llm')]
    if 'llm_response' in q:assert q.llm_response.notna().sum()==len(u)
    assert len(u)==m.get('model_calls',0)
    assert not u.duplicated(['job_id','dc']).any()
    tokens=[]; top=[]; block=Counter()
    for r in u.itertuples():
        s=json.loads(r.observation)
        assert set(s)=={'dc','roster','obs','slot'} and len(s['obs'])==30 and len(s['slot'])==6
        assert s['dc']==r.dc and s['roster']==json.loads(r.roster) and len(s['roster'])==r.n_registered
        assert run['roles'][r.dc]=='llm' and r.latest_meter==r.quarter-1 and r.start>=r.time-1e-9
        z=json.loads(r.llm_response)
        assert z['model']=='Qwen3.5-2B' and z['engine']=='fla-0.6.2' and z['protocol']==PROTOCOL
        text=prompt('public_price',s,GRID)
        assert hashlib.sha256(text.encode()).hexdigest()==z['prompt_sha256']
        logits=z['logits'];p=z['probabilities']
        assert len(logits)==len(p)==15 and all(math.isfinite(n) for n in logits)
        picked=logits.index(max(logits))
        assert picked==z['index']==r.action and LABELS[picked]==z['label'] and r.unit_price==GRID[picked]
        ez=[math.exp(v-max(logits)) for v in logits];norm=sum(ez)
        assert max(abs(v/norm-k) for v,k in zip(ez,p))<1e-10
        assert abs(p[picked]-z['top_probability'])<1e-10 and 0<z['legal_mass']<1.001
        assert 0<z['tokens']<=4096
        block[z['label']]+=1
        tokens.append(z['tokens']);top.append(z['top_probability'])
    return dict(suite=path.parents[3].name,window=m['window'],seed=m['seed'],target=m['target'],
                quotes=len(u),third=block['C'],fourth=block['D'],other=len(u)-block['C']-block['D'],
                labels=json.dumps(block,sort_keys=True),max_tokens=max(tokens,default=None),
                selected_mass=sum(top)/len(top) if len(top) else None,verified=True)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('group',choices=['smoke','main','rotating'])
    group=arg.parse_args().group
    ps=sorted(p.parent for p in (HERE.parent/'runs'/group).glob('*/*/*/F_llm*/ok.json'))
    assert len(ps)==dict(smoke=2,main=20,rotating=80)[group],len(ps)
    with ThreadPoolExecutor(max_workers=4) as pool:r=pd.DataFrame(pool.map(one,ps))
    r.to_csv(HERE/f'{group}_audit.csv',index=False)
    print(r.groupby('window')[['quotes','third','fourth','other']].sum().to_string())
    print('Verified',group,len(ps),'paths',r.quotes.sum(),'public choices',r.third.sum(),'thirds',r.fourth.sum(),'fourths',r.other.sum(),'others')
