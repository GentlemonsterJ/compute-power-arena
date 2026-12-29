"""Offline only. Cross price, symbol and position on the 48 frozen reordering inputs.
Run from coupled using source arena_qwen/env.sh; THREADS=16 qwen_cpu ../arena_v7/label_diagnostic.py
"""
import csv,json,sys,os
from pathlib import Path
from collections import Counter
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from arena_v7.llm_client import prompt,LABELS
from arena_qwen.qmodel import Local,torch
assert not torch.cuda.is_available()
DEST=HERE/'results/competition/label_vs_position.csv'
def sample():
    orders=list(range(15))
    rot=orders[5:]+orders[:5]
    prices=[i/10 for i in range(1,16)]
    for file in sorted((HERE/'runs/smoke02').glob('**/llm/quotes.parquet')):
        q=pd.read_parquet(file)
        for row in q[q.public].sort_values(['time','job_id','dc']).head(24).itertuples():
            original=prompt('public_price',json.loads(row.observation),prices)
            pre,menu=original.rsplit('Legal actions: ',1)
            opts,post=menu.split('\n',1)
            acts=opts.split()
            assert len(acts)==15
            for tag,li,pi in [('original',orders,orders),('prices_only',orders,rot),('labels_only',rot,orders),('pairs',rot,rot)]:
                legal=' '.join(f'{LABELS[l]}={acts[p].split("=")[1]}' for l,p in zip(li,pi))
                txt=pre+'Legal actions: '+legal+'\n'+post
                if tag=='original':assert txt==original
                yield (file.parents[2].name,row.job_id,row.dc,tag,li,pi,txt)
def main():
    inputs=list(sample())
    assert len(inputs)==192
    llm=Local()
    ids=[llm.tok.encode(x,add_special_tokens=False) for x in LABELS]
    assert all(len(i)==1 for i in ids)
    labels=[i[0] for i in ids]
    counts=Counter()
    with DEST.open('w') as f,torch.inference_mode():
        out=csv.writer(f)
        out.writerow(['dataset','job','dc','variant','letter','position','price','unique_top','probability','score_margin'])
        for begin in range(0,len(inputs),8):
            batch=inputs[begin:begin+8]
            messages=[llm.tok.apply_chat_template([dict(role='user',content=r[-1])],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in batch]
            # Mirror formal right padding and gather only the final non-padding token.
            llm.tok.padding_side='right'
            x=llm.tok(messages,padding=True,return_tensors='pt',add_special_tokens=False)
            hidden=llm.model.model(input_ids=x.input_ids,use_cache=False).last_hidden_state
            scores=llm.model.lm_head(hidden[torch.arange(len(batch)),x.attention_mask.sum(1)-1]).float()[:,labels]
            assert torch.isfinite(scores).all()
            for b,(ds,jid,dc,tag,li,pi,_) in enumerate(batch):
                idx=int(scores[b].argmax())
                pos=li.index(idx)
                price=(pi[pos]+1)/10
                top=scores[b].topk(2).values
                out.writerow([ds,jid,dc+1,tag,LABELS[idx],pos+1,price,int(top[0]>top[1]),float(scores[b].softmax(0)[idx]),float(top[0]-top[1])])
                counts[tag,LABELS[idx],pos+1,price]+=1
            f.flush()
            if begin%32==0:print(begin+len(batch),flush=True)
    for k,v in sorted(counts.items()):print(*k,v)
if __name__=='__main__':main()
