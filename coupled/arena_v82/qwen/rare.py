"""Only public F main decisions that did not choose C. A selected sensitivity
sample, not an estimate of the overall population or an input to the market."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import pandas as pd
from .probe import GRID,HERE,check

def tasks():
    for p in sorted(Path('arena_v82/runs/main').glob('*/*/self/F_llm/quotes.parquet')):
        f=pd.read_parquet(p)
        for row in f[f.public & f.action.ne(2)].itertuples():
            state=json.loads(row.observation)
            old=json.loads(row.llm_response)
            for tag,grid in [('ascending',GRID),('descending',GRID[::-1]),('rotate5',GRID[5:]+GRID[:5])]:
                yield p,row,state,old,tag,grid

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=8) as pool:t=pd.DataFrame(pool.map(check,tasks()))
    t.to_csv(HERE/'rare.csv',index=False)
    print(t.groupby(['order','idx','price']).size().to_string())
    same=t[t.order=='ascending']
    print('original reproduced',same.repeat_same.sum(),len(same),'max logit shift',same.max_abs_logit_diff.max())
