from pathlib import Path
from score import aggregate,score
from concurrent.futures import ProcessPoolExecutor
import json
if __name__=='__main__':
    recalc=[]
    for folder in ('V2','V3','Diagnostic'):
        for src in Path(folder).glob('runs/*/*/*/ok.json'):
            info=json.loads(src.read_text())
            if info['T']>info['end']:
                recalc.append(src)
    with ProcessPoolExecutor(14) as pool:
        print('Updated',len(list(pool.map(score,recalc))))
    for stage in ('V2','V3','Diagnostic'):aggregate(stage)
