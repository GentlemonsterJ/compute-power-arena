"""Check deterministic outputs from a separate execution."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib,sys,csv
root=Path(__file__).resolve().parent
a=root/'results'
b=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root/'verification/coupled/shared_grid/results'
assert a!=b and b.is_dir()
def stat(p):
    k=p.relative_to(a)
    fn=b/k
    def digest(x):
        with x.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    category='aggregates' if len(k.parts)==1 else 'game' if k.parts[0]=='game' else p.name
    x=digest(p);y=digest(fn) if fn.is_file() else None
    return [category,str(k),x,y,int(x==y)]
if __name__=='__main__':
    files=[p for p in a.rglob('*') if p.is_file() and p.suffix in ['.parquet','.csv','.npz']
            and p.name not in ('game_pilot_23.csv','sensitivity_80.csv','repeatability.csv') and 'pilot' not in p.parts]
    with ThreadPoolExecutor(12) as workers:
        records=list(workers.map(stat,sorted(files)))
    with (a/'repeatability.csv').open('w') as o:
        wr=csv.writer(o);wr.writerow(['group','file','sha256','second_sha256','match']);wr.writerows(records)
    print(Counter((r[0],r[-1]) for r in records))
    wrong=[r[1] for r in records if not r[-1]]
    assert not wrong,wrong[:12]
