"""Replay held-out cases from disk checkpoints and compare the full per-order decisions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import argparse
import json
import pandas as pd
from .runner import evaluate,HERE,PLAN

def one(args):
    row,kind,root,tmp=args
    p=SimpleNamespace(**row)
    evaluate((p,kind,tmp))
    rel=Path(kind)/'paths'/p.layout/f'{p.dataset}_{p.offset_h}'/str(p.seed)
    old,other=root/rel,tmp/rel
    fields=['orders','bids','quotes','feedback','jobs','ledger','grid','prebid','centers']
    for name in fields:
        a,b=(pd.read_parquet(d/(name+'.parquet'),use_threads=False) for d in (old,other))
        pd.testing.assert_frame_equal(a,b,check_exact=True)
    return dict(method=kind,window=p.window,layout=p.layout,seed=p.seed,tables=fields,exact=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=HERE/'results')
    root=parser.parse_args().root.resolve()
    with TemporaryDirectory() as work:
        dest=Path(work)
        tasks=[]
        for kind in ('mahrl','dron','nfsp'):
            (dest/kind).mkdir()
            (dest/kind/'fit').symlink_to(root/kind/'fit',target_is_directory=True)
            for item in PLAN[PLAN.seed.eq(101)].groupby('window').head(1).to_dict('records'):
                tasks.append((item,kind,root,dest))
        with ProcessPoolExecutor(max_workers=12) as pool:
            items=list(pool.map(one,tasks))
    (root/'checks').mkdir(exist_ok=True)
    (root/'checks'/'repeat.json').write_text(json.dumps(items,indent=2))
    print('PASS',len(items),'repeated RL test trajectories from saved checkpoints')
