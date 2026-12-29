"""Independent sensitivity replay. Search remaining permitted slots before passing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from arena_v4.run import digest,dump
from . import run
from .reslot import ReslotReplay

class Observed(ReslotReplay):
    def tables(self):
        y=super().tables()
        cols='time dc job_id first_start reserve_block quota_block alt_start alt_cost eligible'.split()
        alt=pd.DataFrame.from_records(self.market.alternatives,columns=cols)
        y['alternatives']=alt
        return y

def wire():
    # Dedicated child processes only. Reuse the exact same meter, checks and archive writer.
    run.Replay=Observed

def evaluate(job):
    m,s=run.one(*job)
    ds,off,seed,stage,arm,out,hours=job
    p=out/stage/f'{ds}_{off}'/str(seed)/arm
    alt=pd.read_parquet(p/'alternatives.parquet')
    bids=pd.read_parquet(p/'bids.parquet').query("status=='valid'")
    a=alt.loc[alt.eligible.eq(True)].merge(bids,how='left',left_on=['job_id','dc'],right_on=['job_id','bidder'],validate='1:1')
    if len(a):
        assert a.status.eq('valid').all() and (a.start-a.alt_start).abs().max()<1e-8
    m.update(first_blocked=len(alt),alternative_feasible=int(alt.alt_start.notna().sum()),alternate_bids=len(a),alternate_wins=int(a.won.sum()))
    return m,s

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    hours=12 if args.smoke else 168
    seeds=[101] if args.smoke else run.CFG['seeds']
    arms=['markup'] if args.smoke else run.CONFIG['pricing']
    jobs=[(d,o,s,'full',a,out,hours) for d,offs in run.CFG['windows'].items() for o in offs for s in seeds for a in arms]
    dump(out/'config.json',dict(runtime=run.CONFIG,base=dict(run.CFG,hours=hours),arms=arms,seeds=seeds,
        stages=['full'],prices=run.PRICES,alternative_search=True,
        sha256={str(p.relative_to(run.ROOT.parent)):digest(p) for p in
                [run.HERE/f for f in ['run.py','config.json','batch.py','rights.py','reslot.py','run_reslot.py']]}))
    with ProcessPoolExecutor(args.workers,initializer=wire) as pool:
        pairs=list(pool.map(evaluate,jobs))
    m=pd.DataFrame([x for x,_ in pairs])
    m.to_csv(out/'market_seeds.csv',index=False)
    pd.DataFrame([z for _,cs in pairs for z in cs]).to_csv(out/'center_seeds.csv',index=False)
    print('PASS',len(m),'alternative-start paths')
    print(m.groupby(['window','arm'])[['first_blocked','alternate_bids','alternate_wins']].mean())
if __name__=='__main__':
    main()
