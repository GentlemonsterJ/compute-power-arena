"""Extra replay: record calendar submissions at each quarter opening. No feedback from this probe."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from arena_v4.inputs import hardware,cpu_capacity
from ..analyze import W
from ..run import frame_for, prepare
from ..equal.experiment import allocation
from .adapter import FeedbackEngine, Seller, method_for

class MeterReplay(FeedbackEngine):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.submissions=[]

    def arrivals(self):
        super().arrivals()
        if self.now==self.q/4 and 0<=self.q<4*self.hours:
            # Each public quarter receives only aggregate planned use after all t-events.
            # Stays blind to jobs, completions and price realizations later in the bin.
            assert len(self.submissions)==self.q
            self.submissions.append([cal.usage(self.now,self.now+.25)[0] for cal in self.cal])


def replay(task):
    src,dest,ds,off,seed,configs,settings,all_arms=task
    hw=hardware(ds,off)
    cpu=cpu_capacity(hw[2])
    first=next(iter(configs.values()))
    x=frame_for(prepare(ds,off,seed),first)
    x['owner']=allocation(x,ds,off,seed)[first['allocation']].to_numpy().astype(x.owner.dtype)
    parent=Path(f'{ds}_{off}')/str(seed)
    rows=[]
    for arm in (configs if all_arms else settings['main']):
        c=configs[arm]
        agents=[Seller(i,method_for(arm,i),deepcopy(c),seed,settings) for i in range(4)]
        sim=MeterReplay(x.copy(),hw,cpu,off,seed,agents,c,c['signal'])
        y=sim.run()
        for name, table in y.items():
            pd.testing.assert_frame_equal(table,pd.read_parquet(src/parent/arm/(name+'.parquet')),check_dtype=False,check_exact=True)
        g=y['grid'].query('0<=q<672')
        h=np.asarray(sim.submissions)
        assert h.shape==(672,4) and h.min()>=-1e-10 and (4*h-hw[2]).max()<1e-9
        plan=hw[0]+4*h*hw[1]
        actual=g[[f'mw{i}' for i in range(1,5)]].to_numpy()
        def score(mw):
            # Common ex-post background solely for network evaluation of frozen schedules.
            return sim.supply.grid.clear(mw,g.demand_mw.to_numpy(),g.base_price.to_numpy())
        pre=score(plan)
        post=score(actual)
        assert pre['ratio'].shape==(672,37)
        np.testing.assert_allclose(post['ratio'].max(axis=1)*100,g.pre_max_line_pct,atol=1e-8)
        np.testing.assert_allclose(post['actual_ratio'].max(axis=1)*100,g.max_line_pct,atol=1e-8)
        np.testing.assert_array_equal(pre['limits'],post['limits'])
        # Limit comparisons follow V5 tolerance in ratios.
        def rate(m):return 100*np.mean(m>1.+1e-8)
        key=dict(window=W[off],seed=seed,arm=arm)
        rows.append(dict(**key,planned_pct=rate(pre['ratio']),measured_before_pct=rate(post['ratio']),
                         measured_after_pct=rate(post['actual_ratio']),max_planned_pct=100*pre['ratio'].max(),
                         mae_mw=np.abs(plan-actual).mean(),rechecked_tables=len(y)))
        out=dest/parent
        out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/(arm+'.npz'),planned_mw=plan,actual_mw=actual,limits=pre['limits'],
                            planned_flow=pre['flow'],actual_before=post['flow'],actual_after=post['actual_flow'])
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('src',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('--workers',type=int,default=16)
    ap.add_argument('--all',action='store_true')
    a=ap.parse_args()
    cfg=json.loads((a.src/'configs.json').read_text())
    settings=json.loads((a.src/'parameters.json').read_text())
    a.dest.mkdir(parents=True)
    c=next(iter(cfg.values()))
    tasks=[(a.src,a.dest,ds,off,seed,cfg,settings,a.all) for ds,offsets in c['windows'].items() for off in offsets for seed in c['seeds']]
    with ProcessPoolExecutor(a.workers) as pool:
        stats=pd.DataFrame([row for batch in pool.map(replay,tasks) for row in batch])
    stats.to_csv(a.dest/'seeds.csv',index=False)
    stats.groupby(['window','arm'])[['planned_pct','measured_before_pct','measured_after_pct','mae_mw']].agg(['mean','std']).to_csv(a.dest/'windows.csv')
    print('PASS',len(stats),'replays',stats.rechecked_tables.sum(),'matched tables')
if __name__=='__main__':
    main()
