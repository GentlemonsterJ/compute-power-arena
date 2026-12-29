"""Evaluation-only controls. Restore one subset of B decisions to the common rules."""
from . import experiment as e
from .operations import Operations
import json
from types import SimpleNamespace
from .pricing import Pricing,GRID
from .results import pairs
ORIG=Operations.decide
PRICE=Pricing.decide
RESET={'owner':('owner_dispatch','owner_accept'),'entry':('public_entry','b2b_entry'),'planning':('sales_plan','reschedule')}
def run(args):
    p,arm,group=args
    def decide(self,stage,*a,**kw):
        original=self.kind
        if stage in RESET.get(group,()):self.kind='rule'
        try:return ORIG(self,stage,*a,**kw)
        finally:self.kind=original
    def fixed(self,state,u):
        return 2,{}
    # The fixed diagnostic uses no model. Neither the live inference service nor any test result is accessed.
    Operations.decide=decide
    Pricing.decide=fixed if group=='fixed' else PRICE
    folder=e.HERE/'controls'/group
    try:
        if group=='fixed':
            return e.execution(('A',folder,p,'constant030',168,-1))
        return e.execution(('B',folder,p,arm,168,-1))
    finally:
        Operations.decide=ORIG
        Pricing.decide=PRICE
if __name__=='__main__':
    p=e.argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=20)
    p.add_argument('--subset',default='balanced')
    args=p.parse_args()
    plan=e.plans(args.subset)
    groups=[('constant030','fixed')]+[(arm,g) for arm in ['mahrl','dron','nfsp'] for g in RESET]
    tasks=[(SimpleNamespace(**r._asdict()),a,g) for r in plan.itertuples(index=False) for a,g in groups]
    with e.ProcessPoolExecutor(max_workers=args.workers,mp_context=e.mp.get_context('fork')) as pool:
        for i,f in enumerate(e.as_completed(pool.submit(run,t) for t in tasks)):print(i+1,f.result())
    base=e.HERE/'controls'
    e.write(base/'design.json',dict(RESET=RESET,fixed=GRID[2],code=e.digest(e.HERE/'ablate.py')))
    data=[]
    for p,a,g in tasks:
        rel=e.Path(p.layout)/f'{p.dataset}_{p.offset_h}'/str(p.seed)
        dst=base/g/rel/a
        m=json.loads((dst/'metrics.json').read_text())[0]
        assert json.loads((dst/'verified.json').read_text())['verified']
        if g!='fixed':
            ref=json.loads((e.HERE/'runs/B'/rel/a/'metrics.json').read_text())[0]
            for c in ('profit','coverage','gpu_util','public_bids','trades','public_margin','fines','electricity'):
                m['delta_'+c]=m[c]-ref[c]
        data.append(dict(**m,reset=g))
    d=e.pd.DataFrame(data)
    if args.subset=='balanced':
        d.to_csv(base/'paths.csv',index=False)
        pairs(d[d.reset!='fixed'],[c for c in d if c.startswith('delta_')],['window','arm','reset']).to_csv(base/'effects.csv',index=False)
