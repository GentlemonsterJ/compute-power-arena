"""2x2 unilateral strategy check, V5 D equal. Writes only to a new directory."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from scipy.stats import t
from arena_v4.inputs import hardware,cpu_capacity
from arena_v4.run import dump,digest
from arena_v5.analyze import W
from arena_v5.equal.experiment import allocation
from arena_v5.recent.adapter import FeedbackEngine,Seller
from arena_v5.recent.run import frame_for,prepare,audit_trace,verify,trace_frame
from arena_v5.recent.report import FROZEN

BASE=Path(__file__).resolve().parents[1]/'recent/archive/main'
CFG=json.loads((BASE/'configs.json').read_text())['markup']
PARAM=json.loads((BASE/'parameters.json').read_text())
ARMS=('markup','fp')
def read(path):
    audit=json.loads((path/'verified.json').read_text())
    assert audit['verified']
    out={}
    for k in ('jobs','grid','centers','orders','bids'):
        p=path/(k+'.parquet')
        assert digest(p)==audit['hashes'][p.name]
        out[k]=pd.read_parquet(p)
    return out

def run(args):
    ds,off,seed,out=args
    rel=Path(f'{ds}_{off}')/str(seed)
    src=frame_for(prepare(ds,off,seed),CFG)
    src['owner']=allocation(src,ds,off,seed)['equal'].to_numpy().astype(src.owner.dtype)
    root=BASE/rel
    hw=hardware(ds,off);cpu=cpu_capacity(hw[2])
    shared=[read(root/arm) for arm in ARMS]
    rows=[]
    for dc in range(4):
        # Complete the missing cell: markup at the focal seller and FP elsewhere.
        names=['markup' if i==dc else 'fp' for i in range(4)]
        c=dict(CFG,policies=names,arm=f'markup_dc{dc+1}_others_fp')
        agents=[Seller(i,m,deepcopy(c),seed,PARAM) for i,m in enumerate(names)]
        y=FeedbackEngine(src.copy(),hw,cpu,off,seed,agents,c,c['signal']).run()
        chk=verify(y['jobs'],y['grid'],y['centers'],hw,cpu,c['hours'],offset=off,config=c,source=src,
                   orders=y['orders'],bids=y['bids'],ledger_events=y['ledger'])
        chk.update(policies=names,seed=seed,offset=off,dc=dc+1,receipt_error=audit_trace(y,agents,hw,PARAM))
        dest=out/rel/c['arm'];dest.mkdir(parents=True)
        y.update(quotes=trace_frame(agents,'decisions','job_id dc method time unit_price'),
                 feedback=trace_frame(agents,'feedback','job_id dc method time reward'))
        for k,v in y.items():v.to_parquet(dest/(k+'.parquet'),compression='zstd',index=False)
        chk['hashes']={p.name:digest(p) for p in dest.glob('*.parquet')}
        dump(dest/'verified.json',chk)
        legs={(0,0):shared[0],(1,0):read(root/f'fp_dc{dc+1}'),(0,1):y,(1,1):shared[1]}
        base=shared[0]['jobs'].set_index('job_id').sort_index()
        key=dict(window=W[off],seed=seed,dc=dc+1)
        for (me,rivals),v in legs.items():
            j=v['jobs'].set_index('job_id').sort_index()
            cols=[k for k in FROZEN if k!='job_id']
            pd.testing.assert_frame_equal(base[cols],j[cols],check_exact=True,check_dtype=False)
            g=v['grid'].query('0<=q<672')
            z=v['centers'].set_index('dc')
            np.testing.assert_array_equal(z.gpus,hw[2])
            j=j[j.arrival>=0]
            ontime=(j.gpu_count*j.actual)[j.status=='on_time'].sum()
            other=v['orders'].query('time>=0 and owner!=@dc').set_index('job_id')
            ref=legs[0,rivals]['orders'].query('time>=0 and owner!=@dc').set_index('job_id').loc[other.index]
            rows.append(dict(**key,self_policy=ARMS[me],other_policy=ARMS[rivals],profit=z.profit[dc],
                others=z.profit.sum()-z.profit[dc],total=z.profit.sum(),sales=(j.outsourced & j.executor.eq(dc)).sum(),
                revenue=z.sold[dc],power=z.electricity[dc],fine=z.fines[dc],ontime_h=ontime,coverage=100*ontime/(j.actual*j.gpu_count).sum(),
                other_ask_flips=int((other.ask!=ref.ask).sum()),trade_n=j.outsourced.sum(),
                energy=g.dc_mw.sum()*.25,util=100*g[[f'busy_h{k}' for k in range(1,5)]].values.sum()/(168*z.gpus.sum())))
    return rows

def main():
    out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=False)
    dump(out/'settings.json',dict(base=CFG,params=PARAM,source=str(BASE),experiment='focal vs three, all combinations of FP and markup'))
    tasks=[(ds,off,s,out) for ds,offsets in CFG['windows'].items() for off in offsets for s in CFG['seeds']]
    with ProcessPoolExecutor(max_workers=20) as p:
        df=pd.DataFrame([row for pack in p.map(run,tasks) for row in pack])
    assert len(df)==320
    df.to_csv(out/'payoffs.csv',index=False)
    group=['window','dc','seed']
    m=df.set_index(group+['self_policy','other_policy']).sort_index()
    d=pd.DataFrame(index=m.index.droplevel([-1,-2]).unique())
    for o in ARMS:
        for k in ARMS:
            d[f'{k}_vs_{o}']=m.xs((k,o),level=['self_policy','other_policy']).profit
        delta=m.xs(('fp',o),level=['self_policy','other_policy'])-m.xs(('markup',o),level=['self_policy','other_policy'])
        for col in delta:d[col+'_'+o]=delta[col]
        np.testing.assert_allclose(delta.profit+delta.others,delta.total,atol=1e-8)
    d['interaction']=d.profit_fp-d.profit_markup
    d['flip']=(d.profit_fp*d.profit_markup<0)&(d.profit_fp.abs()>1e-7)&(d.profit_markup.abs()>1e-7)
    d.to_csv(out/'paired.csv')
    g=d.groupby(level=['window','dc'])
    assert g.size().eq(5).all()
    avg=g.mean()
    err=t.ppf(.975,4)*g.std()/np.sqrt(5)
    summary=pd.concat([avg,(avg-err).add_suffix('_lo'),(avg+err).add_suffix('_hi')],axis=1)
    summary.to_csv(out/'summary.csv')
    print(summary['profit_markup profit_fp interaction interaction_lo interaction_hi others_markup coverage_markup other_ask_flips_markup flip'.split()].round(3).to_string())
    print('Verified 80 new profiles and paired three other cells for each DC.')
if __name__=='__main__':main()
