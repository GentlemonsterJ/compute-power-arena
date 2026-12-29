"""Only the history start and ex ante available calibration reports change."""
from pathlib import Path
from dataclasses import replace, asdict
from contextlib import contextmanager
import math,json
import numpy as np
import pandas as pd
from .. import history as h
BASE = Path(__file__).resolve().parent
SPEC=json.loads((BASE/'protocol.json').read_text())

@contextmanager
def expanded(ds):
    # Each process is dedicated to one episode at a time. Never modify a parent file.
    key=(ds,'train')
    prior=h.PHASES[key]
    h.PHASES[key]=replace(prior,prior_h=SPEC['prefix_hours'][ds])
    try:
        yield
    finally:
        h.PHASES[key]=prior

def training_hw(ds):
    # Keep the old calibration submission interval but discard reports unavailable at the new origin.
    with expanded(ds):
        reports,_=h._eligible(ds,'train')
    end=SPEC['calibration_end_hours'][ds]
    begin=max(0,end-168)
    hist=reports[reports.t.between(begin*3600,end*3600,inclusive='left')]
    assert hist.reported.max()<SPEC['prefix_hours'][ds]*3600
    n=max(4,math.ceil(hist.y.sum()/3600/(end-begin)/h.CONF['target']))
    assert n==SPEC['training_gpu_counts'][ds],(n,len(hist))
    cap=np.full(4,n//4,dtype=int)
    cap[:n%4]+=1
    pue=np.array(h.SITES['pue'])
    spec=h.MODEL[ds]
    idle=pue*cap*(spec['idle_gpu_kW']+np.asarray(h.SITES['fixed_w'])/1000)/1000
    beta=pue*(np.asarray(h.SITES['active'])*spec['tdp_kW']-spec['idle_gpu_kW'])/1000
    return (idle,beta,cap),h.cpu_capacity(cap)

def inputs(ds,seed):
    with expanded(ds):return h.inputs(ds,'train',seed)

def verify(out):
    rows=[]
    ids=[]
    from unittest.mock import patch
    for ds in SPEC['prefix_hours']:
        old=h._eligible(ds,'train')[1]
        val=h._eligible(ds,'validation')[1]
        vx=h.inputs(ds,'validation',1000084)[0]
        x,hours,off=inputs(ds,101)
        with expanded(ds):
            hist,train=h._eligible(ds,'train')
            p=h.PHASES[ds,'train']
        assert len(old)==SPEC['previous_train_counts'][ds] and set(old.index)<set(train.index)
        assert not set(train.index)&set(val.index) and not set(train.index)&set(hist.index)
        assert train.partition.eq('train_candidate').all() and train.reported.max()<3600*p.label_end_h
        assert hist.reported.max()<3600*p.prior_h and train.t.min()>=p.prior_h*3600
        assert off+hours+h.TAIL_H<=h.PHASES[ds,'validation'].meter_offset_h
        cap=training_hw(ds)[0][-1]
        alt=train.copy()
        alt['y']=alt.y.mod(3600)+300
        with patch.object(h,'_eligible',return_value=(hist,alt)):
            xx=inputs(ds,101)[0]
        assert not x.actual.equals(xx.actual)
        pd.testing.assert_frame_equal(x.drop(columns='actual'),xx.drop(columns='actual'),check_exact=True)
        pd.testing.assert_frame_equal(vx,h.inputs(ds,'validation',1000084)[0],check_exact=True)
        rows.append(dict(dataset=ds,original=len(old),expanded=len(train),validation=len(val),published_prior=len(hist),
          latest_prior_h=hist.reported.max()/3600,latest_training_label_h=train.reported.max()/3600,
          earliest_validation_submit_h=val.t.min()/3600,hw=cap.tolist(),original_hw=h.hardware(ds,'train')[0][-1].tolist(),
          no_duration_leak=True,validation_unchanged=True,**asdict(p)))
        ids.append(pd.DataFrame(dict(dataset=ds,job_id=train.index,previous=train.index.isin(old.index),
           submit_h=train.t.values/3600,report_h=train.reported.values/3600)))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'cohorts.csv',index=False)
    pd.concat(ids,ignore_index=True).to_csv(out/'training_ids.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':
    import sys
    verify(Path(sys.argv[1]))
