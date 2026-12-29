"""D-only offline training and validation environments. Never used for evaluation.

Two clocks are explicit. A workload cohort is replayed only after its source reports
are available, with known historical reports frozen before that cohort. As in the
D benchmark, the simulator redistributes arrivals independently of observed duration.
A separate AEMO slice includes 24h of empty startup and a 72h drain. Kestrel's
compressed history episodes permit two pre-test power slices despite only 264h of
history. Earlier grid hours reused for validation startup never include test power.
The report-delay cut favors shorter or promptly reported jobs. These are historical
fitting episodes, not time-extrapolation results or estimates of the original market.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import math

import numpy as np
import pandas as pd

from arena_v4.inputs import (CONF, MODEL, GPU, PRED, SITES, SVC,
                             _kestrel_end, _predict, _source, cpu_capacity)
from arena_v5.history import _public_prior
from arena_v5.equal.experiment import allocation

HERE = Path(__file__).resolve().parent
TAIL_H = 72
WARM_H = 24


@dataclass(frozen=True)
class Phase:
    prior_h: int             # source history publication cutoff and first eligible submit
    label_end_h: int         # source publication embargo, exclusive
    meter_offset_h: int      # AEMO simulated live start, independent from source order clock
    hours: int               # redistributed arrivals


PHASES = {
    ('kestrel', 'train'): Phase(72, 192, 24, 48),
    ('kestrel', 'validation'): Phase(192, 264, 144, 48),
    ('alibaba', 'train'): Phase(216, 960, 216, 672),
    ('alibaba', 'validation'): Phase(960, 1296, 960, 264),
}


@lru_cache(maxsize=2)
def _past(ds):
    manifest = pd.read_csv(HERE/'partition_candidates.csv', dtype={'job_id':str})
    m = manifest.loc[manifest.dataset.eq(ds)].set_index('job_id',verify_integrity=True)
    ids = m.index[m.partition.isin(['train_candidate','validation_candidate'])]
    data = _source(ds).loc[ids].copy()
    data['partition'] = m.loc[ids,'partition']
    end = _kestrel_end().loc[ids] if ds=='kestrel' else data.t+data.y
    data['reported'] = end + PRED['report_delay_s']
    if not (data.t+data.y+PRED['report_delay_s'] <= data.reported).all():
        raise ValueError('invalid publication clock')
    if not data.y.between(300,86400).all():
        raise ValueError('invalid D cohort')
    return data


def _eligible(ds,split):
    p = PHASES[ds,split]
    d = _past(ds)
    reports = d[d.reported < p.prior_h*3600].sort_values(['reported','y'],kind='stable')
    eligible = d[d.partition.eq(split+'_candidate') & (d.t>=p.prior_h*3600)
                 & (d.reported < p.label_end_h*3600)].sort_values('t',kind='stable')
    if len(reports)<max(PRED['knn_size'],PRED['min_global']) or eligible.empty:
        raise ValueError('insufficient published history or historical jobs')
    if not reports.index.intersection(eligible.index).empty:
        raise ValueError('self history')
    return reports,eligible


def hardware(ds,split):
    """Balanced GPUs. Prior D reports, ending 48h before the prior cutoff, target 75%."""
    p = PHASES[ds,split]
    reports,_ = _eligible(ds,split)
    end = p.prior_h-48
    begin = max(0,end-168)
    hist = reports[reports.t.between(begin*3600,end*3600,inclusive='left')]
    if hist.empty:
        raise ValueError('empty calibration')
    total = max(4,math.ceil(hist.y.sum()/3600/(end-begin)/CONF['target']))
    cap = np.full(4,total//4,dtype=int)
    cap[:total%4]+=1
    pue = np.array(SITES['pue'])
    spec=MODEL[ds]
    idle = pue*cap*(spec['idle_gpu_kW']+np.asarray(SITES['fixed_w'])/1000)/1000
    beta = pue*(np.asarray(SITES['active'])*spec['tdp_kW']-spec['idle_gpu_kW'])/1000
    return (idle,beta,cap),cpu_capacity(cap)


def _features(ds,p,query,visible,reports):
    # The V4/V5 feature boundary rejects hidden columns and same-ID/future reports.
    h = reports.tail(PRED['history_size'])
    prior = _public_prior(ds,p.prior_h,p.prior_h,query,visible,h)
    forecasts = _predict(ds,p.prior_h,query,visible,h)
    return prior,forecasts


def _draw_fields(ds,seed,df):
    src = _source(ds)
    pos = src.index.get_indexer(df.job_id)
    if pos.min()<0:
        raise ValueError('unknown source ID')
    rng = np.random.default_rng(seed+MODEL['owner_seed_offset'])
    df['owner'] = np.searchsorted(np.cumsum(MODEL['shares']['B']),rng.random(len(src))[pos]*100,side='right')
    df['transferable'] = rng.random(len(src))[pos] < MODEL['migration_fraction']
    gb = rng.uniform(*MODEL['data_GB'],len(src))[pos]
    df['input_data_size'] = gb-.1*gb
    df['output_data_size'] = .1*gb


def inputs(ds,split,seed):
    """Return environment-only (DataFrame, live hours, AEMO offset). Use tail=72."""
    p = PHASES[ds,split]
    reports,eligible = _eligible(ds,split)
    rng = np.random.default_rng([913026,seed,int(ds=='alibaba'),p.prior_h])
    n=len(eligible)
    seconds = np.floor((np.arange(n)+rng.random(n))*(p.hours*3600/n))
    df=pd.DataFrame({'job_id':eligible.index.to_numpy(),'arrival':rng.permutation(seconds)/3600})
    visible=eligible[['cpu','grp','req']]
    prior,estimates=_features(ds,p,df.copy(),visible,reports)
    df[['est','reserve','contract']]=estimates
    df=df.join(prior,validate='one_to_one')
    # Contract economics, deadline extension and independent tier stream mirror V6.
    draws=[np.random.default_rng([seed,SVC['class_stream'],int(j)]).random() for j in df.job_id]
    tier=np.searchsorted(np.cumsum(SVC['prob']),draws)
    def get(field):
        return np.asarray(SVC[field])[tier]
    df['tier']=get('names')
    df['customer']=df.contract*SVC['base_aud_per_h']*get('price')
    df['prev_due']=df.arrival+df.contract+get('wait')
    df['prev_hard']=df.prev_due+get('grace')
    df['due']=np.maximum(df.prev_due,df.arrival+df.hist_p90+get('wait'))
    df['hard']=df.due+get('grace')
    df['delay_penalty_rate']=df.customer*get('late')/get('grace')
    df['termination_penalty']=df.customer*get('termination')
    df['cpu']=eligible.cpu.to_numpy(dtype=int)
    df['gpu_type']=GPU[ds]
    df['gpu_count']=1
    _draw_fields(ds,seed,df)
    df['owner']=allocation(df,ds,p.meter_offset_h,seed)['equal'].to_numpy()
    # Only the environment receives actual. No duration enters a live feature function.
    df['actual']=eligible.y.to_numpy()/3600
    df=df.sort_values(['arrival','job_id']).reset_index(drop=True)
    if df.isna().any().any() or df.hard.max()>=p.hours+TAIL_H or not (df.hist_last_h<p.prior_h).all():
        raise ValueError('bad history episode')
    if p.meter_offset_h<WARM_H or p.meter_offset_h+p.hours+TAIL_H>p.label_end_h:
        raise ValueError('training power embargo')
    df.attrs.update(dataset=ds,split=split,seed=int(seed),offset=p.meter_offset_h,
                    hours=p.hours,tail=TAIL_H,source_cutoff_h=p.prior_h,
                    source_label_end_h=p.label_end_h,history_n=len(reports),
                    last_source_release_h=float(eligible.reported.max()/3600),
                    variant='pretest_D_published',truth_column='actual')
    return df,p.hours,p.meter_offset_h
