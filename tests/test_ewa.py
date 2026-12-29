"""Black-box seller tests on a fully deterministic market, before trace replay."""
from pathlib import Path
import subprocess
import pandas as pd
import numpy as np
import pytest
from experiments.ewa import state_log,probabilities_at_decisions
BIN=Path('build/market_ewa')

def simulate(tmp_path,lengths,roles='E000',slots=(4,1,1,1),delta=0,forecasts=None,gpu=2):
    f=tmp_path
    if not BIN.exists():subprocess.run(['make','build/market_ewa'],check=True)
    (f/'env').write_text('0 3600 8 20 140 1 8\n'+''.join(f'1 {k} '+('160 '*8)+'\n' for k in slots))
    pred=forecasts or [5]*len(lengths)
    (f/'jobs').write_text(''.join(f'0 {gpu} 1 {i} {pred[i]} 30 60 20 40 5 15 70 {v}\n' for i,v in enumerate(lengths)))
    (f/'params').write_text(f'{roles} 0.9 0.8 {delta} 10 0 .01 .01 0 0 10 .1 .2 .3 .4 .5 .6 .7 .8 .9 1')
    subprocess.run([BIN,f/'jobs',f/'env','ewa','101',f/'out','--ledger','100',f/'params',f/'bin'],check=True)
    return pd.read_csv(f/'out'),state_log(f/'bin',delta)

def test_ewa_delayed_feedback_and_settlement(tmp_path):
    a,x=simulate(tmp_path,[45,9,180])
    assert list(x.row_id)==[1,0,2] and list(x.feedback_s)==[10,45,100]
    assert list(x.seen_updates)==[0,0,0] and list(x.realized)==[20,10,-50]
    assert x.cumulative.iloc[-1]==a.revenue.sum()-a.penalty.sum()==-20
    assert np.allclose(x.N,[1,1.9,2.71])
    assert np.allclose(probabilities_at_decisions(x,0),.1)
    assert list(a.status)==['late','on_time','unfinished']

def test_ewa_queued_unfinished_and_abstain(tmp_path):
    a,x=simulate(tmp_path,[200,10],slots=(2,1,1,1))
    assert np.isnan(a.start_s.iloc[1]) and x.cumulative.iloc[-1]==-100 and len(x)==2
    a,x=simulate(tmp_path,[10],forecasts=[100])
    assert x.empty and a.attempts.iloc[0]==2

def test_ewa_frozen_counterfactual_and_rng(tmp_path):
    a,x=simulate(tmp_path,[9,10],'EEEE',(4,4,4,4),.3)
    b,y=simulate(tmp_path,[80,200],'EEEE',(4,4,4,4),.3)
    cols=['dc','decision','bid','uniform','seen_updates','expected_penalty']+[f'alt{i}' for i in range(10)]
    pd.testing.assert_frame_equal(x[cols].sort_values(cols[:2]).reset_index(drop=True),y[cols].sort_values(cols[:2]).reset_index(drop=True))
    assert x[x.dc!=x.winner].realized.eq(0).all()
    assert x[x.dc!=x.winner].eval('feedback_s==bid_s').all()
    assert x.groupby('dc').first().N.eq(1).all()
    assert x[x.decision==1].uniform.nunique()==4
    r,t=simulate(tmp_path,[9],'EEEE',(4,4,4,4))
    assert np.array_equal(r.iloc[0][['winner','revenue','start_s','finish_s']],a.iloc[0][['winner','revenue','start_s','finish_s']])
    assert not any(k.startswith('alt') for k in t)
    _,z=simulate(tmp_path,[9,10],'EEEE',(4,4,4,4),.3)
    pd.testing.assert_frame_equal(z,x)
