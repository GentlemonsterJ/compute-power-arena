"""Black-box checks against the executable used for the experiments."""
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import pytest
from experiments.gpu import CFG, FIELDS, contracts
from src.data_adapter.prepare import prior_reports

def run(tmp_path,jobs,policy='1000',slots=(2,2,2,2),seed=101,step=0):
    env=tmp_path/'env'
    env.write_text(f'{step} 3600 8 20 140 1 8\n'+''.join(f'1 {n} '+('160 '*8)+'\n' for n in slots))
    inp=tmp_path/'jobs'
    inp.write_text(''.join(' '.join(map(str,j))+'\n' for j in jobs))
    log=tmp_path/'audit'
    out=subprocess.check_output(['build/market',inp,env,policy,str(seed),log],text=True)
    rows=[dict(zip(FIELDS,map(float,line.split(',')),strict=True)) for line in out.splitlines()]
    return rows,[line.split(',') for line in log.read_text().splitlines()]

def job(arr=0,gpu=1,length=10,forecast=10,due=30,dead=60):
    return [0,gpu,gpu,arr,forecast,due,dead,20,40,5,15,70,length]

def test_settlement_and_energy(tmp_path):
    rows,log=run(tmp_path,[job(length=45)])
    a=rows[0]
    assert a['won']==1 and a['ontime']==0 and a['penalties']==10 and a['revenue']==20
    assert a['used']==pytest.approx(160*45/3600) and a['busy']==45
    assert sum(x['used'] for x in rows)==a['used']
    rows,_=run(tmp_path,[job(length=61)])
    assert rows[0]['late_dead']==1 and rows[0]['penalties']==70
    rows,_=run(tmp_path,[job(length=10)],policy='1111')
    assert sum(x['revenue'] for x in rows)==0

def test_single_bid(tmp_path):
    rows,_=run(tmp_path,[job(gpu=2)],'1111',slots=(1,2,1,1))
    assert rows[1]['won']==1 and rows[1]['revenue']==20

def test_no_bid_and_expiry(tmp_path):
    rows,log=run(tmp_path,[job(gpu=3,due=7200,dead=7201)])
    assert sum(x['won'] for x in rows)==0
    assert [float(line[2]) for line in log]==[0,3600,7200]
    assert all(line[3]=='-1' for line in log)

def test_retry_at_price_increase(tmp_path):
    jobs=[job(forecast=5800,due=4000,dead=10000)]
    jobs[0][8:11]=[100,25,28]
    rows,log=run(tmp_path,jobs)
    assert log[0][3]=='-1' and log[1][3]=='0'
    assert rows[0]['retries']==1 and rows[0]['revenue']==pytest.approx(92)

def test_capacity_gang_and_cpu(tmp_path):
    rows,log=run(tmp_path,[job(gpu=2,length=15),job(gpu=2,length=4)],slots=(3,1,1,1))
    starts=[line for line in log if line[0]=='run']
    assert [float(s[2]) for s in starts]==[0,15]
    assert all(s[7:9]==['2','1'] for s in starts)
    assert rows[0]['busy']==38
    jobs=[job(),job()]
    for j in jobs:j[2]=14
    rows,log=run(tmp_path,jobs,slots=(2,1,1,1))
    assert rows[0]['wait_sum']==10

def test_no_future_in_bids(tmp_path):
    # The first job is still running in both worlds at t=5. Its actual end and
    # the second job's actual service time must not change either quote.
    def quotes(a,b):
        _,log=run(tmp_path,[job(length=a),job(arr=5,length=b)],slots=(1,1,1,1))
        return [x for x in log if x[0]=='bid']
    assert quotes(6,100)==quotes(400,5)

def test_history_observation_boundary():
    d=pd.DataFrame(dict(arrival_time=[0,5,11,100],actual_runtime=[10,200,400,20],gpu_type=['A']*4,gpu_count=[1]*4))
    cfg=dict(CFG['history'],min_samples=1,report_delay_s=0)
    pred=prior_reports(d,cfg)
    assert pred==[3600,3600,10,10]
    d.loc[3,'actual_runtime']=500
    assert pred==prior_reports(d,cfg)

def test_contract_blind_to_outcomes():
    d=pd.DataFrame(dict(arrival_time=[3,4],requested_runtime=[200,300],actual_runtime=[1,1]))
    c=contracts(d,101,CFG['contract'])
    d.actual_runtime=[90000,20]; d['wait_s']=100; d['end_time']=10**6
    assert c.equals(contracts(d,101,CFG['contract']))
    assert (c.deadline>c.due_time).all() and (c.due_time>d.requested_runtime+d.arrival_time).all()

def test_grid_and_determinism(tmp_path):
    jobs=[job(arr=1,due=9000,dead=11000)]
    r=run(tmp_path,jobs,step=3600)
    assert r==run(tmp_path,jobs,step=3600)
    assert r[0][0]['busy']==3600 and r[0][0]['wait_sum']==3599

def test_identical_dispatch_coop_and_all_aggressive(tmp_path):
    jobs=[job(arr=k,due=k+40,dead=k+70) for k in range(50)]
    a,_=run(tmp_path,jobs,'coop')
    b,_=run(tmp_path,jobs,'1111')
    assert [x['won'] for x in a]==[x['won'] for x in b]
    assert [x['busy'] for x in a]==[x['busy'] for x in b]
    assert sum(x['revenue'] for x in a)>sum(x['revenue'] for x in b)
