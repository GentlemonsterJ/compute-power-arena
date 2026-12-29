"""End-to-end scenarios for the shared evaluation path."""
import subprocess
import numpy as np
import pandas as pd
import pytest
from src.metrics.five import evaluate, CENTER, SYSTEM


def simulate(tmp_path, jobs, policy='1000', horizon=100, slots=(2,1,1,1)):
    env=tmp_path/'env'
    env.write_text('0 3600 8 20 140 1 8\n'+''.join(f'1 {n} '+('160 '*8)+'\n' for n in slots))
    path=tmp_path/'jobs'
    out=tmp_path/'ledger'
    # jobs are (GPU count, actual length, estimated length)
    path.write_text(''.join(f'0 {g} 1 0 {pred} 30 60 20 40 5 15 70 {length}\n'
                            for g,length,pred in jobs))
    subprocess.run(['build/market',path,env,policy,'101',out,'--ledger',str(horizon)],check=True)
    a=pd.DataFrame({'row_id':range(len(jobs)),'job_id':range(len(jobs)),'gpu_count':[g for g,_,_ in jobs],
                    'arrival_time':0,'due_time':30})
    log=pd.read_csv(out)
    log['job_id']=a.job_id
    return a,log

def test_window_running_waiting_and_unawarded(tmp_path):
    a,b=simulate(tmp_path,[(2,150,10),(2,10,10),(3,10,10)])
    assert b.status.tolist()==['unfinished','unfinished','unawarded']
    assert b.attempts.tolist()==[1,1,2]
    assert b.penalty.tolist()==[70,70,0]
    assert b.revenue.tolist()==[20,20,0]
    assert b.gpu_seconds.tolist()==[200,0,0]
    cs,s=evaluate(a,b,[2,1,1,1],100)
    assert cs[0][CENTER[0]]==-100 and cs[0][CENTER[1]]==pytest.approx(200/3)
    assert cs[0][CENTER[2]]==100 and np.isnan(cs[1][CENTER[2]])
    assert cs[1][CENTER[1]]==0 and cs[1][CENTER[0]]==0
    assert s[SYSTEM[0]]==40 and s[SYSTEM[1]]==0 and s['not_started']==1
    b.loc[2,'status']='rejected'
    assert evaluate(a,b,[2,1,1,1],100)[1]==s

def test_due_deadline_and_cutoff_inclusive(tmp_path):
    for length,fine,success in [(30,0,100),(45,10,0),(60,15,0),(61,70,0),(100,70,0)]:
        a,b=simulate(tmp_path,[(2,length,10)])
        cs,s=evaluate(a,b,[2,1,1,1],100)
        assert s['unfinished']==0 and s[SYSTEM[1]]==success
        assert cs[0][CENTER[2]]==100-success and cs[0][CENTER[0]]==20-fine

def test_denominators_and_duplicates(tmp_path):
    a,b=simulate(tmp_path,[(2,10,10),(3,10,10)])
    cs,s=evaluate(a,b,[2,1,1,1],100)
    assert s[SYSTEM[1]]==cs[0][CENTER[1]]==50
    assert cs[0][CENTER[2]]==0
    cs,s=evaluate(a.iloc[:0],b.iloc[:0],[0,0,0,0],0)
    assert np.isnan(s[SYSTEM[0]]) and np.isnan(s[SYSTEM[1]])
    assert np.isnan(cs[0][CENTER[1]]) and np.isnan(cs[0][CENTER[2]])
    for broken in [b.iloc[:1],b.iloc[[0,0]],pd.concat([b,b])]:
        with pytest.raises(ValueError,match='duplicate'):
            evaluate(a,broken,[2,1,1,1],100)

def test_uniform_auction_deterministic_and_no_lookahead(tmp_path):
    a,b=simulate(tmp_path,[(1,10,10)],'coop_bid')
    assert b.revenue.iloc[0]==0
    pd.testing.assert_frame_equal(b,simulate(tmp_path,[(1,10,10)],'1111')[1])
    pd.testing.assert_frame_equal(b,simulate(tmp_path,[(1,10,10)],'coop_bid')[1])
    c=simulate(tmp_path,[(1,500,10)],'coop_bid')[1]
    cols=['winner','market_price','revenue']+[f'bid_dc{i}' for i in range(4)]
    pd.testing.assert_frame_equal(b[cols],c[cols])
    d=simulate(tmp_path,[(1,10,10)],'1000')[1]
    assert d.winner.iloc[0]==0 and d.revenue.iloc[0]==20
