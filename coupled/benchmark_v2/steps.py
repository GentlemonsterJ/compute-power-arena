"""Independent rolling replays. State is persisted at every committed decision boundary."""
import numpy as np
import pandas as pd
from execute import Scheduler,C,ROOT,hardware,power_data,predict_past,plan
from gridbench import Grid
import time
def run(ds,off,seed,method,N):
    inp=ROOT/'inputs'
    win=pd.read_csv(inp/'windows.csv')
    n=int(win[(win.dataset==ds)&(win.offset==off)].iloc[0].gpu_total)
    hw=hardware(ds,n)
    grid=Grid(*hw)
    data=pd.read_parquet(inp/f'{ds}_{off}_{seed}.parquet')
    df=data.loc[data.arrival<N]
    assert df.hard.max()<N+C['tail']
    s=Scheduler(df,hw);results=[]; demands=power_data()
    for t in range(-C['warm'],N+C['tail']):
        s.tick(t,True)
        if t<0 or t>=N:
            s.hour(t,None)
            continue
        book,work=s.book(t)
        demand,price=demands[(off+t-24)*4:(off+t)*4].reshape(24,4,2).mean(1).T
        tic=time.perf_counter()
        forecast_input=predict_past(s.hist,t)
        r=plan(method,grid,hw,forecast_input,book,work,demand,price)
        r['solver_s']=time.perf_counter()-tic
        r['forecast_input']=forecast_input
        r['assigned']=s.hour(t,r)
        results.append(r)
    j=s.output()
    assert np.isfinite(j.settled).all()
    return hw,grid,j,results
if __name__=='__main__':
    for ds,off in [('kestrel',288),('alibaba',2160)]:
        for method in C['methods']:
            st=time.perf_counter()
            hw,g,j,rr=run(ds,off,101,method,12)
            print(ds,off,method,'jobs',len(j),'trades',j.outsourced.sum(),'ok',sum(r['ok'] for r in rr),'outer',sum(r['outer'] for r in rr),'inner',sum(r['inner'] for r in rr),'elapsed',time.perf_counter()-st,flush=True)
