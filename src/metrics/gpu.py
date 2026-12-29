import pandas as pd
import numpy as np

def compute(df,envs):
    df=df.copy()
    # A common horizon, including the last completion, across seeds and policies per case.
    df['hours']=np.ceil(df.groupby('case')['last'].transform('max')/3600)
    for case,(resources,power) in envs.items():
        for i,row in enumerate(resources):
            sel=df.case.eq(case)&df.dc.eq(i)
            if not sel.any(): continue
            n=int(df.loc[sel,'hours'].iloc[0])
            available=power[i][:n].sum()
            df.loc[sel,'available']=row['installed']*available
            df.loc[sel,'local_wh']=row['reserved']*available
            df.loc[sel,'gpu']=row['installed']
            df.loc[sel,'reserve']=row['reserved']
    assert (df.used+df.local_wh<=df.available+1e-4).all()
    assert (df.busy<=3600*df.hours*(df.gpu-df.reserve)+1e-4).all()
    assert (df.window_busy<=df.window*(df.gpu-df.reserve)+1e-4).all()
    df['scope']='DC'+df.dc.astype(str)
    keys=['trace','case','policy','seed']
    const=['hours','window','submitted']
    g=df.groupby(keys)
    df['total_won']=g.won.transform('sum')
    sums='won ontime late_dead multiple zero retries revenue penalties slowdown_sum used busy window_busy wait_sum estimate_penalty available local_wh gpu reserve'.split()
    agg=g[sums].sum().join(g[const].first())
    agg['Jain']=agg.won**2/(4*df.assign(sq=df.won**2).groupby(keys).sq.sum())
    agg['total_won']=agg.won
    agg['scope']='system'
    m=pd.concat([df,agg.reset_index()],ignore_index=True)
    won=m.won.replace(0,np.nan)
    m['Tasks']=100*m.won/m.submitted
    m['Services']=m['Service']=np.nan
    m['Before Due']=100*m.ontime/won
    m['Slowdown']=m.slowdown_sum/won
    m['Benefits']=m.revenue-m.penalties
    m['Energy Wasted']=100*(1-(m.used+m.local_wh)/m.available)
    m['Ratio']=m.Benefits/m.available
    m['GPU Utilization']=100*m.busy/(3600*m.hours*m.gpu)
    m['Window GPU Utilization']=100*m.window_busy/(m.gpu*m.window)
    m['Task Completion Rate']=100*m.won/m.submitted
    m['Market Share']=100*m.won/m.total_won.replace(0,np.nan)
    m.loc[m.scope=='system','Market Share']=np.nan
    m['Average Winning Price']=m.revenue/won
    m['SLA Violation']=100-m['Before Due']
    m['Deadline Miss']=100*m.late_dead/won
    m['Multi Bid']=100*m.multiple/won
    m['Zero Price']=100*m.zero/won
    m['Mean Wait']=m.wait_sum/won
    m['On time submitted']=100*m.ontime/m.submitted
    assert m['Energy Wasted'].between(-1e-6,100.000001).all()
    return m
