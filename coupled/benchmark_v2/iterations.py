"""Replay a frozen plan, record first-hour proposals without changing the solvers.
Uses CPython's read-only tracing API only at the iteration log points. No order outcomes
or physical readings are input to the solvers. Check against every original residual."""
import inspect,json,sys,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from run import ROOT,paths,folder,ident,checksum
from planner import plan
from gridbench import Grid,gs,coordinate
from execute import hardware
from gather import out
def at(fn,pattern):
    lines,start=inspect.getsourcelines(fn)
    (idx,)=[i for i,l in enumerate(lines) if l.strip().startswith(pattern)]
    return fn.__code__,start+idx
POINTS=dict([at(plan,'it.append('),at(Grid._gs,'hist.append(diff)'),at(gs,'history.append(diff)')])
def collect(t):
    f=folder(ROOT/'runs',t)
    info=json.loads((f/'done.json').read_text())
    assert checksum(t)==info['hash']
    hw=hardware(t[0],sum(info['cap']));g=Grid(*hw)
    with np.load(f/'plans.npz') as a:
        p={k:a[k] for k in ['book','expected_old','forecast_input','forecast_demand','forecast_price','x','w','price','inner','outer','lam','shift','ok']}
    with np.load(f/'iterations.npz') as a:
        hist=a['hist']
        inner=a['inner_trace']
    a0=b0=0
    nd=t[-1]=='NDANE'
    samples=[]
    def on_line(frame,event,arg):
        if event=='line' and frame.f_lineno==POINTS[frame.f_code]:
            l=frame.f_locals
            if nd:
                samples.append((r+1,l['k']+1,l['diff'],*l['x'][0],*l['x'][1]))
            else:
                samples.append((r+1,l['j']+1,l['err'],*l['new'][0],*l['rate'][0],*l['z'][0],*l['w'][0],*l['pp'][0]))
        return on_line
    def on_frame(frame,event,arg):
        if event=='call' and frame.f_code in POINTS:return on_line
    before=sys.gettrace()
    for r in range(168):
        try:
            sys.settrace(on_frame)
            q=plan(t[-1],g,hw,*[p[k][r] for k in ['forecast_input','book','expected_old','forecast_demand','forecast_price']])
        finally:
            sys.settrace(before)
        for k in ['x','w','price','inner','outer','lam','shift','ok']:
            np.testing.assert_array_equal(q[k],p[k][r])
        np.testing.assert_array_equal(q['hist'],hist[a0:a0+q['outer'],1:])
        np.testing.assert_array_equal(q['inner_trace'],inner[b0:b0+q['inner'],1:])
        a0+=q['outer'];b0+=q['inner']
        np.testing.assert_array_equal(np.array(samples[-1][3:7]),q['x'][0])
        if nd:assert q['outer']==1
    assert a0==len(hist) and b0==len(inner)
    cols=['round','sweep','delta_mw']+['mw_dc'+str(i) for i in range(1,5)]
    if nd:cols+=['next_mw_dc'+str(i) for i in range(1,5)]
    else:
        cols+=[x+str(i) for x in ['lmp_dc','shift_h_dc'] for i in range(1,5)]
        cols+=[x+str(i)+str(j) for x in ['signed_h_','mu_'] for i in range(1,5) for j in range(i+1,5)]
    d=pd.DataFrame(samples,columns=cols)
    d[['round','sweep']]=d[['round','sweep']].astype(int)
    check=inner if nd else hist
    assert len(d)==len(check)
    np.testing.assert_array_equal(d.delta_mw,check[:,3])
    for key,z in list(ident(t).items())[::-1]:d.insert(0,key,z)
    return d
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS','12'))) as pool:
        frames=[]
        for i,df in enumerate(pool.map(collect,paths())):
            frames.append(df);print(i+1,df.iloc[0,:4].tolist(),len(df),flush=True)
    table=pd.concat(frames,ignore_index=True)
    table.to_parquet(out/'proposals.parquet',index=False)
    print('Exact replay OK',len(table))
