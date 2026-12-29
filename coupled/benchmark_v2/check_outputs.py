"""Cross-check analysis files against the independently verified simulation logs."""
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from openpyxl import load_workbook
q=Path(__file__).resolve().parent
out=q/'results'
K=['dataset','offset','seed','method']
R=K+['round']
a=pd.read_csv(out/'rounds.csv')
c=pd.read_csv(out/'centers.csv')
assert len(a)==21600 and len(c)==86400
assert not a.duplicated(R).any() and not c.duplicated(R+['dc']).any()
def check(x,y):
    np.testing.assert_allclose(x.sort_index(),y.sort_index(),rtol=1e-9,atol=1e-7)
s=a[a.phase=='test'].set_index(R)
assert len(s)==10080
check(c.groupby(R).profit.sum(),a.set_index(R).profit)
check(a.groupby(K).profit.sum()/4,pd.read_csv(out/'per_run.csv').set_index(K).profit)
check(a.groupby(K).ontime_h.sum(),pd.read_csv(out/'arrival_cohorts.csv').groupby(K).eventual_ontime_h.sum())
b=pd.read_parquet(out/'quarters.parquet')
assert len(b)==86400
check(b.groupby(R).electricity.sum(),a.set_index(R).electricity)
e=pd.read_csv(out/'edges.csv')
p=s.reset_index().query("method=='P2P-CSM'").set_index(R)
assert len(e)==20160
check(e.groupby(R).trades.sum(),p.trades)
check(e.assign(v=e.assigned_h.abs()).groupby(R).v.sum(),p.assigned_h)
assert len(pd.read_csv(out/'trades.csv'))==p.trades.sum()
check(e.groupby(K).paid.sum(),a.query("method=='P2P-CSM'").groupby(K).sold.sum())
m=pd.read_parquet(out/'proposals.parquet')
check(m.groupby(R).size(),s.inner.where(s.index.get_level_values('method')=='NDANE',s.outer))
check(pd.read_parquet(out/'outer.parquet').groupby(R).size(),s.outer)
check(s.groupby(level=K).converged.sum(),pd.read_csv(out/'per_run.csv').set_index(K).converged)
assert len(pd.read_csv(out/'nonconverged.csv'))==int((s.converged==0).sum())
t=pd.read_csv(out/'hourly_pairs.csv')
pair=pd.read_csv(out/'paired.csv')
check(pd.read_csv(out/'center_trade_effect.csv').groupby('offset')['mean'].mean(),pair.query("left=='P2P-CSM' and right=='P2P-Local' and metric=='profit'").set_index('offset').delta)
assert len(t)==len(s) and len(pd.read_csv(out/'hourly_side_by_side.csv'))==3360
assert len(pd.read_parquet(out/'jobs.parquet'))==s.arrivals.sum()
with zipfile.ZipFile(q/'逐轮博弈.xlsx') as z:assert z.testzip() is None
wb=load_workbook(q/'逐轮博弈.xlsx',read_only=True,data_only=True)
assert len(wb.sheetnames)==11
wb.close()
assert (q/'dashboard.html').stat().st_size>5000000
pdf=(q/'D组逐轮图表.pdf').read_bytes()
assert pdf.startswith(b'%PDF') and pdf.strip().endswith(b'%%EOF')
print('PASS. test rounds',len(s),'including tail',len(a),'four-site rows',len(c),
      'plan updates',len(m),'trades',int(p.trades.sum()),'non-converged',len(s)-int(s.converged.sum()))
