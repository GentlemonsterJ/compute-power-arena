"""Export a reviewable order and the complete matched one-decision panel."""
from .stats import ROOT as R
import numpy as np
import pandas as pd

def main():
    root=R/'controlled/main/kestrel_552/103/raise/E01_dc1'
    def read(k):return pd.read_parquet(root/(k+'.parquet'))
    d=pd.read_parquet(R/'controlled/direct_history.parquet')
    x=d[(d.arm=='E01')&(d.window=='Kestrel W2')&(d.seed==103)&(d.target==1)]
    zz=x[(x.price==.29)&(x.shadow_price==.19)].sort_values('public_round').iloc[0]
    assert str(zz.job_id)=='23257' and zz.public_round==444
    r=R/'results'
    f=read('feedback')
    q=read('quotes')
    h=read('announcements')
    j=read('jobs')
    z=x.merge(q[(q.dc==0)&q.public][['job_id','forecast_bill','opportunity','forecast_cost','retention','hours','observed_win']],on='job_id',validate='1:1')
    z=z.merge(h[['job_id','winner','price','seq']].rename(columns={'price':'deal_price'}),on='job_id',validate='1:1')
    assert (z.seq==z.public_round).all()
    z.winner=z.winner.map(lambda n:'DC'+str(int(n)+1) if pd.notna(n) and n>=0 else '未成交')
    z.sort_values('public_round').to_csv(r/'DC1_after_switch.csv',index=False)
    a=q[q.job_id==zz.job_id]['job_id dc time hours unit_price start observed_win'.split()].merge(
        f[f.job_id==zz.job_id]['job_id dc settled paid energy_cost reward'.split()],on=['job_id','dc'],validate='1:1')
    assert list(a.sort_values('dc').unit_price)==[.29,.30,.30,.30]
    assert j[j.job_id==zz.job_id].iloc[0].status=='on_time'
    a['dc']+=1
    a['public_round']=zz.public_round
    a['shadow_price']=np.where(a.dc.eq(1),zz.shadow_price,np.nan)
    a.to_csv(r/'round444.csv',index=False)
    print(a.to_string(index=False))
if __name__=='__main__':main()
