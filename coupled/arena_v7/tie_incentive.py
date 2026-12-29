"""Offline single-order expected margin under uniform tie breaking.
Only rounds with identical offers of 0.30 from two or more bidders.
Compare every participant, before drawing the winner, holding all other offers fixed.
"""
import pandas as pd
from .competition_audit import OUT, ROOT, read

def run():
    invitations=pd.read_parquet(OUT/'auctions.parquet').query('all_030 and arm=="llm"')
    rows=[]
    for path in sorted(ROOT.glob('*/*/*/llm')):
        m,_=read(path/'metrics.json')
        part=invitations[(invitations.window==m['window']) & (invitations.seed==m['seed'])]
        assert part.job_id.is_unique and part.multi_sold.all()
        q=pd.read_parquet(path/'quotes.parquet',columns='job_id dc public hours unit_price retention forecast_cost expected_margin'.split()).query('public').merge(part[['window','seed','job_id','n','budget']],on='job_id',validate='m:1')
        assert q.unit_price.eq(.30).all() and (q.groupby('job_id').size()==q.groupby('job_id').n.first()).all()
        assert (.30*q.hours<=q.budget+1.e-9).all()
        q['tie_ev']=q.expected_margin/q.n
        q['lower_ev']=.20*q.hours*q.retention-q.forecast_cost
        q['delta']=q.lower_ev-q.tie_ev
        q['profitable']=q.lower_ev.gt(1.e-9) & q.delta.gt(1.e-9)
        q.dc+=1
        rows.append(q)
    z=pd.concat(rows,ignore_index=True)
    z.to_parquet(OUT/'price_cut_before_draw.parquet',index=False)
    agg=z.groupby(['window','seed','job_id','n']).agg(any_gain=('profitable','any'),all_gain=('profitable','all'),delta=('delta','mean')).reset_index()
    assert len(agg)==len(invitations)
    print('rounds',len(agg),agg.any_gain.sum(),agg.all_gain.sum())
    print('choices',len(z),z.profitable.sum(),z.profitable.mean())
    print(z.groupby('n').agg({'profitable':['count','sum','mean'],'tie_ev':'mean','lower_ev':'mean','delta':'mean'}).round(4))
    print(agg.groupby('n').any_gain.agg(['size','sum']))
    print(agg.groupby('window').any_gain.agg(['size','sum']))
    print(z.query('n==4 and 3.9<hours<4.1 and profitable and window=="Kestrel W1"').head(1).to_string(index=False))
    agg.to_csv(OUT/'round_gain.csv',index=False)
if __name__=='__main__':run()
