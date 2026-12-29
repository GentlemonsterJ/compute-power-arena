"""Offline checks. Read outputs only, never reuse aggregate statistics as agent inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,json
import pandas as pd
import numpy as np
from .runner import HOM,OLD,digest,CONFIG

def compare_full(path):
    d=path.parent
    def read(name,fields):
        return pd.read_parquet(d/(name+'.parquet'),columns=fields.split(),use_threads=False)
    j=read('jobs','job_id public owner budget due hard status tier fine contract gpu_count customer').query('public')
    b=read('prebid','job_id dc time due hard reason n_samples late_per_hour termination')
    qfields='job_id dc time unit_price hours public cost_aud forecast_cost expected_fine expected_margin reference retention late_per_hour termination'
    arm=d.name
    if arm=='fp':qfields+=' fp_cost_type'
    q=read('quotes',qfields).query('public').copy()
    f=read('feedback','job_id dc paid credit reward won public').query('public')
    assert len(b)==4*len(j) and b['n_samples'].gt(0).all()
    assert len(q)==len(f)
    r=q.merge(b[b.reason=='quoted'],on=['job_id','dc'],validate='1:1',suffixes=['','_announcement'])
    assert len(r)==len(q)
    for name in ('time','late_per_hour','termination'):
        np.testing.assert_allclose(r[name],r[name+'_announcement'],rtol=0,atol=1e-10)
    np.testing.assert_allclose(r.reference,CONFIG['public_reference_aud_gpu_h'])
    np.testing.assert_allclose(r.forecast_cost,r.retention*r.cost_aud,atol=1e-8)
    np.testing.assert_allclose(r.expected_margin,r.unit_price*r.hours-r.expected_fine-r.forecast_cost,atol=1e-8)
    assert r.retention.gt(0).all()
    win=r.merge(f[f.won],on=['job_id','dc'],validate='1:1')
    assert len(win)==len(j.query('owner>=0'))
    out=win.merge(j,on='job_id',validate='1:1')
    assert (out.dc==out.owner).all() and (out.paid<=out.budget+1e-7).all()
    np.testing.assert_allclose(out.paid,out.unit_price*out.hours,atol=1e-9)
    np.testing.assert_allclose(out.credit,out.fine,atol=1e-9)
    cert=json.loads(path.read_text())
    return dict(window=cert['window'],seed=cert['seed'],arm=arm,layout=cert['layout'],
        bids=len(r),won=len(out),negative_cost=int((r.forecast_cost<0).sum()),
        negative_predicted=int((r.expected_margin<-1e-7).sum()),
        min_cost_type=int(np.isclose(r.fp_cost_type,.2).sum()) if arm=='fp' else np.nan,
        lost_money=int((out.reward<-1e-7).sum()),zero_price=int((out.unit_price==0).sum()),
        predicted_fine=out.expected_fine.sum(),actual_fine=out.fine.sum(),
        negative_if_won=int((out.expected_margin<-1e-7).sum()),failed=int((out.status=='terminated').sum()))

def verify(path):
    data=json.loads(path.read_text())
    assert data['verified'] and data['scaled_sla'] and data['public_signed']==data['verified_scaled_awards']
    if data['stage']!='settle':assert data['verified_assessments']==4*data['public_count']
    for n,sig in data['hashes'].items():assert digest(path.with_name(n+'.parquet'))==sig
    if data['stage']=='settle' and data['arm'] in ['park','fp']:
        base=OLD/'results'/Path(*path.parent.parts[-4:])
        for n in ('bids','orders','schedule','grid'):
            # Exact comparison, including all actions and delivery times.
            if digest(base/(n+'.parquet'))!=data['hashes'][n]:
                pd.testing.assert_frame_equal(pd.read_parquet(base/(n+'.parquet')),pd.read_parquet(path.with_name(n+'.parquet')),check_exact=True)
    return data

def main(root):
    output=root/'audit'
    output.mkdir(exist_ok=True)
    files=sorted(root.glob('*/*/*/*/*/verified.json'))
    assert len(files)==1500
    with ThreadPoolExecutor(6) as pool:
        v=pd.DataFrame(pool.map(verify,files))
        assert not any(root.glob('*/*/*/*/*/failure.log'))
        subset=[f for f in files if f.parts[-6]=='full' and f.parent.name in HOM]
        assert len(subset)==225
        q=pd.DataFrame(pool.map(compare_full,subset))
    v.drop(columns=['hashes','policies']).to_csv(output/'certificates.csv',index=False)
    q.to_csv(output/'risk_paths.csv',index=False)
    g=q.drop(columns=['seed','layout']).groupby(['window','arm']).mean()
    g2=g.reset_index()
    g2.window=g2.window.str.split().str[0]
    g=pd.concat((g,g2.groupby(['window','arm']).mean())).reset_index()
    for k in ('negative_cost','negative_predicted','min_cost_type','lost_money','zero_price','negative_if_won','failed'):
        den='bids' if k in ('negative_cost','negative_predicted','min_cost_type') else 'won'
        g[k+'_pct']=100*g[k]/g[den].replace(0,np.nan)
    g.to_csv(output/'risk_summary.csv',index=False)
    print('PASS',len(v),'paths,',v.public_signed.sum(),'awards,',int(v.verified_assessments.sum()),'disclosures, 150 settlement-only matches')
    print(v[['max_sla_term_error','max_public_fine_error','max_profit_error','max_bill_error']].max().to_string())
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('results',type=Path)
    main(cli.parse_args().results)
