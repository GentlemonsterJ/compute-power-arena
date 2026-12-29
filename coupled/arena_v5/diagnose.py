"""Ex-post matched cohort, optional participation and bill decompositions."""
import sys,json
from pathlib import Path
import pandas as pd
import numpy as np
from .analyze import W
from arena_v4.inputs import hardware
from arena_v4.run import digest

def diagnose(root):
    res=root/'results'
    x=pd.read_parquet(res/'trace.parquet')
    keys=['offset','seed','job_id']
    d=pd.read_csv(root/'prior'/'delay_cases.csv',dtype={'job_id':str}).query('offset==288')
    matched=d[keys].merge(x,on=keys,validate='1:m')
    matched['new_on']=matched.status.eq('on_time')
    matched['old_on']=matched.new_on & (matched.settled<=matched.prev_due)
    matched['started_now']=(matched.start==matched.arrival)
    assert len(d)==792 and (matched.groupby('arm').size()==792).all()
    matched.to_parquet(res/'matched792.parquet',index=False)
    m=matched.groupby('arm')[['new_on','old_on','started_now','fine']].sum()
    m.to_csv(res/'matched792.csv')
    print(m.round(4))
    sellers=pd.read_csv(root/'seller_runs'/'per_seed.csv')
    assert len(sellers)==80
    costs=[];order=[]
    for index,r in sellers.iterrows():
        off=int(r.offset);key=f'{r.dataset}_{off}/{r.seed}'
        target=int(r.dc)
        src=root/'runs'/key/'risk'
        alt=root/'seller_runs'/key/f'dc{target}'
        v=json.loads((alt/'verified.json').read_text())
        assert v['verified'] and all(digest(alt/name)==h for name,h in v['hashes'].items())
        def grid(folder):
            g=pd.read_parquet(folder/'grid.parquet').query('q>=0')
            return g[f'mw{target}'].values,g[f'price{target}'].values
        pa,ya=grid(src)
        pb,yb=grid(alt)
        load=.25*np.dot(pa-pb,(ya+yb)/2)
        price=.25*np.dot(ya-yb,(pa+pb)/2)
        assert abs(load+price-r.electricity)<1e-8
        js=pd.read_parquet(src/'jobs.parquet')
        hw=hardware(r.dataset,off)
        delta=hw[1][target-1]
        j=js.query('arrival>=0 and executor==@target-1 and outsourced').copy()
        cum=np.r_[0.,ya.cumsum()]*.25
        def E(t):
            u=4*t.values
            k=u.astype(int)
            return cum[k]+(u-k)*ya[k]*.25
        j['active_bill']=delta*j.gpu_count*(E(j.end)-E(j.start))
        # Break down realized - bid-time electricity (not gross bid) at fixed award.
        # The 24h historical forecast is repeated, exactly as in the seller's menu.
        prior=pd.read_parquet(src/'grid.parquet',columns=['q',f'published{target}']).set_index('q').iloc[:,0]
        def prior_bill(x,end):
            q=int(4*x.arrival)
            prices=prior.loc[q-96:q-1].to_numpy()
            assert len(prices)==96
            w=2.**(-np.arange(96)/4.)
            unit=w*prices[-1]+(1-w)*prices
            a=x.start*4;b=end*4
            k=np.arange(int(a),int(np.ceil(b)))
            return .25*delta*x.gpu_count*np.dot(np.minimum(k+1,b)-np.maximum(k,a),unit[(k-q)%96])
        j['expected_bill']=[prior_bill(z,z.start+z.est) for z in j.itertuples()]
        forecast_actual=np.array([prior_bill(z,z.end) for z in j.itertuples()])
        actual_forecast=delta*j.gpu_count*(E(j.start+j.est)-E(j.start))
        j['duration_delta']=.5*(forecast_actual-j.expected_bill+j.active_bill-actual_forecast)
        j['price_delta']=.5*(actual_forecast-j.expected_bill+j.active_bill-forecast_actual)
        np.testing.assert_allclose(j.expected_bill+j.duration_delta+j.price_delta,j.active_bill,atol=1e-9)
        j['invoice_margin']=j.payment-j.credit-j.active_bill
        j['offset']=off;j['seed']=r.seed;j['dc']=target
        j['sold_at_loss']=j.invoice_margin<-1e-9
        order.append(j[['job_id','offset','seed','dc','start','end','status','payment','credit','active_bill','invoice_margin','sold_at_loss','expected_bill','price_delta','duration_delta']])
        assert abs(j.payment.sum()-r.sold)<1e-7
        costs.append(dict(window=W[off],offset=off,dc=target,seed=r.seed,load_effect=load,
              price_effect=price,incremental_executed_bill=j.active_bill.sum(),
              invoice_margin=j.invoice_margin.sum(),loss_n=j.sold_at_loss.sum(),won=len(j)))
    detail=pd.concat(order)
    assert len(detail)==650 and detail[['offset','seed','job_id']].duplicated().sum()==0
    detail.to_csv(res/'seller_orders.csv',index=False)
    joined=sellers.merge(pd.DataFrame(costs),on=['offset','seed','dc'],validate='1:1')
    joined.to_csv(res/'participation.csv',index=False)
    vals=pd.DataFrame(costs).drop(columns='seed').groupby(['window','offset','dc']).mean().reset_index()
    avg=pd.read_csv(root/'seller_runs/mean.csv').merge(vals,on=['offset','dc'],validate='1:1')
    avg.to_csv(res/'participation_mean.csv',index=False)
    print(avg[['window','dc','won','sold','incremental_executed_bill','invoice_margin','load_effect','price_effect','fines','profit','lo','hi']].round(3).to_string(index=False))
    print(detail.groupby('offset')[['payment','active_bill','credit','invoice_margin','sold_at_loss']].sum())
    print(detail[['payment','credit','expected_bill','duration_delta','price_delta','active_bill','invoice_margin','sold_at_loss']].sum())
    print('PASS',len(detail),'matched invoices')
if __name__=='__main__':diagnose(Path(sys.argv[1]))
