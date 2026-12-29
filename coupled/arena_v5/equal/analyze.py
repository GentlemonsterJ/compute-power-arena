"""Offline paired analysis, AUD. All reported site numbers are 1-based."""
from concurrent.futures import ProcessPoolExecutor
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from arena_v4.run import digest
from arena_v5.analyze import W
from .experiment import SCHEMES,ACTIONS

def one(item):
    root,d,o,s=item
    cases=[]; sites=[]; pairs=[]; matched=0
    part=f'{d}_{o}/{s}'
    frozen=None
    own=pd.read_parquet(root/'original'/part/'allocations.parquet').set_index('job_id')
    for scheme in SCHEMES:
        key=dict(window=W[o],allocation=scheme,seed=s)
        ledgers={}
        for a in ACTIONS:
            p=root/scheme/part/a
            audit=json.loads((p/'verified.json').read_text())
            assert audit['verified'] and len(audit['hashes'])==8
            for name,h in audit['hashes'].items():assert digest(p/name)==h
            matched+=audit['matched_archive_tables']
            def read(k):return pd.read_parquet(p/(k+'.parquet'))
            full=read('jobs').sort_values('job_id').reset_index(drop=True)
            np.testing.assert_array_equal(own.loc[full.job_id,scheme],full.owner)
            ident=full[['job_id','arrival','est','reserve','contract','actual','due','hard','customer','delay_penalty_rate',
                        'termination_penalty','input_data_size','output_data_size','transferable','tier','cpu','gpu_count','gpu_type']]
            if frozen is None:frozen=ident
            else:pd.testing.assert_frame_equal(ident,frozen,check_exact=True)
            j=full.query('arrival>=0').reset_index(drop=True)
            orders=read('orders').query('time>=0').sort_values('job_id').reset_index(drop=True)
            assert j.job_id.equals(orders.job_id)
            if scheme=='equal':assert np.ptp(np.bincount(j.owner,minlength=4))<=1
            time=read('grid').query('0<=q<672')
            assert len(time)==672
            c=read('centers').sort_values('dc').set_index('dc')
            assert np.isclose(c.profit.sum(),j.customer.sum()-c.electricity.sum()-j.fine.sum()-j.transfer.sum()-j.auction.sum())
            weight=j.actual*j.gpu_count
            good=j.status.eq('on_time')
            busy=time[[f'busy_h{i}' for i in range(1,5)]].sum().to_numpy()
            cases.append(dict(**key,action=a,jobs=len(j),gpu_h=weight.sum(),profit=c.profit.mean(),profit_total=c.profit.sum(),
                              coverage=100*weight[good].sum()/weight.sum(),ontime=100*good.mean(),gpu_util=100*busy.sum()/(168*c.gpus.sum()),
                              trades=j.outsourced.sum(),ask=orders.ask.sum(),multi=orders.valid.ge(2).sum(),fines=c.fines.sum(),
                              electricity=c.electricity.sum(),transfer=c.transfer.sum(),auction=c.auction.sum()))
            for i,row in c.iterrows():
                home=j.owner==i
                sales=j.outsourced & (j.executor==i)
                purchases=j.outsourced & home
                sites.append(dict(**key,action=a,dc=i+1,orders=home.sum(),gpu_h=weight[home].sum(),pressure=100*weight[home].sum()/(168*row.gpus),
                                  gpu_util=100*busy[i]/(168*row.gpus),coverage=100*weight[home & good].sum()/weight[home].sum(),
                                  buy_orders=purchases.sum(),sell_orders=sales.sum(),buy_gpu_h=weight[purchases].sum(),
                                  sell_gpu_h=weight[sales].sum(),**row.to_dict()))
            ledgers[a]=c
        op=ledgers['risk']; local=ledgers['risk_local']
        for i in range(4):
            out=ledgers[f'dc{i+1}']
            dif=out-op
            own_delta=dif.loc[i]
            delta=own_delta.profit
            assert np.isclose(delta,own_delta.sold+own_delta.credit_in-own_delta[['bought','fines','electricity','transfer','auction','credit_out']].sum())
            pairs.append(dict(**key,dc=i+1,local=local.profit[i],open=op.profit[i],exit=out.profit[i],
                              opening=op.profit[i]-local.profit[i],exit_self=delta,exit_other=dif.profit.sum()-delta,
                              exit_total=dif.profit.sum(),fine_saved=-own_delta.fines,power_saved=-own_delta.electricity,
                              sales_change=own_delta.sold,net_credit_change=own_delta.credit_in-own_delta.credit_out,
                              outsourcing_saved=-own_delta.bought-own_delta.transfer-own_delta.auction))
    assert matched==48
    return cases,sites,pairs

def summarize(data,keys,values):
    g=data.groupby(keys,sort=False)
    assert g.seed.nunique().eq(5).all() and g.size().eq(5).all()
    part=[]
    for col in values:
        mu=g[col].mean();sd=g[col].std()
        err=sd*t.ppf(.975,4)/np.sqrt(5)
        part.append(pd.DataFrame({col:mu,col+'_sd':sd,col+'_lo':mu-err,col+'_hi':mu+err,col+'_positive':g[col].apply(lambda x:(x>1e-7).sum())}))
    return pd.concat(part,axis=1).reset_index()

def main(src,out):
    cfg=json.loads((src/'config.json').read_text())['configs']['risk']
    assert cfg['hours']==168 and cfg['seeds']==[101,102,103,104,105]
    tasks=[(src,d,o,s) for d,offs in cfg['windows'].items() for o in offs for s in cfg['seeds']]
    with ProcessPoolExecutor(10) as pool:res=list(pool.map(one,tasks))
    market,site,delta=[pd.DataFrame([r for pack in res for r in pack[k]]) for k in range(3)]
    key=['window','allocation','seed']
    mf=market.set_index(key+['action'])
    dif=(mf.xs('risk',level='action')-mf.xs('risk_local',level='action')).reset_index()
    diff=delta.set_index(['window','seed','dc','allocation'])
    dd=(diff.xs('equal',level='allocation')-diff.xs('original',level='allocation')).reset_index()
    m=dif.set_index(['window','seed','allocation'])
    mm=(m.xs('equal',level='allocation')-m.xs('original',level='allocation')).reset_index()
    mk=['profit','coverage','ontime','gpu_util','trades','ask','multi','fines','electricity','transfer','auction','profit_total']
    dk=['opening','exit_self','exit_other','exit_total','fine_saved','power_saved','sales_change','net_credit_change','outsourcing_saved','local','open','exit']
    frame={'market':summarize(market,key[:2]+['action'],mk),'opening':summarize(dif,key[:2],mk),
           'seller':summarize(delta,key[:2]+['dc'],dk),'ownership_effect':summarize(dd,['window','dc'],dk[:4]),
           'market_effect':summarize(mm,['window'],mk),
           'centers':site.drop(columns='seed').groupby(key[:2]+['action','dc'],sort=False).mean().reset_index(),
           'market_seeds':market,'center_seeds':site,'seller_seeds':delta,'opening_seeds':dif}
    out.mkdir(parents=True,exist_ok=False)
    for k,v in frame.items():v.to_csv(out/f'{k}.csv',index=False)
    print('PASS',len(market),'paths, 960 matched archive tables')
    print(frame['opening'][['window','allocation','profit','profit_lo','profit_hi','trades','coverage']].round(2).to_string(index=False))
    print(frame['seller'].query("window=='Kestrel W1'")[['allocation','dc','opening','exit_self','exit_self_lo','exit_self_hi','exit_self_positive','exit_total']].round(2).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
