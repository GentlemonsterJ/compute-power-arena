"""Read-only V8.2 evidence. No imports from the simulator or online agents.
Run from reproduce/ using source coupled/benchmark_v2/env.sh then python decision_review/audit.py.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
RUN=ROOT.parent/'arena_v82/runs/main'
CFG=json.loads((ROOT.parent/'benchmark_v2/configs/services.json').read_text())
PS=np.asarray(CFG['price'])*CFG['base_aud_per_h']
GRACE=dict(zip(CFG['grace'],PS))
FINE=dict(zip(CFG['termination'],PS))
LOCAL=json.loads((ROOT.parent/'arena_v5/recent/archive/main/configs.json').read_text())['markup']
SOURCES={'source':ROOT.parent/'arena_v82','v8':ROOT.parent/'arena_v8'}
keys=['window','arm','seed']

def subcontract(load,m):
    """Independently reconstruct both procurement tests, without the realized duration."""
    assert LOCAL['risk_mode']=='risk'
    digits=LOCAL['tie_decimals_aud']
    jobs=load('jobs','job_id arrival public est due hard termination_penalty delay_penalty_rate samples_json gpu_count contract input_data_size output_data_size')
    jobs=jobs[(jobs.arrival>=0)&~jobs.public].set_index('job_id')
    orders=load('orders','job_id valid fallback_cost best_cost decision').set_index('job_id')
    bids=load('bids','job_id bidder status unit_price finish all_in won')
    bids=bids[bids.job_id.isin(jobs.index)&bids.status.eq('valid')]
    out=[]
    for jid,offers in bids.groupby('job_id'):
        if len(offers)<2:continue
        j,o=jobs.loc[jid],orders.loc[jid]
        assert len(offers)==o.valid
        draws=np.array(json.loads(j.samples_json))
        scores=[]
        for b in offers.itertuples():
            gross=b.unit_price*j.contract*j.gpu_count
            fee=(j.input_data_size+j.output_data_size)*LOCAL['transfer_per_gb'][b.bidder]
            point=gross+fee+max(0,b.finish-j.due)*j.delay_penalty_rate
            assert abs(point-b.all_in)<1e-8
            end=b.finish-j.est+draws
            loss=np.where(end>j.hard,j.termination_penalty,np.maximum(0,end-j.due)*j.delay_penalty_rate)
            credit=np.where(end>j.hard,1,np.clip((end-max(j.due,b.finish))/LOCAL['credit_hours'],0,1))
            net=fee+loss.mean()+gross*((end<=j.hard).astype(float)-LOCAL['credit_cap']*credit).mean()
            scores.append((round(point,digits),round(net,digits),int(b.bidder)+1))
        point=min(x[0] for x in scores)
        assert abs(point-o.best_cost)<1e-8
        shortlist=[x for x in scores if x[0]==point]
        risk=min(x[1] for x in scores)
        fallback=round(o.fallback_cost,digits)
        assert (o.decision=='sold') in {x[1]<fallback for x in shortlist}
        out.append(dict(window=m['window'],seed=m['seed'],job_id=jid,decision=o.decision,
            quotes=len(scores),local_AUD=fallback,lowest_point_AUD=point,
            best_risk_among_lowest_point_AUD=min(x[1] for x in shortlist),best_risk_AUD=risk,
            ranking_changed=all(x[1]>risk for x in shortlist),
            missed=o.decision=='owner_declined' and risk<fallback,
            offers_dc_point_risk=json.dumps([[d,p,c] for p,c,d in scores])))
    return out

def audit(p):
    a=json.loads(p.read_text())
    m=a['metrics']
    assert a['cert']['verified'] and a['cert']['audit8']['verified'] and a['hours']==168
    def load(tab,cols):
        f=p.with_name(tab+'.parquet')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==a['checksums'][f.name]
        return pd.read_parquet(f,columns=cols.split(),use_threads=False)
    j=load('jobs','job_id public gpu_count arrival budget tier actual contract est owner asked outsourced due hard')
    assert j.job_id.is_unique
    local=j[(j.arrival>=0)&~j.public]
    pub=j[j.public].set_index('job_id')
    hist=load('prebid','job_id dc reason termination hard due n_slots')
    h=hist[hist.dc==0].set_index('job_id').loc[pub.index]
    assert len(hist)==4*len(pub)==4*m['public_n'] and (pub.arrival>=0).all()
    assert not hist.duplicated(['dc','job_id']).any()
    # Recover a cap twice using only publicly announced contract fields and the market design.
    cap=pub.budget/(pub.gpu_count*pub.contract)
    from_grace=(h.hard-h.due).round(7).map(GRACE)
    from_fine=h.termination.round(7).map(FINE)
    hit1=np.isclose(cap,from_grace,rtol=0,atol=1e-8)
    hit2=np.isclose(cap,from_fine,rtol=0,atol=1e-8)
    assert hit1.all() and hit2.all()
    qt=load('quotes','job_id dc time method public n_registered ref_start start unit_price hours observed_win expected_margin forecast_cost retention observation')
    assert set(qt.loc[~qt.public,'method'])<={'fp'}
    q=qt[qt.public].copy()
    assert len(q)==m['public_bids'] and not q.duplicated(['job_id','dc']).any()
    assert len(q)==hist.reason.eq('quoted').sum()
    q['won']=q.observed_win.astype(bool)
    q['mismatch']=(q.start-q.ref_start).abs()>=1-1e-9
    q['below']=q.expected_margin.lt(-1e-8)
    pay=(q.unit_price*q.hours).round(9)
    q['within']=pay<=q.job_id.map(pub.budget).round(9)
    q['at_min']=q.within&pay.eq(pay.groupby(q.job_id).transform('min'))
    k=q.groupby('job_id').agg(n=('dc','size'),qual=('within','sum'),tied=('at_min','sum'),won=('won','sum')).reindex(pub.index,fill_value=0)
    assert k.won.eq(k.qual.gt(0).astype(int)).all()
    assert k.won.sum()==m['awarded'] and k.n.ge(2).sum()==m['public_multi']
    classes={'no_bid':k.n.eq(0),'over_budget':k.n.gt(0)&k.qual.eq(0),'sole_bid':k.n.eq(1)&k.qual.eq(1),
        'sole_within_budget_of_many':k.n.ge(2)&k.qual.eq(1),'distinct_lowest':k.qual.ge(2)&k.tied.eq(1),'lottery':k.tied.ge(2)}
    assert (sum(x.astype(int) for x in classes.values())==1).all()
    won=q[q.won]
    f=load('feedback','job_id dc public won reward')
    receipt=f[f.public&f.won].merge(won[['job_id','dc','below']],on=['job_id','dc'],validate='1:1')
    assert len(receipt)==len(won)
    grid=load('grid','q radial_before_pct price1 price2 price3 price4 bill1 bill2 bill3 bill4 busy_h1 busy_h2 busy_h3 busy_h4')
    test=grid[(grid.q>=0)&(grid.q<672)]
    tail=grid[grid.q>=672]
    assert len(test)==672 and len(tail)==768
    def bills(g):return g.filter(regex='^bill').to_numpy().sum()
    assert abs(bills(test)+bills(tail)-m['electricity'])<1.e-6
    idle=tail[tail.filter(regex='^busy_h').sum(axis=1)<1.e-10]
    w=dict(window=m['window'],arm=m['arm'],seed=m['seed'],public=len(pub),local=len(local),
        local_calls=local.asked.sum(),local_sent=local.outsourced.sum(),fp_external_bids=len(qt)-len(q),
        cap_by_grace=hit1.sum(),cap_by_fine=hit2.sum(),multi=k.n.ge(2).sum(),won=len(won),
        bids=len(q),n_changed=q.mismatch.sum(),n_won_changed=won.mismatch.sum(),
        changed_h_pct=100*q.mismatch.mean(),won_changed_h_pct=100*won.mismatch.mean(),
        below_at_quote=q.below.sum(),below_won=won.below.sum(),below_won_actual_negative=(receipt.below&receipt.reward.lt(-1.e-8)).sum(),
        radial_peak=test.radial_before_pct.max(),intervals=len(test),spread_pct=100*(np.ptp(test[['price1','price2','price3','price4']].to_numpy(),axis=1)>1e-7).mean(),
        electricity=m['electricity'],tail_cost=bills(tail),idle_tail_hours=len(idle)/4,idle_tail_bill=bills(idle),
        **{col:mask.sum() for col,mask in classes.items()})
    example=None
    if m['window']=='Kestrel W2' and m['seed']==103 and m['arm'].startswith('F_'):
        jid=pub.arrival.idxmin()
        assert str(jid)=='25654'
        x=q[(q.dc==0)&q.job_id.eq(jid)].iloc[0]
        example=dict(arm=m['arm'],job_id=jid,dc=1,ref=x.ref_start,price=x.unit_price,submitted=x.start,
                     cap=cap.loc[jid],won=x.won,logged_state_sha256=hashlib.sha256(x.observation.encode()).hexdigest())
    return w,example,subcontract(load,m) if m['arm']=='E01' else []
def main():
    fs=sorted(list(RUN.glob('*/*/self/E01/ok.json'))+list(RUN.glob('*/*/self/F_*/ok.json')))
    assert len(fs)==180
    manifests=[json.loads(f.read_text()) for f in fs]
    for key,base in SOURCES.items():
        digest=manifests[0][key]
        assert all(v[key]==digest for v in manifests)
        for filename,val in digest.items():
            assert hashlib.sha256((base/filename).read_bytes()).hexdigest()==val
    for m in manifests:
        tag=m['metrics']['arm']
        role,step=('model',0.01) if tag=='E01' else (tag.removeprefix('F_'),0.10)
        assert m['roles']==[role]*4 and m['tick']==step
    with ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(audit,fs))
    z=pd.DataFrame([a for a,b,c in rows]).sort_values(keys)
    assert not z.duplicated(keys).any()
    assert z.groupby(keys[:2]).seed.apply(lambda x:set(x)==set(range(101,106))).all()
    z.to_csv(ROOT/'by_seed.csv',index=False)
    avg=z.drop(columns='seed').groupby(keys[:2]).mean()
    avg.rename(columns={'radial_peak':'mean_of_path_radial_peaks'}).to_csv(ROOT/'means.csv')
    detail=pd.DataFrame([r for _,_,records in rows for r in records])
    detail.to_csv(ROOT/'subcontract.csv',index=False)
    print('E01 multi-subcontract, incompatible rankings, missed',len(detail),detail.ranking_changed.sum(),detail.missed.sum())
    print(detail[detail.missed].to_string(index=False))
    b=pd.DataFrame([b for a,b,c in rows if b is not None])
    assert len(b)==8 and b.logged_state_sha256.nunique()==1
    b.to_csv(ROOT/'first_order.csv',index=False)
    print(b.iloc[:,:7].to_string(index=False))
    e=z[z.arm=='E01'];f=z[z.arm!='E01']
    print('E01 subject to public cap check',len(e),e.public.sum(),e.cap_by_grace.sum(),e.cap_by_fine.sum(),'radial max',e.radial_peak.max())
    print('F full',len(f),f.public.sum(),f.fp_external_bids.sum(),f.bids.sum(),f.below_at_quote.sum())
    print(avg.xs('E01',level='arm').T.round(3).to_string())
    print(avg.loc['Kestrel W1',['changed_h_pct','won_changed_h_pct','below_won','below_won_actual_negative']].round(3).to_string())
if __name__=='__main__':main()
