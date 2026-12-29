"""Additional post-run diagnostics. Never imported by the decision code."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,hashlib,json
import pandas as pd
import numpy as np
from .decstream import audit_path
from .report import NEW,OLD,REFERENCE,PATH

BASE=Path(__file__).parent.resolve()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def inspect(pair):
    arm,folder=pair
    rec=json.loads((folder/'verified.json').read_text())
    assert rec['verified'] and rec['paired_inputs'] and rec['public_signed']==rec['verified_public_wins']
    for name,h in rec['hashes'].items():
        if sha(folder/name)!=h:raise ValueError(f'Changed file {folder/name}')
    def read(name):
        return pd.read_parquet(folder/(name+'.parquet'),use_threads=False)
    market,_=json.loads((folder/'metrics.json').read_text())
    q=read('quotes')
    assert q.loc[~q.public,'method'].eq('fp').all()
    public=q[q.public]
    assert public.method.eq('fp' if arm=='decstream' else arm).all()
    f=read('feedback')
    f=f[f.public]
    assert len(f)==len(public)==market['public_bids']
    assert (f.time>=f.settled).all() and (f.settled>=f.submitted).all()
    np.testing.assert_allclose(f.reward.sum(),market['public_margin'],rtol=0,atol=1e-7)
    pre=read('prebid')
    out={k:market[k] for k in PATH+['arm']}
    out.update({k:rec[k] for k in ['max_profit_error','reward_error','max_public_fine_error',
        'max_power_error_mw','verified_events','verified_public','verified_public_wins','seconds']})
    out.update(bids=len(public),num_prices=public.unit_price.nunique(),
        mean_quote=public.unit_price.mean(),top_price_fraction=public.unit_price.value_counts(normalize=True).max(),
        fraction_below_estimated_break_even=(public.expected_margin<0).mean(),
        paid_avg_unit=market['public_rev']/market['public_bid_h'] if market['public_bid_h'] else np.nan,
        margin_final=market['public_margin'],checksums=len(rec['hashes']))
    if arm=='mahrl':
        high=pre.dropna(subset=['resource_action'])
        for k,p,mask in high[['resource_action','resource_prob','resource_mask']].itertuples(index=False,name=None):
            p=np.array(json.loads(p)); mask=np.array(json.loads(mask))
            assert int(k)==p.argmax() and mask[int(k)] and not p[~mask].any() and abs(p.sum()-1)<1e-5
        assert (high.reason.eq('policy_pass')==high.resource_action.eq(3)).all()
        out.update(upper=len(high),pass_n=int(high.resource_action.eq(3).sum()),
                   risk_min=int(high.resource_action.eq(0).sum()),earliest=int(high.resource_action.eq(1).sum()),
                   latest=int(high.resource_action.eq(2).sum()),quota_veto=int(high.reason.eq('reserve_or_quota').sum()))
        assert out['upper']==out['bids']+out['pass_n']+out['quota_veto']
        np.testing.assert_allclose(public.raw_price,.1+1.4*public.continuous,rtol=0,atol=1e-9)
    elif arm in ('dron','nfsp'):
        np.testing.assert_allclose((public.action+1)*.1,public.unit_price,rtol=0,atol=1e-9)
        assert public.br.eq(arm=='dron').all() and public.epsilon.eq(0).all()
    else:
        out.update(audit_path(folder))
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=BASE/'results')
    ap.add_argument('--arms',nargs='+',choices=NEW,default=NEW)
    args=ap.parse_args()
    root=args.root
    tasks=[]; learning=[]
    for arm in args.arms:
        run=root/arm
        paths=list((run/'paths').glob('*/*/*/verified.json'))
        assert len(paths)==75
        tasks.extend((arm,p.parent) for p in sorted(paths))
        if arm=='decstream':continue
        fits=list((run/'fit').glob('*/*/learning.csv'))
        assert len(fits)==10
        for p in fits:
            d=pd.read_csv(p)
            assert d.verified.all() and d.audit_error.max()<1e-7
            assert len(d)==48 and d.groupby(['window','episode']).size().eq(4).all()
            assert set(d.loc[d.window=='train','episode'])==set(range(1,11))
            learning.append(d)
    outdir=root/'checks'
    outdir.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(8) as pool:
        d=pd.DataFrame(list(pool.map(inspect,tasks)))
    assert not d.duplicated(PATH+['arm']).any()
    d.to_csv(outdir/'paths.csv',index=False)
    if learning:
        learning=pd.concat(learning,ignore_index=True)
        learning.to_csv(outdir/'learning.csv',index=False)
        means=learning.groupby(['arm','dataset','window','episode'])[['public_bids','public_n','public_margin','profit']].mean()
        means.to_csv(outdir/'learning_curve.csv')
    print(d.groupby('arm')[['verified_public','verified_public_wins','bids','checksums']].sum().to_string())
    print('max ledger, reward, fine, MW errors',d[['max_profit_error','reward_error','max_public_fine_error','max_power_error_mw']].max().to_dict())
    print('PASS',len(d))
if __name__=='__main__':main()
