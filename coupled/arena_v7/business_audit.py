"""Independent A/B equivalence check for all common traditional-policy paths.

The B controller has a private copy of its published quota. B can remove a
blocked option before asking the V6 screen to repeat the same test. Compare
accepted screens and all actual market, financial and physical actions.
"""
from hashlib import sha256
import json
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
TRADITIONAL = ('park','ewa','fp')
TABLES = ('jobs','centers','orders','bids','schedule','ledger','flow','grid','quotes',
          'feedback','actions','sales','plan','batches')


def index(path):
    return {p.parent.relative_to(path):p.parent for p in path.glob('*/*/*/*/verified.json')
            if p.parent.name.split('_dc')[0] in TRADITIONAL}


def read(folder,table):
    return pd.read_parquet(folder/(table+'.parquet'))


def difference(a,b):
    if not a.columns.equals(b.columns) or len(a)!=len(b):
        return f'layout: {a.shape} vs {b.shape}'
    if a.equals(b):
        return ''
    unequal = ~(a.eq(b)|(a.isna()&b.isna()))
    rows,cols = np.where(unequal.to_numpy())
    if not len(rows):
        return 'dtype'
    i,j=rows[0],cols[0]
    return f'{len(rows)} values; first row {i}, {a.columns[j]}: {a.iat[i,j]!r} vs {b.iat[i,j]!r}'


def compare(left,right):
    a,b = [json.loads((p/'verified.json').read_text()) for p in (left,right)]
    labels = {name:a[name] for name in ('arm','window','seed','layout','target','hours')}
    if (a['phase'],b['phase'])!=('A','B') or any(b[k]!=z for k,z in labels.items()):
        raise ValueError(f'unpaired inputs: {left}, {right}')
    for path,meta in ((left,a),(right,b)):
        if not meta['verified'] or not meta['input_reference_match']:
            raise ValueError(f'uncertified input: {path}')
        for file,digest in meta['hashes'].items():
            if sha256((path/file).read_bytes()).hexdigest()!=digest:
                raise ValueError(f'changed artifact: {path/file}')
    issues = {}
    count=0
    for t in TABLES:
        key = t+'.parquet'
        if a['hashes'][key]==b['hashes'][key]:
            count+=1
        else:
            error=difference(read(left,t),read(right,t))
            if error:issues[t]=error
    steps=read(right,'operations')
    nonref=int((steps['index']!=steps.reference_index).sum())
    invalid=int(((steps['index']<0)|(steps['index']>=steps.n_options)).sum())
    if nonref or invalid or not steps.source.isin(['rule','forced']).all():
        issues['operating policy']='wrong reference action, menu or policy'
    centers=read(right,'centers').set_index('dc').profit
    totals=steps.groupby('dc').reward.sum()+steps.groupby('dc').profit_before.first()
    err=float((totals-centers).abs().max())
    if err>1e-8 or not np.isfinite(err) or len(totals)!=4:
        issues['reward']='operating rewards do not reconcile'
    def split(path):
        df=read(path,'screen')
        removed=df.reserve_block|df.quota_block
        return df[~removed].reset_index(drop=True),int(removed.sum())
    x,na=split(left)
    y,nb=split(right)
    changed=difference(x,y)
    if changed:issues['accepted_screen']=changed
    d,e=(read(p,'prebid').set_index(['job_id','dc']).sort_index() for p in (left,right))
    if not d.index.equals(e.index):
        raise ValueError('mismatched public prebid cohort')
    label_changes=int((d.reason!=e.reason).sum())
    masked=int(((d.reason=='reserve_or_quota')&(e.reason=='policy_pass')).sum())
    priced_out=int(((d.reason=='too_costly')&(e.reason=='policy_pass')).sum())
    if masked+priced_out!=label_changes:
        issues['public eligibility']='unexplained prebid label transition'
    quote_discrepancy=int(((d.reason=='quoted')!=(e.reason=='quoted')).sum())
    if quote_discrepancy:issues['quoted']=str(quote_discrepancy)
    return dict(**labels,verified=len(issues)==0,tables=len(TABLES),bytes_equal=count,
                arrivals=a['verified_arrivals'],public_calls=a['public_count'],price_actions=a['price_actions'],
                operation_rows=len(steps),forced=int(steps.source.eq('forced').sum()),
                nonreference_actions=nonref,invalid_actions=invalid,max_reward_error_aud=err,
                public_prebid_label_changes=label_changes,changed_quote_status=quote_discrepancy,
                blocked_to_pass=masked,expensive_to_pass=priced_out,
                screen_blocked_a=na,screen_blocked_b=nb,screen_admitted_a=len(x),screen_admitted_b=len(y),
                differences=json.dumps(issues,ensure_ascii=False,sort_keys=True))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--min-pairs',type=int,default=60)
    args=cli.parse_args()
    a,b=index(BASE/'runs/A'),index(BASE/'runs/B')
    keys=sorted(a.keys() & b.keys())
    if len(keys)<args.min_pairs:
        raise RuntimeError(f'only {len(keys)} completed pairs')
    rows=pd.DataFrame([compare(a[k],b[k]) for k in keys]).sort_values(['window','seed','arm'])
    rows.to_csv(BASE/'business_audit.csv',index=False)
    sums=['verified','tables','bytes_equal','arrivals','price_actions','operation_rows','nonreference_actions',
          'invalid_actions','public_prebid_label_changes','changed_quote_status','screen_blocked_a','screen_blocked_b',
          'blocked_to_pass','expensive_to_pass']
    print(rows.groupby('arm')[sums].sum().to_string())
    print('TOTALS',rows[sums].sum().to_dict(),'max_reward_error',rows.max_reward_error_aud.max())
    if not rows.verified.all():
        print(rows.loc[~rows.verified,['window','seed','arm','differences']].to_string(index=False))
        raise RuntimeError('unexpected differences, inspect business_audit.csv')
    print('PASS',len(rows),'paired paths')


if __name__=='__main__':
    main()
