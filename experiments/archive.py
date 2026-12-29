"""Optional independent reaggregation of raw Zenodo runs, if provided."""
import json, tarfile, re, hashlib
from pathlib import Path
from original import measure, OUT, METRICS
from fetch import ZEN
import pandas as pd

def main():
    f=Path('original/XPs.tar.xz')
    if not f.is_file(): raise SystemExit('No XPs archive. Use python experiments/fetch.py --zenodo when accessible.')
    with f.open('rb') as inp:
        if hashlib.file_digest(inp,'md5').hexdigest()!=ZEN[f.name]: raise ValueError('Zenodo MD5 mismatch')
    rows=[]
    pattern=r'(1_bell|2_amplitude|3_real)/medium/simple_aggre_(\d+)(?:_dc_([01]_[01]_[01]_[01])_seed)?_(\d+).json$'
    with tarfile.open(f,mode='r|xz') as bundle:
        for member in bundle:
            match=re.search(pattern,member.name)
            if not member.isfile() or not match: continue
            folder,pct,bits,seed=match.groups()
            table=int(folder[0])+4
            mask=bits.replace('_','') if bits else '1'*(int(pct)//25)+'0'*(4-int(pct)//25)
            strategy=mask if '1' in mask else 'coop'
            data=json.load(bundle.extractfile(member))
            rows.extend(measure(data,table,'medium',strategy,int(seed)))
    d=pd.DataFrame(rows)
    assert len(d)==3700*5 and not d.duplicated(['table','scenario','scope','seed']).any()
    d.to_csv(OUT/'zenodo_raw_metrics.csv',index=False)
    keys=['table','scenario','scope']
    means=d.groupby(keys)[METRICS].mean().stack().rename('zenodo').rename_axis(keys+['metric']).reset_index()
    ref=pd.read_csv(OUT/'paper_comparison.csv',dtype={'scenario':str})
    z=ref.merge(means,on=keys+['metric'],validate='1:1')
    z['abs_vs_zenodo']=(z.local-z.zenodo).abs()
    z['rel_vs_zenodo_pct']=100*z.abs_vs_zenodo/z.zenodo
    z.to_csv(OUT/'zenodo_comparison.csv',index=False)
if __name__=='__main__': main()
