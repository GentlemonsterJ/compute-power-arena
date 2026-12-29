"""Additional centralized-versus-distributed cross-check for Section 7.2."""
from original import ROOT, CITIES, OUT, METRICS
import pandas as pd
import re

def main():
    lines=(ROOT/'original/paper.txt').read_text().splitlines()
    rows=[]
    for line in lines:
        line=' '.join(line.split())
        if line in ('Large','Medium','Small'):
            size=line.lower()
        if not re.match(r'^(Central|Distrib)\.(Equal|Real) ',line):continue
        parts=line.split()
        if len(parts)<9:continue
        values=list(map(float,parts[-8:]))
        idx=' '.join(parts[:-8])
        table=5 if 'Equal' in idx else 7
        scenario='coop' if 'Distrib' in idx else 'central' if table==5 else 'central_'+CITIES[int(idx[-1])]
        d=pd.read_csv(OUT/f't{table}_{size}.csv',dtype={'scenario':str})
        d=d[(d.scenario==scenario)&(d.scope=='system')]
        assert len(d)==100
        for m,v in zip(METRICS,values):
            scale=1000 if m=='Benefits' else 1
            actual=d[m].mean()
            diff=abs(actual-scale*v)
            rows.append(dict(size=size,scenario=idx,metric=m,paper=v*scale,local=actual,
                             absolute_error=diff,relative_error_pct=100*diff/(v*scale),within_rounding=diff<=.005*scale))
    report=pd.DataFrame(rows)
    assert len(report)==168
    report.to_csv(OUT/'table4_comparison.csv',index=False)
    print(report.within_rounding.value_counts())
if __name__=='__main__':main()
