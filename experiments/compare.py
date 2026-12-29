"""Read the PDF, stored GitLab notebook displays and independent runs separately."""
import json
import re
import numpy as np
import pandas as pd
from original import ROOT, REPO, OUT, METRICS, ORDER, EQUAL

def paper():
    text = (ROOT/'original/paper.txt').read_text()
    for t, rows in [(5,20),(6,16),(7,16)]:
        block = re.split(rf'Table\s+{t}\s+Average results'.replace(' ',r'\s+'),text)[1]
        values = []
        for line in block.splitlines():
            numbers = re.findall(r'\b\d+\.\d+\b',line)
            if len(numbers)==8:
                values.append(list(map(float,numbers)))
            if len(values)==rows: break
        assert len(values)==rows
        yield t, np.array(values)

def stored(t, size):
    notebook = REPO/f'Analysis/Section_7.3.{t-4}.ipynb'
    cell = json.loads(notebook.read_text())['cells'][3]
    out = cell['outputs'][['large','medium','small'].index(size)]
    html = ''.join(out['data']['text/html'])
    a=np.array(re.findall(r'<td [^>]*>(.*?)</td>',html),float).reshape(-1,8,2)
    assert a.shape[0] == (20 if t==5 else 16)
    return a

def main():
    results=[]; allrows=[]; local=[]
    for t,pdf in paper():
        cases=[(f'{x:04b}' if x else 'coop',scope) for x in (EQUAL if t==5 else ORDER)
               for scope in ([f'DC{i}' for i in range(4)] if t==5 else ['system'])]
        for size in ['medium','large','small']:
            d=pd.read_csv(OUT/f't{t}_{size}.csv',dtype={'scenario':str})
            local.append(d)
            displays=stored(t,size)
            for k,(scenario,scope) in enumerate(cases):
                one=d[(d.scenario==scenario)&(d.scope==scope)]
                assert sorted(one.seed)==list(range(3,103))
                for j,m in enumerate(METRICS):
                    scale=1000 if m=='Benefits' else 1
                    saved,sd=displays[k,j]*scale
                    y=one[m].mean()
                    s=one[m].std(ddof=0)
                    diff=abs(y-saved)
                    row=dict(table=t,size=size,scenario=scenario,scope=scope,metric=m,
                             notebook=saved,notebook_std=sd,local=y,local_std=s,
                             abs_vs_notebook=diff,rel_vs_notebook_pct=100*diff/saved,
                             within_rounding=diff<=scale*.005+1e-8,
                             std_within_rounding=abs(s-sd)<=scale*.005+1e-8)
                    allrows.append(row)
                    if size=='medium':
                        p=pdf[k,j]*scale
                        err=abs(y-p)
                        results.append(dict(**row,paper=p,absolute_error=err,
                            relative_error_pct=100*err/p,
                            reason='display rounding' if err<=.005*scale+1e-8 else 'investigate'))
    archive=pd.DataFrame(allrows)
    archive.to_csv(OUT/'notebook_vs_local.csv',index=False)
    print('vs GitLab stored HTML (mean, std):',archive[['within_rounding','std_within_rounding']].sum(),len(archive))
    c=pd.DataFrame(results)
    c.to_csv(OUT/'paper_comparison.csv',index=False)
    print(c.groupby('table').reason.value_counts())
    print(c.query('reason!="display rounding"').head(20).to_string())
    for t in [5,6,7]:
        a=c[c.table==t].set_index(['scenario','scope','metric'])
        tab=a.local.unstack()[METRICS].reindex(a.index.droplevel(2).unique()).reset_index()
        tab.to_csv(OUT/f'table{t}.csv',index=False)
        (OUT/f'table{t}.md').write_text(tab.to_markdown(index=False,floatfmt='.4f',disable_numparse=[0]))
    pd.concat(local).groupby(['table','size','scenario','scope'])[METRICS+['before_due_count']].agg(['mean','std','count']).to_csv(OUT/'summary.csv')
if __name__=='__main__': main()
