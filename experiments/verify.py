"""Acceptance checks for the released configuration and published tables."""
import json
import subprocess
import numpy as np
from pathlib import Path
import pandas as pd
from experiments.gpu import CFG,location,CASES
from experiments.tables import LABEL,SCENARIOS,MAIN,FIX,cell,OPP

def main():
    orig=Path('results/original')
    assert not subprocess.check_output(['git','-C','original/gitlab','status','--porcelain']).strip()
    a=pd.read_csv(orig/'paper_comparison.csv')
    assert len(a)==416 and a.reason.eq('display rounding').all()
    b=pd.read_csv(orig/'notebook_vs_local.csv')
    assert len(b)==1248 and b[['within_rounding','std_within_rounding']].all().all()
    c=pd.read_csv(orig/'table4_comparison.csv')
    assert len(c)==168 and c.within_rounding.all()
    num=0
    for f in orig.glob('t[567]_*.csv'):
        r=pd.read_csv(f)
        num+=r[['scenario','seed']].drop_duplicates().shape[0]
        assert r.groupby(['scenario','scope']).seed.nunique().eq(100).all()
    assert num==12600
    gpu=extra=tables=0
    for name in LABEL:
        folder=location(name)
        m=pd.read_csv(folder/'metrics.csv',dtype={'policy':str})
        assert m.submitted.eq(json.loads(Path(f'data/processed/{name}.json').read_text())['selected']).all()
        assert m[['Service','Services']].isna().all().all()
        assert m[['Benefits','Energy Wasted','Tasks']].notna().all().all()
        assert m.groupby(['case','policy','scope']).size().eq(len(CFG['seeds'])).all()
        assert m.groupby(['case','seed','scope']).gpu.nunique().eq(1).all()
        gpu+=len(m[m.scope=='system'])
        h=pd.read_csv(folder/'identity_metrics.csv',dtype={'policy':str})
        assert h.policy.nunique()==16 and h[h.scope=='system'].shape[0]==192
        extra+=len(h[(h.scope=='system')&~h.policy.isin(CFG['markets'])])
        for case in CASES:
            base=Path('tables')/name
            if case!='medium': base=base/case
            for part in ['main','system','DC1','DC2','DC3','fixed']:
                for ext in ['csv','md','tex']: assert (base/(part+'.'+ext)).is_file()
                visible=pd.read_csv(base/(part+'.csv'))
                scope='DC0' if part in ['main','fixed'] else part
                block=m[(m.scope==scope)&(m.case==case)]
                policies=[str(bit)+s for s in OPP for bit in (0,1)] if part=='fixed' else list(SCENARIOS)
                for i,pol in enumerate(policies):
                    rows=block[block.policy==pol]
                    for k in (FIX if part=='fixed' else MAIN):
                        assert visible.loc[i,k]==cell(rows[k].mean(),rows[k].std(),k),(name,case,part,pol,k)
                tables+=1
    assert (gpu,extra,tables)==(3240,480,180)
    ledgers=pd.read_csv('results/verified_ledgers.csv')
    assert len(ledgers)==45
    report=dict(heuristic_runs=num,paper_t5_t7=len(a),notebook_checks=len(b),paper_t4=len(c),
                gpu_base_grid=gpu,extra_heterogeneous=extra,verified_tables=tables,verified_transactions=int(ledgers.wins.sum()))
    print(json.dumps(report,indent=2))
    Path('results/verification.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__': main()
