"""Compare the original V5 archive to a fresh full run and validate reported checksums."""
import sys,json
from pathlib import Path
from .stages import ROOT
from arena_v4.run import digest
import pandas as pd
def compare(folder):
    count=0
    for sub in ('runs','seller_runs'):
        paths=list((ROOT/sub).glob('*/*/*/verified.json'))
        assert len(paths)==(480 if sub=='runs' else 80)
        for p in paths:
            secondary=folder/p.relative_to(ROOT)
            v=json.loads(p.read_text())
            w=json.loads(secondary.read_text())
            assert v['verified'] and w['verified'] and len(v['hashes'])==8
            for k,h in v['hashes'].items():
                assert digest(p.parent/k)==h==w['hashes'][k]==digest(secondary.parent/k),str(p.parent/k)
                count+=1
    print('PASS',count,'Parquet tables match on disk')
    for sub in ('prior','results','seller_runs'):
        files=list((ROOT/sub).glob('*.csv'))
        for p in files:
            alt=folder/p.relative_to(ROOT)
            if digest(p)!=digest(alt):
                pd.testing.assert_frame_equal(pd.read_csv(p),pd.read_csv(alt),check_exact=True)
        print('PASS',sub,len(files),'CSV files')
if __name__=='__main__':compare(Path(sys.argv[1]))
