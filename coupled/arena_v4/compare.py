"""Check an independent replay against the archived trials."""
import json
import sys
from pathlib import Path
import pandas as pd
from .run import digest

def compare(trial):
    archive=Path(__file__).parent
    tables=0;extensions=0
    for variant in ['runs','firm_runs']:
        sets=sorted((archive/variant).glob('*/*/*/verified.json'))
        assert len(sets)==160
        for s in sets:
            replay=trial/s.relative_to(archive)
            a=json.loads(s.read_text())
            b=json.loads(replay.read_text())
            assert a['verified'] and b['verified'] and len(a['checksums'])==8
            for key,value in a['checksums'].items():
                before=s.parent/key
                after=replay.parent/key
                assert value==digest(before)
                new=digest(after)
                assert new==b['checksums'][key]
                if value!=new:
                    assert variant=='runs' and key=='jobs.parquet'
                    x=pd.read_parquet(before)
                    y=pd.read_parquet(after)
                    assert not y.pop('protected_wait').any()
                    pd.testing.assert_frame_equal(x,y,check_exact=True)
                    extensions+=1
                tables+=1
        assert digest(archive/variant/'probes.parquet')==digest(trial/variant/'probes.parquet')
    files=list((archive/'results').glob('*.csv'))
    assert len(files)==8
    for f in files:assert digest(f)==digest(trial/'results'/f.name),f
    print('PASS',tables,'tables,',tables-extensions,'identical hashes,',extensions,
          'identical original values plus false protected_wait.')
    print('PASS both probe tapes and',len(files),'CSV summaries identical.')
if __name__=='__main__':compare(Path(sys.argv[1]).resolve())
