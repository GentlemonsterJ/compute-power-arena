"""Read the frozen AEMO dispatch archives and recover interval-start labels.

Run from any directory. AEMO_ROOT can point to an alternate local raw/aemo
directory, but the checksums must match the inputs from the original project.
No hourly interpolation, imputation or price clipping is used.
"""
from __future__ import annotations
from pathlib import Path
import os
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COUPLED = HERE.parent
INPUTS = COUPLED / 'inputs'
RAW = Path(os.environ.get('AEMO_ROOT', COUPLED.parent.parent / 'AEMO' / 'data' / 'raw' / 'aemo'))
INDEX = pd.date_range('2025-01-01 00:00', '2025-06-30 23:55', freq='5min', name='start')
REGION = 'NSW1'


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_series(key, field, hashes, checked):
    parts = []
    for month in range(1, 7):
        name = f'PUBLIC_ARCHIVE#{key}#FILE01#2025{month:02d}010000.zip'
        path = RAW / '2025' / name
        checked[name] = sha256(path)
        if checked[name] != hashes[name]:
            raise ValueError(f'Archive checksum mismatch: {name}')
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as stream:
            m = pd.read_csv(stream, skiprows=1, encoding='latin1', low_memory=False,
                            usecols=['SETTLEMENTDATE','RUNNO','REGIONID','INTERVENTION',field])
        m = m.loc[(m.REGIONID == REGION) & (m.RUNNO == 1) & (m.INTERVENTION == 0)].copy()
        m.index = pd.to_datetime(m.SETTLEMENTDATE) - pd.Timedelta(minutes=5)
        parts.append(m[field].astype(float))
    values = pd.concat(parts).sort_index()
    if not values.index.equals(INDEX) or not np.isfinite(values.values).all():
        raise ValueError(f'Incomplete, duplicated or misaligned series: {field}')
    values.index = INDEX
    return values


def diagnostics(a):
    cfg = json.loads((COUPLED / 'arena_stages/protocol.json').read_text())
    panels = [('H1', 0, len(a) // 12)]
    for ds, starts in cfg['offsets'].items():
        panels.extend((ds,x,cfg['test']) for x in starts)
    rows = []
    for ds, start, hours in panels:
        source = a.iloc[12 * start : 12 * (start + hours)]
        assert len(source) == 12 * hours
        for minutes in (5,15,30,60):
            freq = f'{minutes}min'
            b = source.resample(freq).mean()
            abs_err = (source - source.resample(freq).transform('mean')).abs()
            within = source.RRP.resample(freq).max() - source.RRP.resample(freq).min()
            rows.append(dict(panel=ds, offset_hours=start, arrival_hours=hours, minutes=minutes,
                             interval_count=len(b), rrp_mean=b.RRP.mean(),
                             rrp_std_population=b.RRP.std(ddof=0),
                             rrp_negative_intervals=int((b.RRP < 0).sum()),
                             rrp_min=b.RRP.min(), rrp_max=b.RRP.max(),
                             rrp_abs_first_difference_mean=b.RRP.diff().abs().mean(),
                             rrp_within_range_median=within.median(), rrp_within_range_max=within.max(),
                             rrp_mae_vs_5min=abs_err.RRP.mean(),
                             demand_mae_vs_5min=abs_err.TOTALDEMAND.mean()))
            assert np.allclose(b.mean(), source.mean())
    return pd.DataFrame(rows)


def main():
    hashes = json.loads((INPUTS / 'aemo_hashes.json').read_text())
    checked = {}
    a = pd.concat([read_series(key, field, hashes, checked)
                   for key, field in [('DISPATCHPRICE', 'RRP'), ('DISPATCHREGIONSUM', 'TOTALDEMAND')]],axis=1)
    reference = pd.read_csv(INPUTS / 'aemo.csv',index_col=0,parse_dates=True)[a.columns]
    reconstructed = a.resample('1h').mean()
    assert reconstructed.index.equals(reference.index)
    np.testing.assert_allclose(reconstructed, reference, rtol=0, atol=1e-8)
    csv = HERE / 'aemo_5min.csv'
    temp = HERE / '.aemo_5min.csv.tmp'
    a.to_csv(temp, index_label='start')
    pd.testing.assert_frame_equal(a, pd.read_csv(temp,index_col='start',parse_dates=True),
                                  check_freq=False, rtol=0, atol=1e-8)
    temp.replace(csv)
    report = diagnostics(a)
    report.to_csv(HERE / 'aemo_resolution.csv',index=False)
    meta = dict(source_sha256=checked, region=REGION, filters={'RUNNO':1,'INTERVENTION':0},
                clock='Archive time without UTC conversion. Start = SETTLEMENTDATE minus 5 min. Intervals are left closed, right open.',
                first_start=str(a.index.min()), last_start=str(a.index.max()),
                units={'RRP':'AUD/MWh','TOTALDEMAND':'MW'},
                row_count=len(a), missing=int(a.isna().sum().sum()), duplicates=int(a.index.duplicated().sum()),
                output_sha256=sha256(csv), hourly_reference_sha256=sha256(INPUTS/'aemo.csv'),
                hourly_rows=len(reference), hourly_max_abs_diff=(reconstructed-reference).abs().max().to_dict(),
                panel_note='H1 covers all 2025 Jan-Jun. Dataset panels are V6 arrival intervals only, excluding state warm-up and tail. MAE compares each original 5-minute point to the enclosing interval mean. Exogenous aggregation diagnostic only. Do not expose current or future prices to online agents.')
    (HERE / 'aemo_check.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta['row_count'], meta['hourly_max_abs_diff'], csv)


if __name__=='__main__':
    main()
