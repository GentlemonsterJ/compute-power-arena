"""Rebuild the D benchmark locally. No old trades, model weights or external downloads."""
from pathlib import Path
import argparse
import hashlib
import json
import os
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FROZEN = json.loads((ROOT / 'release_inputs.json').read_text())
KEYS = 'job_id arrival actual public budget frozen_owner due hard contract est reserve'.split()


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def signature(frame):
    """Canonicalise numeric types across Parquet writers, preserving row order."""
    values = frame.reset_index(drop=True).copy()
    for name, column in values.items():
        if name == 'job_id':
            values[name] = column.astype(str)
        elif pd.api.types.is_numeric_dtype(column):
            values[name] = column.astype('float64')
    payload = values.to_csv(index=False, float_format='%.8f', lineterminator='\n')
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_release(frame, name):
    if signature(frame) != FROZEN['tables'][name]:
        raise ValueError(f'Input mismatch in {name}. Check source versions and configuration.')


def verify_path(jobs, dataset, offset, seed, hours, keys=KEYS):
    """Input-only cross-check used when the private trajectory is unavailable."""
    suffix = 'v7' if 'est' not in keys else 'v8'
    verify_release(jobs[keys], f'{dataset}_{offset}_{seed}_{hours}_{suffix}')


def raw_jobs(ds, info, offset):
    path = ROOT.parent / 'data' / 'raw' / info['raw_filename']
    if checksum(path) != info['raw_sha256']:
        raise ValueError(f'{path.name} differs from the original extract. See docs/DATA.md.')
    # Same submission fields as arena_stages.predict.read_data, without the V1 forecast join.
    if ds == 'kestrel':
        d = pd.read_csv(path, usecols='sample_no submit_utc partition gpu_req nodes_req req_limit_s runtime_s processors_req qos'.split())
        x = d[(d.partition == 'gpu-h100') & (d.gpu_req == 1) & (d.nodes_req == 1)]
        times = pd.to_datetime(x.submit_utc, utc=True)
        b = pd.DataFrame(dict(job_id=x.sample_no, t=(times-times.min()).dt.total_seconds()+offset,
                              cpu=x.processors_req, grp=x.qos, req=x.req_limit_s, y=x.runtime_s))
    else:
        d = pd.read_csv(path)
        x = d[(d.job_type == 'Spot') & (d.gpu_model == 'A100-SXM4-80GB') &
              (d.gpu_request == 1) & (d.worker_num == 1)]
        b = pd.DataFrame(dict(job_id=x.job_name, t=x.submit_time-x.submit_time.min()+offset,
                              cpu=x.cpu_request, grp=x.organization, req=np.inf, y=x.duration))
    b = b.sort_values(['t', 'job_id'], kind='stable').reset_index(drop=True)
    assert len(d) == info['raw_count'] and len(b) == info['selected']
    assert b.job_id.is_unique and not b.isna().any().any()
    assert (b.y > 0).all() and (b.cpu > 0).all() and (b.req > 0).all()
    assert (b.t % 1 == 0).all() and (b.y % 1 == 0).all()
    b.job_id = b.job_id.astype(str)
    b[['t','y']] = b[['t','y']].astype('int64')
    verify_release(b, ds + '_source')
    return b


def spread(times, ds, seed, cfg, days):
    # Same segmented stratified clock as arena_data_v3.make_data.spread.
    starts, length = cfg['windows'][ds], cfg['h']
    cuts = sorted({0, days*24, *starts, *(t+length for t in starts)})
    output = np.full(len(times), -1, dtype=np.int64)
    for left, right in zip(cuts, cuts[1:]):
        for a in range(left, right, length):
            b = min(a+length, right)
            ix = np.flatnonzero((times >= a*3600) & (times < b*3600))
            if len(ix):
                gen = np.random.default_rng([cfg['demand_stream'], seed, int(ds=='alibaba'), a])
                arrivals = a*3600 + np.floor((np.arange(len(ix))+gen.random(len(ix))) * ((b-a)*3600/len(ix)))
                output[gen.permutation(ix)] = arrivals
    assert (output >= 0).all()
    return output


def assemble(b, f, ds, off, seed, warm, test, qw, qt):
    # Original contracts were calculated on the warm-up clock and later shifted back.
    rnd = np.random.default_rng([b.WARM_STREAM,seed,int(ds=='alibaba'),off])
    slots = np.floor((np.arange(len(warm))+rnd.random(len(warm))) * (b.WARM*3600/len(warm)))
    w = b.contract(qw,warm,seed,rnd.permutation(slots)/3600-b.WARM)
    t = b.contract(qt,test,seed,test[f'uniform_s_{seed}']/3600-(off-b.WARM))
    t[['arrival','due','hard']] -= b.WARM
    merged = pd.concat([w,t],ignore_index=True).merge(b.random_fields(f,seed),on='job_id',validate='one_to_one')
    return merged[b.FIELDS].sort_values(['arrival','job_id']).reset_index(drop=True)


def electricity(staging, raw):
    target = ROOT / 'arena_time/aemo_5min.csv'
    if raw:
        from arena_time import prepare_time as aemo
        aemo.RAW = raw
        hashes = json.loads((ROOT/'inputs/aemo_hashes.json').read_text())
        df = pd.concat([aemo.read_series(k, f, hashes, {}) for k, f in
                        [('DISPATCHPRICE','RRP'), ('DISPATCHREGIONSUM','TOTALDEMAND')]], axis=1)
        target = staging/'arena_time/aemo_5min.csv'
        target.parent.mkdir(exist_ok=True)
        df.to_csv(target, index_label='start')
    if checksum(target) != FROZEN['aemo_5min_sha256']:
        raise ValueError('AEMO data does not match the reference NSW1 series.')


def build(staging):
    from benchmark_v2 import prepare as b
    data = staging/'arena_data_v3/data'
    out = staging/'benchmark_v2/inputs'
    data.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    info = json.loads((ROOT/'arena_data_v3/data/sources.json').read_text())
    cohorts = pd.read_csv(b.OUT/'cohorts.csv')
    windows = pd.read_csv(b.OUT/'windows.csv')
    sources = []
    splits = []
    for ds, offsets in b.ARM['windows'].items():
        x = raw_jobs(ds, info[ds], b.MODEL[ds]['offset_s'])
        src = data/f'{ds}_source.parquet'
        x.to_parquet(src, index=False)
        sources.append(f'{checksum(src)}  {src.relative_to(staging)}\n')
        f = pd.DataFrame(dict(job_id=x.job_id, original_s=x.t, duration_s=x.y, cpu_count=x.cpu,
                              gpu_count=1, gpu_type='H100' if ds=='kestrel' else 'A100-SXM4-80GB',
                              declared_limit_s=x.req.replace(np.inf,np.nan)))
        for seed in b.ARM['seeds']:
            f[f'uniform_s_{seed}'] = spread(x.t.to_numpy(),ds,seed,b.ARM,b.MODEL[ds]['days'])
        f['uniform_s'] = f.uniform_s_101
        f['keep_5m_24h'] = f.duration_s.between(b.LO,b.HI)
        f['exclusion'] = np.select([f.duration_s < b.LO, f.duration_s > b.HI],
                                   ['under_5m','over_24h'],default='kept')
        verify_release(f,ds + '_full')
        full = data/f'{ds}_full.parquet'
        f.to_parquet(full,index=False)
        sources.append(f'{checksum(full)}  {full.relative_to(staging)}\n')
        for off in offsets:
            attrs = b.calibration(ds,off,f)
            row = windows[(windows.dataset==ds)&(windows.offset==off)].iloc[0]
            for key in ('gpu_total','jobs','warm_n','calibration_n'):
                assert row[key] == attrs[key], (ds,off,key)
            keep = f[f.keep_5m_24h]
            warm = keep[keep.original_s.between((off-b.WARM)*3600,off*3600-1)]
            test = keep[keep.original_s.between(off*3600,(off+b.H)*3600-1)]
            qw,_ = b.snapshot(ds,off-b.WARM,x,warm.job_id)
            qt,_ = b.snapshot(ds,off,x,test.job_id)
            for seed in b.ARM['seeds']:
                name = f'{ds}_{off}_{seed}'
                j = assemble(b,f,ds,off,seed,warm,test,qw,qt)
                verify_release(j,name)
                path = out/(name+'.parquet')
                j.to_parquet(path,index=False)
                verify_release(pd.read_parquet(path),name)
                mask = (cohorts.dataset==ds)&(cohorts.offset==off)&(cohorts.seed==seed)
                assert mask.sum() == 2
                cohorts.loc[mask,'sha256'] = checksum(path)
            print(f'{ds} +{off} h | {len(test)} test orders | {attrs["gpu_total"]} GPUs | 5 seeds verified', flush=True)
            label = f"{ds.capitalize()} W{offsets.index(off)+1}"
            splits.extend((ds, uid, label + ('_warm' if t < 0 else '_test'))
                          for uid,t in zip(j.job_id, j.arrival))
        stop = (min(offsets)-b.WARM)*3600
        cut = int(.75*stop//86400)*86400
        keep = keep.sort_values(['uniform_s', 'job_id'])
        for phase, left, right in [('train_candidate', 0, cut), ('validation_candidate', cut, stop)]:
            ids = keep.loc[keep.original_s.between(left, right, inclusive='left'), 'job_id']
            splits.extend((ds, uid, phase) for uid in ids)
    partitions = pd.DataFrame(splits, columns=['dataset', 'job_id', 'partition'])
    assert not partitions.duplicated(['dataset', 'job_id']).any()
    location = staging/'arena_v6/paper_adaptations/partition_candidates.csv'
    location.parent.mkdir(parents=True, exist_ok=True)
    partitions.to_csv(location, index=False)
    if checksum(location) != '4b43f646302396cbfb470bee9e63f9ab66ec7d82c2e905323d6a0fdcaa519399':
        raise ValueError('Train, validation or held-out membership changed.')
    cohorts.to_csv(out/'cohorts.csv',index=False)
    (out/'provenance.sha256').write_text(''.join(sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aemo-root', type=Path, help='Directory with 2025/ AEMO archives. Otherwise provide the 5-minute CSV.')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O so that validation is enabled.')
    with TemporaryDirectory(dir=ROOT) as folder:
        staging = Path(folder)
        electricity(staging, args.aemo_root)
        build(staging)
        files = [(p,ROOT/p.relative_to(staging)) for p in staging.rglob('*') if p.is_file()]
        for temp,dest in files:
            if dest.exists() and dest.name not in {'cohorts.csv','provenance.sha256'} and checksum(temp)!=checksum(dest):
                raise FileExistsError(f'Existing data differ: {dest}. Use a clean checkout.')
        for temp,dest in files:
            dest.parent.mkdir(parents=True,exist_ok=True)
            os.replace(temp,dest)
    print('Verified both sources and all 20 paired D inputs.')


if __name__ == '__main__':
    main()
