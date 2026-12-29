"""Audit all three frozen checkpoint sets against the original paired test plan."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ..audit import inspect
from ..report import HERE, PATH, crosscheck_paths, require, verify
from .compare import ARMS


def audit_variant(folder, plan):
    tasks = []
    for arm in ARMS:
        path = folder / arm
        raw = [pd.read_csv(path / f'{table}.csv') for table in ('market', 'centers')]
        crosscheck_paths(path, arm, plan, raw)
        verify(*raw, arm, plan)
        for p in plan.reset_index().itertuples(index=False):
            tasks.append((arm, path / 'paths' / p.layout / f'{p.dataset}_{p.offset_h}' / str(p.seed)))
    with ThreadPoolExecutor(6) as workers:
        frame = pd.DataFrame(workers.map(inspect, tasks))
    require(len(frame) == len(plan) * len(ARMS) and not frame.duplicated(PATH + ['arm']).any(),
            f'Unpaired test trajectories in {folder}')
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    root = parser.parse_args().root.resolve()
    plan = pd.read_csv(HERE / 'evaluation_plan.csv').set_index(PATH).sort_index()
    require(len(plan) == 75 and plan.index.is_unique, 'Unexpected test plan')
    frames = []
    for tag, folder in [('selected', root), ('epoch010', root / 'epoch010'), ('last', root / 'last')]:
        data = audit_variant(folder, plan)
        frames.append(data.assign(checkpoint=tag))
        print('PASS', tag, len(data), flush=True)
    out = root / 'checks'
    out.mkdir(exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(out / 'paired_paths.csv', index=False)


if __name__ == '__main__':
    main()
