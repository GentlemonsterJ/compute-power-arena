import itertools
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .market import M30, M33, C, run
from .workload import scenario

SETS = ("kestrel", "alibaba")


def trial(arg):
    task, data, seed, share, tar, flag = arg
    root = Path("results") / task / data / (share + str(round(tar * 100))) / str(seed)
    s = scenario(data, seed, share, tar, active=flag if task == "power" else None)
    if task == "main":
        runs = [(m, {}, m) for m in M30 + M33]
    if task == "bridge":
        runs = [("Local30on33", {}, "Local30on33")]
    if task == "power":
        runs = [(m, {}, f"{flag}_{m}") for m in ("S4", "ND")]
    if task == "replay":
        runs = [
            (m, dict(access=np.array([act, *rivals])), f"{m}_{act}_" + "".join(map(str, rivals)))
            for m, act, rivals in itertools.product(
                ["S2", "S4"], [0, 0.5, 1], [[0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 1, 1]]
            )
        ]
    if task == "scale":
        p = C["native33"]
        scale = 3 * p["servers"] * p["pue"] * p["peak"] / 1000 / (s.idle + s.beta * s.cap).sum()
        runs = [(m, dict(scale=scale), m) for m in ("Taking", "ND", "Fixed")]
    if task == "weights":
        runs = [(m, dict(params={**C["nd"], "W": 0.1, "M": 0.1}), m) for m in M33]
    out = []
    for m, kw, name in runs:
        f = root / name
        if (f / "summary.csv").is_file() and not os.environ.get("FORCE"):
            row = pd.read_csv(f / "summary.csv").iloc[0].to_dict()
        else:
            row, dc, j, x, q = run(s, m, f, **kw)
        out.append(dict(row, path=str(f)))
    return out


def run_batch(task):
    args = list(
        itertools.product(
            [task],
            SETS,
            C["seeds"],
            list(C["shares"]) if task == "main" else ["B"],
            C["targets"] if task == "main" else [0.75],
            [0.65, 0.95] if task == "power" else [None],
        )
    )
    allrows = []
    fails = []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "12"))) as pool:
        pending = {pool.submit(trial, a): a for a in args}
        for k, f in enumerate(as_completed(pending)):
            try:
                allrows.extend(f.result())
            except Exception:
                fails.append(pending[f])
                traceback.print_exc()
            if k % 10 == 0 or k + 1 == len(args):
                print(task, k + 1, len(args), len(allrows), flush=True)
    pd.DataFrame(allrows).sort_values(["dataset", "shares", "target", "seed", "path"]).to_csv(
        f"results/{task}.csv", index=False
    )
    if fails:
        raise ValueError(fails)


if __name__ == "__main__":
    for task in sys.argv[1:] or ["main", "power", "replay", "weights", "scale", "bridge"]:
        run_batch(task)
