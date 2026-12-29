"""Compare two completed runs, ignoring measured wall time."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def compare(second):
    profiles = []
    for task in ("main", "bridge", "power", "weights", "replay", "scale"):
        p = Path("results") / (task + ".csv")
        a, b = [pd.read_csv(z).sort_values("path").set_index("path") for z in (p, second / p)]
        assert a.index.equals(b.index)
        v = a.select_dtypes("number").drop(columns="runtime")
        np.testing.assert_allclose(v.values, b[v.columns].values, equal_nan=True, atol=1e-10, rtol=1e-10)

        def one(path):
            p = Path(path) / "jobs.parquet"
            return hash_file(p) == hash_file(second / p)

        with ThreadPoolExecutor(8) as workers:
            match = sum(workers.map(one, a.index))
        profiles.append(
            dict(
                group=task,
                records=len(a),
                max_abs_except_runtime=(v - b[v.columns]).abs().max().max(),
                same_job_files=match,
            )
        )
    for p in Path("results/native").glob("*/summary.json"):
        a, b = [json.loads(z.read_text()) for z in (p, second / p)]
        assert a["status"] == b["status"]
        x, y = [np.array(z.get("history", z.get("last", []))) for z in (a, b)]
        profiles.append(
            dict(
                group=p.parent.name,
                records=len(x),
                max_abs_except_runtime=np.max(abs(x - y)),
                same_job_files=None,
            )
        )
    pd.DataFrame(profiles).to_csv("tables/reproducibility.csv", index=False)
    print(pd.DataFrame(profiles))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
