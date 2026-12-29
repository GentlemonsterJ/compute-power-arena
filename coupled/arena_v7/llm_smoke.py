"""Local synthetic-only smoke checks, never used as market observations."""
from concurrent.futures import ThreadPoolExecutor
import time
import random
import statistics
import os
import sys
import json
from pathlib import Path
from llm_client import choose, prompt, DEFAULT_SOCKET


def sample(seed):
    rng = random.Random(seed)
    row = [round(rng.random(),6) for _ in range(30)]
    slot = [round(rng.random(),6) for _ in range(6)]
    row[15] = slot[2] = round(rng.uniform(.1,.9),6)
    row[16] = slot[3] = .95
    row[17] = .75
    row[21::4] = [1.,1.,0.]
    slot[-1] = 0.
    return ('public_price',dict(dc=0, roster=[0,1,2], obs=row, slot=slot),
            [i/10 for i in range(1,16)])


def probe(i):
    request = sample(i)
    result = choose(*request)
    assert result['index'] in range(15)
    assert abs(sum(result['probabilities'])-1) < 1e-6
    return result


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 96
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    salt = time.monotonic_ns()
    one = probe(1)
    assert one == probe(1)
    short = choose('owner_dispatch', {'free_gpu': 4, 'hours': 1.2, 'price': 79.3},
                  [{'action': 'local', 'cost': .12}, {'action': 'ask', 'cost': .34}])
    assert len(short['logits']) == 2
    print(json.dumps(dict(smoke15=one, smoke2=short), ensure_ascii=False))
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        draws = list(pool.map(probe,range(salt,salt+n)))
    elapsed = time.monotonic()-start
    assert len(set(d['prompt_sha256'] for d in draws)) == n
    print(json.dumps(dict(n=n, concurrency=workers, salt=salt, seconds=elapsed, req_s=n/elapsed,
                        mean_tokens=statistics.mean(d['tokens'] for d in draws),
                        mass=statistics.mean(d['legal_mass'] for d in draws),
                        labels=sorted(set(d['label'] for d in draws)))))
