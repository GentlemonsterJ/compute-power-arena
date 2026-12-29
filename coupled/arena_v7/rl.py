"""V7 experiment A. Only the public price is controlled by the network."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import torch

from arena_v6.paper_adaptations.policy import DIM, FEATURES, GRID, network

HERE = Path(__file__).resolve().parent
V6 = HERE.parent / "arena_v6/paper_adaptations/long_run/results"
ADAPTED = HERE / "rl_fit"
LAST = len(GRID) - 1
assert tuple(GRID) == tuple(i / 10 for i in range(1, 16))


def distribution_seed(ds, seed, dc, offset):
    return int(np.random.SeedSequence([seed, dc, int(ds == "alibaba"), int(offset)]).generate_state(1)[0])


def project(level):
    """Nearest retail tick. Exact half-ticks go up."""
    if not (0 <= level <= 1):
        raise ValueError("Price actor emitted an invalid level")
    return int(np.floor(float(level) * LAST + .5))


def checkpoint(kind, ds, seed, dc):
    if kind not in {"mahrl", "mahrl_raw", "dron", "nfsp"}:
        raise ValueError(kind)
    if ds not in {"kestrel", "alibaba"} or dc not in range(4):
        raise ValueError((ds, dc))
    folder = (ADAPTED if kind == "mahrl" else V6 / kind.removesuffix("_raw") / "fit") / ds / str(seed)
    meta = json.loads((folder / "trained.json").read_text())
    path = folder / f"dc{dc + 1}.pt"
    digest = sha256(path.read_bytes()).hexdigest()
    if (meta["dataset"],meta["seed"],meta["arm"]) != (ds,seed,kind.removesuffix("_raw")):
        raise ValueError(f"Wrong training provenance for {path}")
    if meta["hashes"][path.name] != digest:
        raise ValueError(f"Checkpoint hash mismatch for {path}")
    return path, meta["best_episode"], digest


class PricePolicy:
    """No environment, action history or test label is passed into the actor."""

    def __init__(self, kind, ds, seed, dc, offset):
        path, self.episode, self.digest = checkpoint(kind, ds, seed, dc)
        self.kind = kind.removesuffix("_raw")
        self.source = "v7_validation_best" if kind == "mahrl" else "v6_validation_best"
        self.net = network(self.kind, distribution_seed(ds, seed, dc, offset)).load(path)
        if self.kind == "mahrl":
            self.net.lower.eval().requires_grad_(False)
        else:
            self.net.q.eval().requires_grad_(False)
            if self.net.avg is not None:
                self.net.avg.eval().requires_grad_(False)

    @torch.inference_mode()
    def choose(self, obs, options):
        x = np.asarray(obs, np.float32)
        slot = np.asarray(options, np.float32)
        if x.shape != (DIM,) or slot.shape != (FEATURES,) or not (np.isfinite(x).all() and np.isfinite(slot).all()):
            raise ValueError("Expected a 30-vector of visible features and one 6-vector for the authorized slot")
        if self.kind == "mahrl":
            level = self.net.price(x, slot[None], 0, False)
            index, aux = project(level), dict(continuous=level, actor_price=GRID[0]+level*(GRID[-1]-GRID[0]))
        else:
            index, aux = self.net.choose(x, np.ones(len(GRID),bool), False)
        return int(index), dict(**aux, weights=self.source, best_episode=self.episode, weights_sha256=self.digest)
