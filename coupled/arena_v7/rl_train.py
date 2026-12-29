"""Adapt V6 MAHRL's price actor on the long-run train prefix, never the evaluation windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import monotonic
import traceback

import numpy as np
import torch

from arena_v6.paper_adaptations import runner as sim
from arena_v6.paper_adaptations.mahrl import Hierarchy, C, D, P, batches, optimize
from arena_v6.paper_adaptations.long_run import fast_calendar, history_ext
from arena_v6.paper_adaptations.long_run.fit import snapshot, safe, table

from .rl import ADAPTED, V6, DIM, LAST, GRID, checkpoint, distribution_seed, project

VALIDATE = (0, 1, 3, 5)


def six(x):
    return np.asarray([float(format(v, ".6g")) for v in x], dtype=np.float32)


def tick(x):
    return torch.floor(x * LAST + .5) / LAST


class PriceOnly(Hierarchy):
    """Keep the original V6 audited simulator, mandate slot zero (minimum risk-adjusted cost)."""
    def __init__(self, ds, seed, dc):
        super().__init__(DIM, distribution_seed(ds, seed, dc, 0))
        path, self.warm_episode, self.warm_digest = checkpoint("mahrl_raw", ds, seed, dc)
        self.load(path)
        self.upper.requires_grad_(False)
        self.value.requires_grad_(False)
        for target, source in zip(self.targets, (self.lower, self.q)):
            target.load_state_dict(source.state_dict())
        self.opt = [torch.optim.Adam(net.parameters(), lr=D["lr"]) for net in (self.lower, self.q)]

    def select(self, obs, options, valid, training):
        # Registration and screening are external to this network.
        assert valid[0]
        return 0, 0., [1., 0., 0., 0.]

    def price(self, obs, opts, k, training):
        assert k == 0
        obs[:] = six(obs)
        opts[0] = six(opts[0])
        level = super().price(obs, opts, k, training)
        # The inherited quote writer rounds UP to a monetary tick. Keep the internal
        # input just below its exact boundary and assert every final quote on the grid.
        return max(0., project(level) / LAST - 1e-10)

    def learn(self, rows):
        booked = [r for r in rows if "continuous" in r]
        for i, row in enumerate(booked):
            last = i + 1 == len(booked)
            nxt = row if last else booked[i+1]
            self.buffer.append((row["priced_obs"], row["options"][0], project(row["continuous"])/LAST,
                                row["reward"]/C["reward_scale"], nxt["priced_obs"], nxt["options"][0],
                                0. if last else P["gamma"]))
        actor, critic = [], []
        history = list(self.buffer)
        for _ in batches(self.rng, len(booked), D["passes"]):
            ids = self.rng.choice(len(history), min(C["batch"], len(history)), replace=False)
            x, s, b, r, y, t, g = [torch.tensor(np.asarray(col), dtype=torch.float32)
                                    for col in zip(*(history[i] for i in ids))]
            s, t = s[:, None, None], t[:, None, None]
            selected = torch.zeros((len(x), 1), dtype=torch.long)
            with torch.no_grad():
                p = tick(self.targets[0](y, t, selected))
                target = r + g * self.targets[1](y, t, selected, p).flatten()
            q_loss = torch.nn.functional.mse_loss(self.q(x, s, selected, b[:, None]).flatten(), target)
            optimize(q_loss, self.opt[1])
            self.q.requires_grad_(False)
            u = self.lower(x, s, selected)
            # Straight-through derivative for the discrete execution price.
            action = u + (tick(u)-u).detach()
            a_loss = -self.q(x, s, selected, action).mean()
            optimize(a_loss, self.opt[0])
            self.q.requires_grad_(True)
            with torch.no_grad():
                for target_net, source in zip(self.targets, (self.lower, self.q)):
                    for a, z in zip(target_net.parameters(),source.parameters()):
                        a.lerp_(z,D["tau"])
            actor.append(a_loss.item())
            critic.append(q_loss.item())
        return dict(lower_n=len(booked), updates=len(actor), replay=len(history),
                    actor_loss=float(np.mean(actor)) if actor else None,
                    critic_loss=float(np.mean(critic)) if critic else None)


def fit(task):
    ds, seed, dest, checks, protocol = task
    path = dest / ds / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "trained.json").exists():
        meta = json.loads((path / "trained.json").read_text())
        assert meta["protocol_sha256"] == protocol
        assert all(sim.digest(path / f) == d for f, d in meta["hashes"].items())
        return ds, seed, meta["best_episode"], "verified"
    start = monotonic()
    restore = fast_calendar.install()
    try:
        models = [PriceOnly(ds, seed, dc) for dc in range(4)]
        train_hw = history_ext.training_hw(ds)
        val_hw = sim.history.hardware(ds, "validation")
        val_seed = seed + 999983
        valid = sim.history.inputs(ds, "validation", val_seed)
        records, best = [], -np.inf
        for ep in range(max(checks)+1):
            phases = (["train"] if ep else []) + (["validation"] if ep in checks else [])
            for phase in phases:
                if phase == "train":
                    sample = seed + (ep-1)*C["training_seed_stride"]
                    x, hours, off = history_ext.inputs(ds, sample)
                    hw, cpu = train_hw
                else:
                    sample = val_seed
                    x, hours, off = valid
                    hw, cpu = val_hw
                y, audit, meters, stats = sim.play(ds,off,sample,"mahrl",models,x,hours,hw,cpu,phase)
                assert audit["verified"] and audit["reward_error"] < 1e-7
                assert y["quotes"].query("public").unit_price.isin(GRID).all()
                assert not y["prebid"].reason.eq("policy_pass").any()
                summary, details = sim.metrics(y, dict(window=phase,seed=seed,layout="past",arm="mahrl"),
                                               hours,audit,meters)
                score = float(np.mean([c["public_margin"] for c in details]))
                assert np.isfinite(score)
                for c, learn in zip(details, stats, strict=True):
                    records.append(dict(**c, **learn, dataset=ds, episode=ep, sample_seed=sample,
                                        audit_error=audit["reward_error"], mean_public_margin=score))
                if phase == "validation":
                    assert not any(stats)
                    if score > best:
                        best, episode = score, ep
                        hashes = snapshot(path,models)
                    if ep == 0:
                        initial = score
                table(path / "learning.csv", records)
                print(ds,seed,ep,phase,round(score,5),"elapsed",round(monotonic()-start,2),flush=True)
        safe(path / "trained.json",dict(dataset=ds,seed=seed,arm="mahrl",episodes=max(checks),
                                       best_episode=episode,best_validation=best,initial_validation=initial,
                                       training_seconds=monotonic()-start,hashes=hashes,protocol_sha256=protocol,
                                       warm_start=[dict(episode=m.warm_episode,sha256=m.warm_digest) for m in models]))
        return ds, seed, episode, best
    except Exception:
        (path/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        restore()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    root = ADAPTED.with_name("rl_smoke") if args.smoke else ADAPTED
    root.mkdir(parents=True,exist_ok=True)
    calendar = json.loads((V6/"calendar_verified.json").read_text())
    assert calendar["exact"] and sim.digest(Path(fast_calendar.__file__)) == calendar["source_sha256"]
    checks = (0,1) if args.smoke else VALIDATE
    seeds = [101] if args.smoke else C["seeds"]
    config = dict(smoke=args.smoke, validation_episodes=list(checks), seeds=seeds, grid=list(GRID),
                  base="V6 long_run validation best by dataset,seed,DC", slot="risk_min", retail_only=True,
                  input_significant_digits=6, subcontractor="fp", gamma=P["gamma"], ddpg=D, reward_scale=C["reward_scale"],
                  selection="earliest maximum mean validation public margin across 4 sites; no test calls",
                  train_prefix=history_ext.SPEC["prefix_hours"], protocol_v6=sim.digest(V6/"protocol.json"),
                  source_sha256={f.name:sim.digest(f) for f in (Path(__file__),Path(__file__).with_name("rl.py"))})
    fn = root/"protocol.json"
    if fn.exists():
        assert json.loads(fn.read_text()) == config
    else:
        safe(fn, config)
    tasks = [(ds,seed,root,checks,sim.digest(fn)) for ds in history_ext.SPEC["prefix_hours"] for seed in seeds]
    for ds in history_ext.SPEC["prefix_hours"]:
        sim.history._past(ds)
    with ProcessPoolExecutor(min(args.workers,len(tasks))) as pool:
        for pending in as_completed([pool.submit(fit,t) for t in tasks]):
            print("done",pending.result(),flush=True)


if __name__ == "__main__":
    main()
