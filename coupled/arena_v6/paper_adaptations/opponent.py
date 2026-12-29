"""Price policies inspired by Liu et al. (2026), not a reproduction of UAV routing.

The article's abstract identifies DRON-D3QN and NFSP-D3QN. See sources/liu.md
for the published components used here and the choices made for this market.
An instance belongs to one operator. Only the caller supplies settled outcomes.
"""
from copy import deepcopy
from dataclasses import dataclass, asdict
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Settings:
    gamma: float = 0.95
    lr: float = 0.001
    batch: int = 64
    replay: int = 8192
    reservoir: int = 4096
    eta: float = 0.25
    initial_epsilon: float = 0.30
    final_epsilon: float = 0.05
    decay_decisions: int = 2500
    target_period: int = 40
    draws_per_update: int = 8
    max_gradient: float = 5.0


class Dueling(nn.Module):
    """DRON-concat uses a separate peer encoder. NFSP uses one joint encoder."""
    def __init__(self, dim, actions, dron):
        super().__init__()
        if dron:
            self.local = nn.Sequential(nn.Linear(dim - 12, 32), nn.ReLU())
            self.peers = nn.Sequential(nn.Linear(12, 16), nn.ReLU())
        else:
            self.local = nn.Sequential(nn.Linear(dim, 48), nn.ReLU())
            self.peers = None
        self.mix = nn.Sequential(nn.Linear(48, 32), nn.ReLU())
        self.value = nn.Linear(32, 1)
        self.advantage = nn.Linear(32, actions)

    def forward(self, x):
        if self.peers is None:
            z = self.local(x)
        else:
            z = torch.cat([self.local(x[..., :-12]), self.peers(x[..., -12:])], -1)
        h = self.mix(z)
        adv = self.advantage(h)
        return self.value(h) + adv - adv.mean(-1, keepdim=True)


@torch.no_grad()
def double_target(online, target, obs, mask, reward, done, gamma):
    """Select with the online Q network, evaluate with the lagged target Q."""
    best = online(obs).masked_fill(~mask, -torch.inf).argmax(-1, keepdim=True)
    value = target(obs).gather(-1, best).squeeze(-1)
    return reward + gamma * value.masked_fill(done, 0.0)


class Opponent:
    def __init__(self, kind, dim, n_prices, seed, settings=Settings()):
        if kind not in ('dron', 'nfsp') or dim <= 12 or n_prices < 1:
            raise ValueError('Expected dron/nfsp, local features, 12 peer features and a price set')
        self.kind, self.dim, self.n, self.cfg = kind, dim, n_prices, settings
        seeds = np.random.SeedSequence(int(seed)).spawn(5)
        self.policy_rng, self.replay_rng, self.sl_rng, self.eval_rng = (
            np.random.default_rng(s) for s in seeds[:4])
        # Isolate network initialization from other centers and the environment.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seeds[4].generate_state(1)[0]))
            self.q = Dueling(dim, n_prices, kind == 'dron')
            self.avg = (nn.Sequential(nn.Linear(dim, 48), nn.ReLU(),
                                      nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, n_prices))
                        if kind == 'nfsp' else None)
        self.target = deepcopy(self.q).requires_grad_(False)
        self.q_opt = self.sl_opt = None
        self.rl, self.sl = [], []
        self.steps = self.seen = self.seen_br = self.decisions = 0

    @property
    def epsilon(self):
        cfg = self.cfg
        fraction = min(1.0, self.decisions / cfg.decay_decisions)
        return cfg.initial_epsilon + fraction * (cfg.final_epsilon - cfg.initial_epsilon)

    @torch.inference_mode()
    def choose(self, obs, mask, train):
        valid = np.asarray(mask, dtype=bool)
        x = np.asarray(obs, dtype=np.float32)
        if valid.shape != (self.n,) or not valid.any():
            raise ValueError('Registration must supply at least one feasible price')
        if x.shape != (self.dim,) or not np.isfinite(x).all():
            raise ValueError('Invalid observation')
        rng = self.policy_rng if train else self.eval_rng
        br = self.avg is None or (train and rng.random() < self.cfg.eta)
        epsilon = self.epsilon if train and br else 0.0
        if train:
            self.decisions += 1
        state = torch.as_tensor(x)
        if br:
            if train and rng.random() < epsilon:
                a = int(rng.choice(np.flatnonzero(valid)))
            else:
                a = int(np.where(valid, self.q(state).numpy(), -np.inf).argmax())
        else:
            logits = self.avg(state).numpy().astype(np.float64)
            logits[~valid] = -np.inf
            probs = np.exp(logits - logits.max())
            a = int(rng.choice(self.n, p=probs / probs.sum()))
        return a, {'br': bool(br), 'epsilon': float(epsilon)}

    def _record(self, t):
        obs, mask, action, aux, reward, nxt, valid, terminal = t
        obs = np.array(obs, dtype=np.float32, copy=True)
        mask = np.array(mask, dtype=bool, copy=True)
        nxt = np.zeros_like(obs) if terminal else np.array(nxt, dtype=np.float32, copy=True)
        valid = np.zeros_like(mask) if terminal else np.array(valid, dtype=bool, copy=True)
        if (obs.shape != (self.dim,) or nxt.shape != obs.shape or mask.shape != (self.n,)
                or valid.shape != mask.shape or not 0 <= action < self.n or not mask[action]
                or not (terminal or valid.any()) or not math.isfinite(reward)
                or not np.isfinite(obs).all() or not np.isfinite(nxt).all()):
            raise ValueError('Invalid settled transition or infeasible chosen action')
        item = (obs, int(action), float(reward), nxt, valid, bool(terminal))
        if len(self.rl) < self.cfg.replay:
            self.rl.append(item)
        else:
            self.rl[self.seen % self.cfg.replay] = item
        self.seen += 1
        # Algorithm R samples uniformly from all past best response actions.
        if self.avg is not None and aux['br']:
            self.seen_br += 1
            sample = (obs, mask, int(action))
            if len(self.sl) < self.cfg.reservoir:
                self.sl.append(sample)
            else:
                pos = int(self.sl_rng.integers(self.seen_br))
                if pos < self.cfg.reservoir:
                    self.sl[pos] = sample

    def _batch(self, memory):
        idx = self.replay_rng.integers(len(memory), size=min(len(memory), self.cfg.batch))
        return [torch.from_numpy(np.asarray(col)) for col in zip(*(memory[i] for i in idx))]

    def _step(self, loss, net, opt):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), self.cfg.max_gradient, error_if_nonfinite=True)
        opt.step()
        return loss.item()

    def learn(self, transitions):
        """Apply a batch of settled transactions after the episode, in decision order."""
        before = self.seen
        for transition in transitions:
            self._record(transition)
        n = math.ceil((self.seen - before) / self.cfg.draws_per_update)
        if n and self.q_opt is None:
            self.q_opt = torch.optim.Adam(self.q.parameters(), lr=self.cfg.lr)
            if self.avg is not None:
                self.sl_opt = torch.optim.Adam(self.avg.parameters(), lr=self.cfg.lr)
        td = sl = 0.0
        for _ in range(n):
            x, a, r, nxt, valid, terminal = self._batch(self.rl)
            y = double_target(self.q, self.target, nxt, valid, r.float(), terminal, self.cfg.gamma)
            q = self.q(x).gather(1, a[:, None]).squeeze(1)
            td += self._step(F.smooth_l1_loss(q, y), self.q, self.q_opt)
            if self.sl:
                sx, sm, sa = self._batch(self.sl)
                logits = self.avg(sx).masked_fill(~sm, -torch.inf)
                sl += self._step(F.cross_entropy(logits, sa), self.avg, self.sl_opt)
            self.steps += 1
            if self.steps % self.cfg.target_period == 0:
                self.target.load_state_dict(self.q.state_dict())
        return dict(steps=self.steps, updates=n, transitions=self.seen, replay=len(self.rl),
                    br_observations=self.seen_br, reservoir=len(self.sl),
                    td_loss=td / max(1, n), sl_loss=sl / max(1, n), epsilon=self.epsilon)

    def save(self, path):
        """Inference-only checkpoint. No data from the training queue is required."""
        torch.save(dict(kind=self.kind, dim=self.dim, n=self.n, config=asdict(self.cfg),
                        q=self.q.state_dict(), avg=None if self.avg is None else self.avg.state_dict()),
                   path)

    def load(self, path):
        """Load weights into a new actor. Sampling uses the caller's evaluation seed."""
        state = torch.load(path, map_location='cpu', weights_only=True)
        if (state['kind'], state['dim'], state['n']) != (self.kind, self.dim, self.n):
            raise ValueError('Incompatible pricing policy or feature space')
        self.q.load_state_dict(state['q'])
        self.target.load_state_dict(state['q'])
        if self.avg is not None:
            self.avg.load_state_dict(state['avg'])
        return self
