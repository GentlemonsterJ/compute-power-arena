"""Seller side MAHRL. The four actor/critic classes are the authors' original PyTorch modules."""
from copy import deepcopy
from collections import deque
import json
from pathlib import Path

import torch
from torch import nn
import numpy as np


C = json.loads(Path(__file__).with_name("config.json").read_text())
P, D = C["ppo"], C["ddpg"]
S = len(C["selection"])
FEATURES = 6
PASS = S-1

def advantage(reward, value, gamma, lam):
    """One fully settled trajectory, zero bootstrap at terminal."""
    adv = torch.empty_like(value)
    running = future = 0.
    for t in reversed(range(len(reward))):
        running = reward[t] + gamma*future - value[t] + gamma*lam*running
        adv[t] = running
        future = value[t]
    return adv

def optimize(loss, optimizer):
    if not torch.isfinite(loss):
        raise ArithmeticError("nonfinite loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(optimizer.param_groups[0]['params'], C["max_gradient_norm"],error_if_nonfinite=True)
    optimizer.step()

def batches(rng, n, epochs):
    for _ in range(epochs):
        order = rng.permutation(n)
        for k in range(0,n,C['batch']):
            yield order[k:k+C['batch']]

class Hierarchy:
    def __init__(self, dim, seed):
        from .sources.mahrl.model.actor import SelectionNet, PriceNet
        from .sources.mahrl.model.critic import SelectionValueNet, PriceQNet
        self.rng = np.random.default_rng(seed)
        h = C["hidden"]
        # Each federation processes its own option set. No pooling of hidden peer states.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.upper = SelectionNet(dim, FEATURES, h[0], S, C["heads"], use_communication=False)
            self.lower = PriceNet(dim, FEATURES, h[1])
            self.value = SelectionValueNet(dim, FEATURES, h[2])
            self.q = PriceQNet(dim, FEATURES, h[3])
        self.targets = [deepcopy(n).requires_grad_(False) for n in [self.lower,self.q]]
        self.models = [self.upper,self.lower,self.value,self.q]
        self.opt = None
        self.buffer = deque(maxlen=D['capacity'])
        self.steps = 0

    def dist(self, state, opts, mask):
        logits = self.upper(state, opts, mask).squeeze(1)
        return torch.distributions.Categorical(logits=logits.masked_fill(~mask[:,0],-torch.inf))

    @torch.no_grad()
    def select(self, obs, options, valid, training):
        assert valid[PASS] and valid[:PASS].any()
        dist = self.dist(torch.from_numpy(obs[None]),torch.from_numpy(options[None,None]),
                         torch.from_numpy(valid[None,None]))
        probs = dist.probs[0].numpy().astype(float)
        k = int(self.rng.choice(S,p=probs/probs.sum()) if training else probs.argmax())
        return k,float(dist.logits[0,k]),probs.tolist()

    @torch.no_grad()
    def price(self, obs, opts, k, training):
        assert k!=PASS
        x = float(self.lower(torch.from_numpy(obs[None]),torch.from_numpy(opts[None,None]),
                             torch.tensor([[k]])).item())
        if training:
            sigma = D['sigma_start']+(D['sigma_end']-D['sigma_start'])*min(1.,self.steps/D['anneal_steps'])
            x += self.rng.normal(0.,sigma)
            self.steps += 1
        return float(np.clip(x,0,1))

    def learn(self, rows):
        if not rows:
            return dict(upper_n=0,lower_n=0)
        if self.opt is None:
            self.opt = [torch.optim.Adam(list(self.upper.parameters())+list(self.value.parameters()),lr=P['lr']),
                        torch.optim.Adam(self.lower.parameters(),lr=D['lr']),
                        torch.optim.Adam(self.q.parameters(),lr=D['lr'])]
        def tensor(field):
            return torch.as_tensor(np.asarray([r[field] for r in rows]))
        z = tensor('obs')
        opt = tensor('options')[:,None]
        mask = tensor('mask')[:,None]
        a = tensor('action')
        old = tensor('logp').float()
        reward = tensor('reward').float()/C['reward_scale']
        with torch.no_grad():
            base = self.value(z,opt).flatten()
            adv = advantage(reward,base,P['gamma'],P['gae'])
            ret = adv+base
            adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        losses = []
        for ix in batches(self.rng,len(rows),P['epochs']):
            d = self.dist(z[ix],opt[ix],mask[ix])
            ratio = (d.log_prob(a[ix])-old[ix]).exp()
            pg = -torch.minimum(ratio*adv[ix],ratio.clamp(1-P['clip'],1+P['clip'])*adv[ix]).mean()
            val = nn.functional.smooth_l1_loss(self.value(z[ix],opt[ix]).flatten(),ret[ix])
            loss = pg + P['value']*val - P['entropy']*d.entropy().mean()
            optimize(loss,self.opt[0])
            losses.append(float(loss.detach()))

        # The lower layer's next decision is the next submitted quote, never a masked action.
        lower = [i for i,r in enumerate(rows) if 'continuous' in r]
        for t,i in enumerate(lower):
            last = t+1==len(lower)
            j = i if last else lower[t+1]
            r,s = rows[i],rows[j]
            self.buffer.append((r['priced_obs'],r['options'],r['action'],r['continuous'],
                                r['reward']/C['reward_scale'],s['priced_obs'],s['options'],s['action'],
                                0. if last else P['gamma']**(j-i)))
        qa,qc = [],[]
        if lower:
            buf = list(self.buffer)
            for _ in batches(self.rng,len(lower),D['passes']):
                ii = self.rng.choice(len(buf),min(C['batch'],len(buf)),replace=False)
                x,o,k,b,r,x2,o2,k2,g = [torch.as_tensor(np.asarray(col)) for col in zip(*(buf[i] for i in ii))]
                o,o2,k,k2 = o[:,None],o2[:,None],k[:,None],k2[:,None]
                with torch.no_grad():
                    nextp = self.targets[0](x2,o2,k2)
                    target = r.float()+g.float()*self.targets[1](x2,o2,k2,nextp).flatten()
                q_loss = nn.functional.mse_loss(self.q(x,o,k,b[:,None].float()).flatten(),target)
                optimize(q_loss,self.opt[2])
                self.q.requires_grad_(False)
                a_loss = -self.q(x,o,k,self.lower(x,o,k)).mean()
                optimize(a_loss,self.opt[1])
                self.q.requires_grad_(True)
                with torch.no_grad():
                    for tgt,src in zip(self.targets,(self.lower,self.q)):
                        for y,u in zip(tgt.parameters(),src.parameters()):
                            y.lerp_(u,D['tau'])
                qa.append(a_loss.item())
                qc.append(q_loss.item())
        return dict(ppo_loss=float(np.mean(losses)),upper_n=len(rows),lower_n=len(lower),
                    actor_loss=float(np.mean(qa)) if qa else None,critic_loss=float(np.mean(qc)) if qc else None,
                    replay_n=len(self.buffer))

    def save(self,path):
        torch.save([m.state_dict() for m in self.models],path)

    def load(self,path):
        for m,s in zip(self.models,torch.load(path,weights_only=True,map_location='cpu'),strict=True):
            m.load_state_dict(s)
            m.eval()
        return self
