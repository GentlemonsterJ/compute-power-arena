"""Exogenous assignment, independent of agent calls, outcomes and actual service times."""
from dataclasses import replace
from itertools import groupby
from pathlib import Path
import json
import numpy as np
import pandas as pd

from stream import INPUT, MODEL
from sites import SITE

CFG = json.loads(Path(__file__).with_name('profiles.json').read_text())
WAIT_H = CFG['local_delay_h']
CLASSES = CFG['classes']
CYCLE = np.asarray(CFG['cycle'], dtype=float)
MODES = ('legacy','mix','mobile_only','wait_only')


def probabilities(shares, hours, seed):
    """Rows of ownership probabilities. Smooth uses only exogenous clock and draws."""
    h = np.asarray(hours, dtype=float)
    if h.ndim != 1 or not np.isfinite(h).all() or (h < 0).any():
        raise ValueError('test-relative nonnegative hours required')
    if shares in ('A','B','C'):
        p = np.broadcast_to(CFG[shares], (h.size,4))
    elif shares == 'cycle':
        p = CYCLE[(h // 6).astype(int) % 4]
    elif shares == 'smooth':
        # Periodic linear interpolation between 03, 09, 15 and 21 hours.
        lhs = (h-3.)/6.
        left = np.floor(lhs).astype(int)
        alpha = (lhs-left)[:,None]
        base = (1-alpha)*CYCLE[left%4] + alpha*CYCLE[(left+1)%4]
        rho = CFG['smooth']['ar1']
        sigma = CFG['smooth']['stationary_log_sd']
        if abs(rho)>=1. or sigma<0.:raise ValueError('bad AR(1) parameters')
        rng = np.random.default_rng([seed,CFG['demand_stream']])
        t = np.floor(h).astype(int)
        # State 0 precedes hour 0. During each hour use only shocks through its start.
        z = rng.normal(0.,sigma,size=(t.max(initial=0)+2,4))
        innovation = np.sqrt(1-rho*rho)
        for i in range(1,len(z)):
            z[i] = rho*z[i-1] + innovation*z[i]
        noise = z[t] + (h-t)[:,None]*(z[t+1]-z[t])
        p = base*np.exp(noise)
        p /= p.sum(axis=1,keepdims=True)
    else:
        raise ValueError('unknown ownership mode')
    if (p<0).any() or not np.allclose(p.sum(axis=1),1.):
        raise ValueError('bad demand shares')
    return p


def _draws(s, cohort, seed):
    # Frozen streams are ordered by numeric ID in both datasets. Only read the
    # ID column through the last included record. No service labels or forecasts.
    ids = np.array([int(j.id) for j in cohort],dtype=np.int64)
    prefix = pd.read_parquet(INPUT/s.meta['source'],columns=['job_id'],
                            filters=[('job_id','<=',int(ids.max()))]).job_id.to_numpy()
    if np.any(np.diff(prefix)<=0):raise ValueError('monotone source ID order required')
    pos = np.searchsorted(prefix,ids)
    if np.any(pos==len(prefix)) or not np.array_equal(prefix[pos],ids):
        raise ValueError('missing ID in source')
    own = np.random.default_rng(seed+MODEL['owner_seed_offset']).random(len(prefix))[pos]
    typ = np.random.default_rng([seed,CFG['class_stream']]).random(len(prefix))[pos]
    return own,typ


def _assign_owners(batch, u, p):
    # Replicate stream.load and sites.profile. Paired variates are shared by
    # all ownership scenarios. The sorting below touches same-time orders only.
    bounds = (p / p.sum(axis=1,keepdims=True)*100.).cumsum(axis=1)
    bounds[:,-1] = 100.
    owner = ((u*100.)[:,None]>=bounds).sum(axis=1)
    priority = SITE['urgent_to_flexible_order']
    classes = ['Urgent','Standard','Flexible']
    for _,g in groupby(range(len(batch)),key=lambda i:batch[i].arrival):
        group = list(g)
        if len(group)>1:
            order = sorted(group,key=lambda i:classes.index(batch[i].tier))
            owner[order] = sorted(owner[group].tolist(),key=priority.index)
    return owner


def apply_profiles(s, mode, shares, seed):
    """Apply once to a freshly built V6_D case. Return labels for scheduling."""
    if mode not in MODES or shares not in ('A','B','C','cycle','smooth'):
        raise ValueError('unknown profile')
    if seed != s.meta['seed']:raise ValueError('seed mismatch')
    batch = [j for j in s.jobs if j.arrival>=s.w]
    if not batch:return {}
    if mode=='legacy' and shares=='B':return {str(j.id):'legacy' for j in batch}
    u,v = _draws(s,batch,seed)
    p = probabilities(shares,[j.arrival-s.w for j in batch],seed)
    own = _assign_owners(batch,u,p)
    if shares=='B' and any(j.owner!=o for j,o in zip(batch,own)):
        raise ValueError('V6_D baseline owner mismatched, check input case')
    weights = np.asarray(CFG['probabilities'],dtype=float)
    if len(weights)!=len(CLASSES) or np.any(weights<0) or not np.isclose(weights.sum(),1.):
        raise ValueError('invalid class probabilities')
    labels = np.searchsorted(np.cumsum(weights/weights.sum())[:-1],v,side='right')
    result={}
    changed={}
    for j,k,idx in zip(batch,own,labels,strict=True):
        label = CLASSES[idx]
        ability = CFG['mobile'][label] if mode in ('mix','mobile_only') else 'inherit'
        mobile = j.mobile if ability=='inherit' else ability
        if type(mobile) is not bool:raise ValueError('invalid migration option')
        changed[j.id] = replace(j,owner=int(k),mobile=mobile)
        result[str(j.id)] = label if mode in ('mix','wait_only') else 'legacy'
    if len(result)!=len(batch):raise ValueError('duplicate order')
    s.jobs = tuple(changed.get(j.id,j) for j in s.jobs)
    return result
