"""Optional decision-side valuation. All prices come from the public contract menu."""
import numpy as np

def draws(j):
    if not j.samples: raise ValueError('missing public history')
    return np.asarray(j.samples,dtype=float)

def customer_loss(j,completed):
    return np.where(completed>j.hard,j.termination,
                    np.maximum(0.,completed-j.due)*j.late_rate)

def cash_factor(j,completed,eta,c):
    """Expected fraction of gross invoice retained, accounting for non-delivery and credit."""
    limit=np.maximum(j.due,eta)
    fraction=np.where(completed>j.hard,1.,np.clip((completed-limit)/c['credit_hours'],0.,1.))
    return (completed<=j.hard).astype(float)-c['credit_cap']*fraction

def buyer_cost(j,eta,payment,fee,c):
    complete=eta-j.est+draws(j)
    retain=cash_factor(j,complete,eta,c)
    risk=customer_loss(j,complete).mean()
    return float(fee+risk+retain.mean()*payment),float(risk),float((complete>j.hard).mean())

def cost_schedule(j,starts,cost,c,remote):
    # Preserve the same marginal electricity forecast and change only the
    # valuation of lateness or of the contingent payment.
    done=starts[:,None]+draws(j)[None,:]
    if not remote:return cost+customer_loss(j,done).mean(axis=1)
    eta=starts[:,None]+j.est+j.return_h
    retain=cash_factor(j,done+j.return_h,eta,c).mean(axis=1)
    # An agreement with no positive expected receipt is unattractive to this probe.
    return np.divide(cost,retain,out=np.full_like(cost,np.inf),where=retain>1e-9)
