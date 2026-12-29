"""Apply artificial site conditions. Labels are coupled only among same-second arrivals."""
import numpy as np,json
from pathlib import Path
from dataclasses import replace
from itertools import groupby
from stream import MODEL
SITE=json.loads((Path(__file__).parent/'configs/sites.json').read_text())
def profile(s,cfg,ds):
    if not cfg.get('sites'):return
    mode=cfg['sites'];roll=cfg.get('roll',0)
    def get(key):return np.roll(SITE[key],roll)
    weights=get('weights' if mode in ['capacity','combo'] else 'uniform')
    total=s.cap.sum()
    exact=total*weights
    cap=np.floor(exact).astype(int)
    cap[np.argsort(cap-exact,kind='stable')[:total-cap.sum()]]+=1
    assert cap.sum()==total and cap.min()>=1
    s.cap=cap
    if mode in ['combo','efficiency']:
        pue=get('pue');active=get('active')
    else:
        pue=np.full(4,np.mean(MODEL['pue']));active=np.full(4,MODEL['active_tdp'])
    fixed=get('fixed_w')/1000 if mode in ['combo','base'] else MODEL['it_per_card_kW']
    hw=MODEL[ds]
    s.idle=cap*pue*(hw["idle_gpu_kW"]+fixed)/1000
    s.beta=pue*(active*hw["tdp_kW"]-hw["idle_gpu_kW"])/1000
    if mode in ['combo','network']:
        s.rules['transfer_aud_GB']=(get('fee_factor')*s.rules['transfer_aud_GB']).tolist()
        s.rules['links']=list(zip(get('network_mbps').tolist(),get('rtt_seconds').tolist()))
    if roll:
        s.jobs=tuple(replace(j,owner=(j.owner+roll)%4) for j in s.jobs)
    if mode in ['combo','classes']:
        out=[]
        for time,simultaneous in groupby(s.jobs,key=lambda j:j.arrival):
            cohort=list(simultaneous)
            if time>=s.w:
                pri=SITE['urgent_to_flexible_order']
                owners=sorted([j.owner for j in cohort],key=lambda i:pri.index((i-roll)%4))
                byclass=sorted(range(len(cohort)),key=lambda k:['Urgent','Standard','Flexible'].index(cohort[k].tier))
                for i,k in zip(owners,byclass):cohort[k]=replace(cohort[k],owner=i)
            out.extend(cohort)
        s.jobs=tuple(out)
