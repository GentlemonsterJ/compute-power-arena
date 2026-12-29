"""Synthetic within-day timing diagnostic, retaining the market clock and daily totals."""
import json
import math
import numpy as np
from dataclasses import replace
from pathlib import Path
DAY=json.loads(Path(__file__).with_name('daily.json').read_text())

def stagger(jobs, w, k):
    # A separate, reproducible phase. Never read actual duration or an outcome.
    phase=np.random.default_rng([DAY['seed_stream'],k]).uniform(0,24)
    freq=2*math.pi/24
    def desired(job):
        peak=phase+6*job.owner
        # Invert the normalized integrated arrival intensity, separately per owner.
        u=(job.arrival-w)%24
        lo=0.;hi=24.
        for _ in range(32):
            x=(lo+hi)/2
            h=x+DAY['amplitude']*(math.sin(freq*(x-peak))+math.sin(freq*peak))/freq
            if h<u:lo=x
            else:hi=x
        return int((job.arrival-w)//24),lo,job.id
    shifted=[]
    for new,source in zip(jobs,sorted(jobs,key=desired),strict=True):
        dt=new.arrival-source.arrival
        assert int((source.arrival-w)//24)==int((new.arrival-w)//24)
        shifted.append(replace(source,arrival=new.arrival,earliest=new.arrival,due=source.due+dt,hard=source.hard+dt))
    assert [j.arrival for j in jobs]==[j.arrival for j in shifted]
    return shifted

