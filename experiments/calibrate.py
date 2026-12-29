"""Offline sizing audit. No job durations or future completion fields are read."""
from experiments.gpu import CFG, BASE
import pandas as pd
import numpy as np

def main():
    settings=CFG['calibration']
    records=[]
    for name,groups in CFG['capacity_per_dc'].items():
        d=pd.read_csv(BASE/f'{name}.csv.gz',usecols=['arrival_time','gpu_type','gpu_count','forecast'])
        horizon=d.arrival_time.max()-d.arrival_time.min()
        for sku,capacity in groups.items():
            x=d[d.gpu_type==sku]
            k=x.gpu_count.max()+10000
            floor=settings['minimum_mixed' if len(groups)>1 else 'minimum']
            for _ in range(100):
                y=x[x.gpu_count<=k]
                demand=(y.forecast*y.gpu_count).sum()/horizon
                sized=max(floor,int(np.ceil(demand/(4*settings['mean_speed']*settings['target']))))
                if sized==k: break
                k=sized
            records.append(dict(trace=name,type=sku,submitted=len(x),fits_gpu=len(y),
                            predicted_cards=demand,calibrated=k,configured=capacity))
    a=pd.DataFrame(records)
    print(a.to_string(index=False))
    a.to_csv('results/sizing.csv',index=False)
if __name__=='__main__': main()
