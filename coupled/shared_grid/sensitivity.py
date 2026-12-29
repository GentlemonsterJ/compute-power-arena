"""Separate structural sensitivity. Never used to set capacities or the reported tariff."""
from sim import *

def job(t):
    ds,seed,m,scale=t
    vals,c=simulate((ds,'medium',seed,m,True),save=False,price_scale=scale)
    return dict(scale=scale,**vals)
if __name__=='__main__':
    if '--retry' in sys.argv:
        CFG['tariff_max']=240
    with ProcessPoolExecutor(max_workers=CFG['workers']) as p:
        a=pd.DataFrame(p.map(job,product(CFG['datasets'],CFG['seeds'],['S3','ND','S4'],[.5,1.,2.])))
    df=pd.read_csv(R/'holdout.csv')
    both=a[a.scale==1].merge(df,on=['dataset','seed','method','tier'])
    for key in ['profit','cost','peak','coverage','plan_over','traded','electricity','price_mae','convergence']:
        np.testing.assert_allclose(both[key+'_x'],both[key+'_y'],atol=1e-7)
    a.to_csv(R/('sensitivity_retry.csv' if '--retry' in sys.argv else 'sensitivity.csv'),index=False)
    print(a.groupby(['dataset','method','scale'])[['profit','coverage','traded','failed_days']].mean().round(3))
