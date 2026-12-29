"""Extra controls for small payoff gaps and the price part of the feedback effect."""
from inputs_sg import *
from scipy.stats import t
from game_tables import changes,keys
def compare():
    d=pd.read_csv(R/'game_raw.csv')
    rows=[]
    for name,q in [('all',d),('trade_only',d.query("timing==1 and method!='ND'")),('time_only',d.query("access==1 or method=='ND'"))]:
        b=changes(q,keys)
        for (ds,m),f in b.groupby(['dataset','method']):
            rows.append(dict(menu=name,dataset=ds,method=m,observations=len(f),over_001=(f.regret>.01).sum(),
                   over_1=(f.regret>1).sum(),over_10=(f.regret>10).sum(),over_100=(f.regret>100).sum(),
                   mean_regret=f.regret.mean(),median_regret=f.regret.median(),max_regret=f.regret.max()))
    pd.DataFrame(rows).to_csv(R/'action_thresholds.csv',index=False)
    outputs=[]
    for w in ['main','holdout']:
        f=pd.read_csv(R/(w+'.csv'))
        for key,q in f.groupby(['dataset','tier','seed']):
            x=q.set_index('method')
            n=CFG['N']
            delta=x.profit.S4-x.profit.S2
            capacity_cost=x.scarcity_charge.S4/n
            outputs.append(dict(window=w,dataset=key[0],tier=key[1],seed=key[2],total_effect=delta,
            capacity_charge_effect=-capacity_cost,remaining=delta+capacity_cost))
    pd.DataFrame(outputs).to_csv(R/'tariff_split.csv',index=False)
if __name__=='__main__':compare()
