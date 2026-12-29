"""Compare the effect of enabling bilateral trade within P2P-CSM."""
def site_effect(common,pdf):
    import pandas as pd
    import numpy as np
    f=common.plt.figure(figsize=(13.5,8.6))
    common.head(f,'开放交易以后，哪家中心多赚了钱？','同一订单归属和电网下，用 P2P-CSM 减去 P2P-Local。圆点为单个种子的利润差，菱形为五个种子的均值。','含清尾  /  AUD')
    df=pd.read_csv(common.res/'per_center.csv')
    m=df.pivot(index=['offset','dc','seed'],columns='method',values='profit')
    d=(m['P2P-CSM']-m['P2P-Local']).unstack('seed').reset_index()
    d['mean']=d.iloc[:,2:].mean(axis=1)
    d['std']=d.iloc[:,2:7].std(axis=1)
    for c in ['sent','received']:
        d[c]=df[df.method=='P2P-CSM'].groupby(['offset','dc'])[c].mean().values
    d.to_csv(common.res/'center_trade_effect.csv',index=False)
    for k,o in enumerate(common.names):
        x=.085+.49*(k%2); y=.53-.39*(k//2)
        a=f.add_axes([x,y,.30,.257])
        z=d[d.offset==o].sort_values('dc')
        common.label(f,x-.034,y+.305,common.names[o],common.navy,12,True)
        common.label(f,x+.376,y+.305,'平均利润变化',common.muted,10,False,'right')
        for j,row in enumerate(z.itertuples(index=False)):
            mean=row.mean
            clr=common.teal if mean>0 else common.red if mean<0 else common.muted
            steps=z.iloc[j,2:7].to_numpy(float)
            if not steps.any():steps[:]=0
            a.plot([steps.min(),steps.max()],[3-j]*2,c=common.grid,lw=4,solid_capstyle='round',zorder=2)
            a.scatter(steps,3-j+np.linspace(-.14,.14,5),color='#778FAB',s=27,lw=.55,ec='white',zorder=3)
            a.scatter([mean],[3-j],s=80,marker='D',color=clr,lw=1.2,ec='white',zorder=4)
            common.label(f,x+.376,y+.257*(3.5-j)/4,f'{mean:+.2f}' if mean else '0.00',clr,12,True,'right')
        a.axvline(0,c='#718395',lw=1)
        a.grid(axis='x',color=common.grid,lw=.7)
        a.set_yticks([3,2,1,0],['DC1','DC2','DC3','DC4'])
        a.set_ylim(-.5,3.5);a.margins(x=.07);a.xaxis.set_major_locator(common.MaxNLocator(5))
        if o==2160:a.set_xlim(-1,1)
    common.label(f,.035,.04,'各面板横轴范围不同。右侧数字是该中心七天订单及后续清尾的利润变化。负值表示开放交易后利润减少。',common.muted,10)
    common.finish(f,'profit_by_dc',pdf)
