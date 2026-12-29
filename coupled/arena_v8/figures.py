"""Plots from logged decisions. Forecast data are not used to reconstruct cash."""
from concurrent.futures import ThreadPoolExecutor
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from .analyze import ROOT,OUT,par,save
from .demand import CONFIG

FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
colors=['#2869A7','#D35518','#168274','#8548A0']
mpl.rcParams.update({'font.family':['Noto Sans CJK SC', 'DejaVu Sans'],
        'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#425467',
        'text.color':'#213346','axes.labelcolor':'#213346','xtick.color':'#425467','ytick.color':'#425467',
        'pdf.fonttype':42,'axes.unicode_minus':False,'legend.frameon':False,'axes.titlepad':18,
        'xtick.direction':'out','ytick.direction':'out'})

def axes(y):
    fig,ax=plt.subplots(figsize=(8.4,4.7),layout='constrained')
    ax.set_ylabel(y,labelpad=9)
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.7,color='#D9E0E6')
    return fig,ax

def finish(fig,ax,title,name,n=2):
    ax.set_title(title,loc='left',fontweight='bold',fontsize=15)
    ax.legend(ncol=n,fontsize=10,handlelength=2,loc='best')
    for suffix in ('png','pdf'):fig.savefig(FIG/f'{name}.{suffix}',dpi=205,bbox_inches='tight')
    plt.close(fig)

def trajectory(x):
    t=par(ROOT/x.folder,'quotes',['time','dc','public','unit_price'])
    t=t[t.public & t.dc.eq(x.target-1)].copy()
    t['block']=np.floor(t.time/6).astype(int)
    return t.groupby('block').unit_price.agg(['sum','count']).reset_index().assign(
        window=x.window,opp=x.opp,seed=x.seed,dc=x.target)

def charts():
    sw=pd.read_csv(OUT/'switch_paths.csv').query('arm=="joint"')
    with ThreadPoolExecutor(max_workers=6) as ex: data=pd.concat(list(ex.map(trajectory,sw.itertuples())))
    save(data,'switch_bins')
    g=data.groupby(['window','seed','opp','block'])[['sum','count']].sum().reset_index()
    g['quoted']=g['sum']/g['count']
    b=save(g.groupby(['window','opp','block']).agg(bid=('quoted','mean'),seeds=('quoted','size'),quotes=('count','sum')).reset_index(),'switch_curve')
    flow=[]; grid=[]
    main=pd.read_csv(OUT/'main_paths.csv').query('arm=="joint"')
    for window in CONFIG['windows']:
        name=window.replace(' ','_')
        if window.startswith('Kestrel'):
            fig,ax=axes('观察中心报价（澳元/卡时）')
            for i,(label,ref) in enumerate([('up','对手从 0.30 调到 0.60'),('low','对手保持 0.30'),('down','对手从 0.60 调到 0.30'),('high','对手保持 0.60')]):
                u=b[b.window.eq(window)&b.opp.eq(label)].set_index('block').reindex(range(28))
                start=0 if i in (0,2) else 14
                ax.plot(np.arange(3,168,6)[start:],u.bid.to_numpy()[start:],color=colors[i],lw=2 if i%2==0 else 1.4,
                        marker=['o','s','^','D'][i],ms=4,mfc='white',mew=1.3,ls='-' if i%2==0 else '--',label=ref)
            ax.axvline(84,color='#626D79',ls=':',lw=1.2)
            ax.set(xlim=(0,168),ylim=(.05,.77),xticks=range(0,169,12),xlabel='测试时间（小时）  ·  每 6 小时统计一次，虚线对照从第 84 小时分开')
            finish(fig,ax,window+'   对手改价后，观察中心如何报价',name+'_response')
        prof=[]; energy=[]
        for r in main[main.window.eq(window)].itertuples():
            z=par(ROOT/r.folder,'ledger')
            z['net']=z.amount*np.where(z['item'].isin(['revenue','sold','credit_in']),1,-1)
            z['h']=np.ceil(z.time).astype(int)
            ledger=z.pivot_table(index='h',columns='dc',values='net',aggfunc='sum',fill_value=0).reindex(index=range(361),columns=range(4),fill_value=0).cumsum()
            assert abs(ledger.iloc[-1].mean()-r.profit)<1e-7
            ledger.columns=['DC'+str(i+1) for i in range(4)]
            prof.append(ledger)
            flow.append(ledger.reset_index().assign(window=window,seed=r.seed))
            d=par(ROOT/r.folder,'grid').query('0<=q<672').copy()
            energy.append(d[['q','base_price']+['price'+str(i+1) for i in range(4)]+['mw'+str(i+1) for i in range(4)]].assign(seed=r.seed,window=window))
        grid+=energy
        avg=sum(prof)/len(prof)
        fig,ax=axes('累计经营利润（澳元）')
        for i,col in enumerate(avg):
            ax.plot(avg.index[:169],avg[col].iloc[:169],color=colors[i],lw=1.7,label=col,linestyle=['-','--','-.',':'][i])
        ax.set(xlim=(0,168),xticks=range(0,169,12),xlabel='测试时间（小时）  ·  截至第 168 小时，未计后续清尾')
        finish(fig,ax,window+'   四家中心的累计经营利润',name+'_profit',4)
        df=pd.concat(energy).groupby('q').mean(numeric_only=True)
        df=df.groupby(df.index//24).mean()
        for typ,y,title,scale in [('mw','用电功率（千瓦）','各中心实际用电',1000),('price','结算电价（澳元/兆瓦时）','各中心节点电价',1)]:
            fig,ax=axes(y)
            for i in range(4):
                ax.plot(np.arange(3,168,6),df[typ+str(i+1)]*scale,color=colors[i],lw=1.7,ms=4,mfc='white',
                        linestyle=['-','--','-.',':'][i],marker=['o','s','^','D'][i],label='DC'+str(i+1))
            ax.set(xlim=(0,168),xticks=range(0,169,12),xlabel='测试时间（小时）  ·  每 6 小时平均')
            finish(fig,ax,window+'   '+title,name+'_'+typ,4)
    save(pd.concat(flow),'cash_hour')
    save(pd.concat(grid),'meter')
    return b

if __name__=='__main__':charts()
