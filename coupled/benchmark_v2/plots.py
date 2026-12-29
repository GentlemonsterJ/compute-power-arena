from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parent
res=ROOT/'results'
figs=ROOT/'figures'
figs.mkdir(exist_ok=True)
for name in ('noto400','noto700'):
    fm.fontManager.addfont(ROOT.parent/f'shared_grid/fonts/{name}.ttf')
navy='#122E45'; muted='#4F687C';blue='#2156BF';teal='#007C74';amber='#B75710';red='#C44142'
grid='#DEE7F0';cols=[blue,teal,amber,'#854C99']
mpl.rcParams.update({'font.family':'Noto Sans SC','axes.unicode_minus':False,'axes.spines.top':False,
   'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'pdf.fonttype':42,
   'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'text.color':navy,
   'xtick.labelsize':9,'ytick.labelsize':9,'xtick.major.size':0,'ytick.major.size':0,
   'axes.axisbelow':True,'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':9})
R=pd.read_csv(res/'rounds.csv')
Dc=pd.read_csv(res/'centers.csv')
W=pd.read_csv(res/'windows.csv').set_index(['offset','method'])
Ms=['NDANE','P2P-CSM','P2P-Local']
names={288:'Kestrel  H100   /   W1',552:'Kestrel  H100   /   W2',1320:'Alibaba  A100   /   W1',2160:'Alibaba  A100   /   W2'}
avg=R.drop(columns=['dataset','seed','phase']).groupby(['offset','method','round']).mean()
rs=np.arange(1,169)
xt=[1,24,48,72,96,120,144,168]
def label(f,x,y,s,c=navy,n=11,b=False,ha='left'):
    f.text(x,y,s,va='center',ha=ha,color=c,fontsize=n,weight='bold' if b else 'normal')
def head(f,title,sub,tag):
    f.add_artist(Rectangle((0,0.986),1,.014,color=teal,transform=f.transFigure,lw=0))
    label(f,.035,.939,title,navy,21,True)
    label(f,.035,.892,sub,muted,11)
    label(f,.963,.942,tag,teal,12,True,ha='right')
def axis(ax,show=True,tail=False):
    ax.set_xlim(.4,360.6 if tail else 168.6)
    ax.set_xticks([1,84,168,264,360] if tail else xt)
    ax.grid(True,color=grid,lw=.7)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    if not show:ax.tick_params(labelbottom=False)
    if tail:ax.axvspan(168.5,360.5,color='#EFF3F7',zorder=-2)
def finish(f,name,pdf):
    f.savefig(figs/f'{name}.png',dpi=145,facecolor='white')
    pdf.savefig(f)
    plt.close(f)
def overview(pdf):
    f=plt.figure(figsize=(13.5,8.5))
    head(f,'D 组逐轮交易与利润变化','四个中心每小时重做一次计划。左图记录当轮实际转出的整单数，右图比较同一方法允许和禁止交易的累计利润。','5 个配对种子均值')
    for x,txt in [(.035,'窗口与资源'),(.267,'每轮转单量   /   笔'),(.629,'每中心累计利润差   /   AUD')]:
        label(f,x,.817,txt,navy,12,True)
    label(f,.965,.817,'含灰色清尾段',muted,10,False,'right')
    for i,o in enumerate(names):
        y=.646-i*.178
        w=W.loc[o,'P2P-CSM']
        g=avg.loc[o,'P2P-CSM'];h=avg.loc[o,'P2P-Local']
        d=(g.cumulative_profit-h.cumulative_profit)/4
        label(f,.035,y+.105,names[o],navy,12,True)
        label(f,.035,y+.065,f'{w.jobs_mean:,.0f} 单    ·    {w.cards_mean:.0f} 张卡',muted,10)
        label(f,.035,y+.021,f'共转单 {w.trades_mean:.1f} 笔',blue,11,True)
        a=f.add_axes([.267,y,.29,.12]);axis(a,show=i==3)
        a.bar(rs,g.trades.iloc[:168],width=.83,color=blue)
        a.set_ylim(0,2.4);a.set_yticks([0,1,2])
        if not g.trades.sum():
            a.text(84,1.22,'连续满载，无可出售配额',color=muted,ha='center',size=10)
        a=f.add_axes([.629,y,.26,.12]);axis(a,show=i==3,tail=True)
        a.axhline(0,color='#90A5B5',lw=.9)
        pos=teal if d.iloc[-1]>0 else red if d.iloc[-1]<0 else muted
        a.plot(d.index,d.values,lw=2,color=pos)
        a.fill_between(d.index,d.values,color=pos,alpha=.08)
        a.yaxis.set_major_locator(MaxNLocator(3,min_n_ticks=2))
        if not d.abs().max():a.set_ylim(-1,1)
        label(f,.965,y+.06,('0.00' if d.iloc[-1]==0 else f'{d.iloc[-1]:+.2f}'),pos,13,True,'right')
        f.add_artist(Line2D([.035,.965],[y+.149]*2,color=grid,lw=.8,transform=f.transFigure))
    label(f,.035,.041,'横轴为小时。第 1–168 小时有新订单，后 192 小时只执行和结算。利润差 = (P2P-CSM − P2P-Local) / 4，两个方法使用相同电网。',muted,10)
    finish(f,'overview',pdf)
def detailed(pdf,offsets,name,tag):
    f=plt.figure(figsize=(13.5,10.8))
    head(f,f'{name}   |   两个测试窗口的 168 轮决策','每一点为同一小时的五种子均值。曲线重叠表示两种方法在该指标上接近，灰色参考线表示局部供电上限。',tag)
    label(f,.68,.941,'━   NDANE · 本地调度',teal,11,True)
    label(f,.836,.941,'━   P2P-CSM · 可交易',blue,11,True)
    for k,o in enumerate(offsets):
        left=.071+k*.486
        b=avg.loc[o,'P2P-CSM'].iloc[:168];a=avg.loc[o,'NDANE'].iloc[:168]
        w=W.loc[o,'P2P-CSM']
        label(f,left,.842,f'W{k+1}    |    起点 +{o} h     ·     {w.jobs_mean:,.0f} 单     ·     需求 / 容量 {w.pressure_pct_mean:.1f}%',navy,12,True)
        for i,(field,ttl) in enumerate([('util_pct','GPU 利用率 (%)'),('backlog','轮初待开工任务 (笔)'),('price_spread','四中心最高与最低节点电价之差 (AUD/MWh)'),('pre_backup_max_pct','启用备用前，最繁忙线路的负载率 (%)'),('profit','当轮经营利润 (AUD / 中心)')]):
            x=f.add_axes([left,.675-i*.149,.408,.102])
            axis(x,show=i==4)
            x.set_title(ttl,fontsize=10)
            for z,c,ls,wd in [(b,blue,'-',1.45),(a,teal,'--',1.3)]:
                x.plot(rs,z[field]/(4 if i==4 else 1),lw=wd,c=c,ls=ls)
            if i==0:x.set_ylim(0,105);x.set_yticks([0,25,50,75,100])
            if i in [1,2]:x.set_ylim(0,max(.5,max(a[field].max(),b[field].max())*1.09))
            if i==3:
                x.axhline(100,color='#7A899B',ls=':',lw=1.3)
                x.set_ylim(60,125);x.set_yticks([60,80,100,120])
            if i==4:x.axhline(0,c=muted,lw=.7)
    label(f,.035,.025,'横轴为决策轮。节点价差按每 15 分钟取极差后求时均。使用共用和站点备用电源后，所有实际潮流均在限额以内。',muted,10)
    finish(f,name.split()[0].lower(),pdf)
def site(pdf,o):
    f=plt.figure(figsize=(13.5,9.6))
    head(f,names[o]+'    |    四家中心的执行与结算','P2P-CSM 单次回放，种子 101。每种颜色代表一家独立中心。买入表示将自己的任务交给其他中心处理。','逐中心回放')
    c=Dc[(Dc.offset==o)&(Dc.method=='P2P-CSM')&(Dc.seed==101)]
    for n in range(4):
        label(f,.62+.095*n,.892,'━   DC'+str(n+1),cols[n],11,True)
    for n,(key,title) in enumerate([('assigned_buy_h','实际转出 (预计 GPU·h)'),('assigned_sell_h','实际承接 (预计 GPU·h)'),('power_mw','执行功率 (kW)'),('price','节点电价 (AUD/MWh)'),('backlog','轮初待开工任务 (笔)'),('cumulative_profit','累计经营利润，含灰色清尾段 (AUD)')]):
        x=f.add_axes([.072+.49*(n%2),.636-.278*(n//2),.39,.186])
        tail=key=='cumulative_profit';axis(x,True,tail)
        x.set_title(title,fontsize=11)
        bottom=np.zeros(168)
        for i in range(4):
            sub=c[c.dc==i+1]
            if not tail:sub=sub.iloc[:168]
            if n<2:
                x.bar(rs,sub[key],bottom=bottom,color=cols[i],width=.9)
                bottom+=sub[key].values
            else:x.plot(sub['round'],sub[key]*(1000 if n==2 else 1),lw=1.2,color=cols[i])
        if n<2:
            x.set_ylim(0,max(1,bottom.max()*1.05))
            if not bottom.max():x.text(84,.5,'全周没有转单',ha='center',color=muted)
    label(f,.035,.018,'横轴为小时。转出和承接为同一批订单的两侧记录。电价为当小时四个结算时段的均值，实际电费分时计算。',muted,10)
    finish(f,'centers_'+str(o),pdf)
def render():
    import sys
    from round_map import round_map
    from site_effect import site_effect
    with PdfPages(ROOT/'D组逐轮图表.pdf') as pdf:
        round_map(pdf)
        overview(pdf)
        site_effect(sys.modules[__name__],pdf)
        detailed(pdf,[288,552],'Kestrel H100','')
        detailed(pdf,[1320,2160],'Alibaba A100','')
        for o in names:site(pdf,o)
        round_map(pdf,True)

if __name__=='__main__':render()
