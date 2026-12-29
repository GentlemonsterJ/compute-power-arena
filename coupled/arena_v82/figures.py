"""Rebuild publication-style plots from the saved V8.2 decision and billing records."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from .stats import ROOT as R,WINDOW
F=R/'figures'
F.mkdir(exist_ok=True)
font=R.parent/'shared_grid/fonts/noto400.ttf'
fm.fontManager.addfont(str(font))
mpl.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':11,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#2b3540','axes.linewidth':.95,
                     'axes.labelcolor':'#20334a','axes.labelpad':7,'pdf.fonttype':42,'xtick.color':'#293849','ytick.color':'#293849'})
B,O,G,S='#286fae','#cd581a','#007e6b','#72798b'
def axis(width=7.1,height=4.15):
    fig,ax=plt.subplots(figsize=(width,height),layout='constrained')
    ax.grid(axis='y',color='#dee3e6',lw=.8);ax.set_axisbelow(True);return fig,ax
def finish(fig,name):
    for ext in ['png','pdf']:fig.savefig(F/(name+'.'+ext),dpi=230,bbox_inches='tight',pad_inches=.1)
    plt.close(fig)
def precision():
    x=pd.read_csv(R/'results/main_means.csv')
    for w in WINDOW[:2]:
        z=x[x.window.eq(w)].set_index('arm').loc[['A10','A05','A02','A01']]
        fig,ax=axis()
        for col,n,c,m,l in [('tie_multi_pct','最低价打平，需要抽签',O,'s','-'),('four_equal_pct','四家报价完全相同',B,'o','--')]:
            y=z[col].to_numpy()
            ax.plot(range(4),y,marker=m,color=c,ls=l,mfc='white',mew=1.6,ms=6,lw=2,label=n)
            for i,v in enumerate(y):
                ax.annotate(f'{v:.1f}%',(i,v),xytext=(0,8 if c==O else -17),textcoords='offset points',ha='center',color=c,bbox=dict(facecolor='white',edgecolor='none',pad=.2))
        ax.set(xlim=(-.18,3.18),ylim=(0,105),yticks=range(0,101,20),ylabel='订单占比（%）',xlabel='最小报价步长（澳元 / 合同卡时）')
        ax.set_xticks(range(4),['0.10','0.05','0.02','0.01'])
        ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=2,frameon=False)
        finish(fig,w.replace(' ','_')+'_step')
def bids():
    x=pd.read_parquet(R/'controlled/focal.parquet')
    for w in WINDOW[:2]:
        z=x[x.window.eq(w)&x.arm.eq('E01')&x.n_registered.ge(2)].copy()
        z['h']=np.floor(z.time/6)*6+3
        p=z.groupby(['opp','seed','h']).unit_price.mean().groupby(['opp','h']).mean().unstack('opp').reindex(np.arange(3,168,6))
        p.to_csv(F/(w.replace(' ','_')+'_shock.csv'))
        fig,ax=axis(7.7,4.1)
        ax.axvline(84,color=S,lw=1.1,ls=':')
        for k,c,m,l,n in [('raise',O,'s','-','对手在第 84 小时从 0.20 提至 0.30'),('flat',B,'o','--','对手保持 0.20')]:
            ax.plot(p.index,p[k],linestyle=l,color=c,marker=m,mfc='white',ms=4.5,mew=1.2,lw=1.9,label=n)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,1.15),ncol=2,frameon=False,fontsize=10)
        ax.set(xticks=[0,24,48,72,84,96,120,144,168],xlim=(0,168),ylabel='观察中心平均报价（澳元 / 合同卡时）',xlabel='正式市场运行时间（小时）')
        finish(fig,w.replace(' ','_')+'_shock')
def compare():
    r=pd.read_csv(R/'results/rotating_ci.csv')
    names={'model':'V8.2 统计策略','mahrl':'MAHRL','ewa':'EWA','park':'Park','llm':'千问 3.5-2B','dron':'DRON-D3QN','nfsp':'NFSP-D3QN'}
    for w in WINDOW[:2]:
        z=r[r.window.eq(w)&r.metric.eq('focal_profit')&r.contrast.str.endswith(' - F_fp')].sort_values('mean')
        assert len(z)==len(names)
        fig,ax=axis(7.65,4.15)
        ax.axvline(0,color=S,ls='--',lw=1.1)
        for i,t in enumerate(z.itertuples()):
            col=B if t.low>0 else O if t.high<0 else S
            ax.errorbar(t.mean,i,xerr=[[t.mean-t.low],[t.high-t.mean]],fmt='o',capsize=3.5,color=col,mfc='white',mew=1.6,ms=6,lw=1.6)
        ax.set_yticks(range(len(z)),[names[k.split()[0][2:]] for k in z.contrast])
        ax.set(xlabel='替换 FP 后，观察中心的经营利润差（澳元 / 周，配对 95% 区间）',ylim=(-.55,len(z)-.45))
        finish(fig,w.replace(' ','_')+'_rotation')
def calibration():
    x=pd.read_csv(R/'calibration/E01/means.csv')
    x=x[(x.n==4)&x.window.isin(WINDOW[:2])].set_index('window').loc[WINDOW[:2]]
    fig,ax=axis(6.65,3.75)
    for i,col,name,color in [(0,'tie_pred','根据对手历史预测',B),(1,'tie_obs','实际参与最低价抽签',O)]:
        b=ax.bar(np.arange(2)+(i-.5)*.3,x[col]*100,.27,label=name,color=color)
        ax.bar_label(b,fmt='%.2f%%',padding=3,color=color)
    ax.set_xticks([0,1],WINDOW[:2]);ax.set(ylabel='占四家有效报价中全部投标的比例（%）',ylim=(0,69))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.16),ncol=2,frameon=False)
    finish(fig,'E01_tie_calibration')
if __name__=='__main__':
    precision();calibration();bids();compare()
