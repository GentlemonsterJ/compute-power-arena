"""Plot matched original and same-total hardware with data from the summary sheets."""
from pathlib import Path
from argparse import ArgumentParser
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
import numpy as np
def main(root):
    out=root/'summary'
    m=pd.read_csv(out/'market.csv').set_index(['window','arm','scheme'])
    c=pd.read_csv(out/'centers.csv')
    for w in [400,700]:
        font=Path(__file__).resolve().parents[2]/'shared_grid/fonts'/f'noto{w}.ttf'
        font_manager.fontManager.addfont(str(font))
    dark='#17374C';gray='#526875';old='#849BA8';new='#007F79'
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
        'font.size':11,'axes.unicode_minus':False,'text.color':dark,'xtick.color':gray,'ytick.color':gray})
    fig,axes=plt.subplots(1,2,figsize=(13,5.8))
    fig.subplots_adjust(left=.065,bottom=.205,right=.978,top=.70,wspace=.21)
    fig.text(.045,.904,'卡数均分后，Kestrel 四站负载更接近，跨站交易减少',fontsize=20,weight='bold')
    fig.text(.045,.830,'保持每周 GPU 总量不变，轮换所有余卡归属。左图用 Park 看各站，右图用三种报价策略看市场。',color=gray)
    for a in axes:
        for sp in a.spines.values():sp.set_visible(False)
        a.tick_params(length=0,pad=6);a.grid(axis='y',color='#E1E8ED',lw=.7);a.set_axisbelow(True)
    for k,(scheme,color,label) in enumerate([('original',old,'原分配'),('balanced',new,'总数不变均分')]):
        z=c[(c.window=='Kestrel W2') & (c.arm=='park') & (c.scheme==scheme)].sort_values('dc')
        a=axes[0];x=np.arange(4)+(k-.5)*.38
        bars=a.bar(x,z.gpu_util,width=.34,color=color,label=label)
        a.bar_label(bars,fmt='%.1f',padding=4,fontsize=10)
        a=axes[1];x=np.arange(3)+(k-.5)*.38
        bars=a.bar(x,[m.loc[('Kestrel',arm,scheme),'trades'] for arm in ['park','ewa','fp']],width=.34,color=color)
        a.bar_label(bars,fmt='%.1f',padding=4,fontsize=10)
    axes[0].set_xticks(range(4),['DC1','DC2','DC3','DC4'])
    axes[1].set_xticks(range(3),['Park','EWA','FP'])
    axes[0].set_title('第二周各站 GPU 利用率  ·  %',pad=13,loc='left',weight='bold')
    axes[1].set_title('两周平均每周成交量  ·  笔',pad=13,loc='left',weight='bold')
    axes[0].set_ylim(0,81);axes[1].set_ylim(0,90)
    fig.legend(loc='lower left',bbox_to_anchor=(.043,.032),frameon=False,ncol=2)
    fig.text(.50,.067,'D 组订单按笔数均分，先对余卡归属取平均，再汇总五个配对种子。',fontsize=9.8,color=gray)
    fig.savefig(out/'comparison.png',dpi=140)
    plt.close(fig)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    main(p.parse_args().root)
