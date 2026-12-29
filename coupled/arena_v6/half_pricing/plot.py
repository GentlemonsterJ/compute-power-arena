"""Generate the matched simulation chart from the final CSV, independent of raw task data."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.ticker import MaxNLocator
from .report import DATASETS,HOM,STAGES

def main(base):
    for f in (Path(__file__).resolve().parents[2]/'shared_grid'/'fonts').glob('noto*.ttf'):
        fm.fontManager.addfont(str(f))
    plt.rcParams.update({'font.family':['Noto Sans SC','DejaVu Sans'],'axes.unicode_minus':False,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
                         'axes.edgecolor':'#cad1db','text.color':'#1a3046','xtick.color':'#37556b',
                         'ytick.color':'#37556b','font.size':11})
    data=pd.read_csv(base/'summary'/'by_method.csv')
    colors=['#2364a7','#c76519','#098473']
    labels=['Park','EWA','FP']
    x=np.arange(5)
    steps=['旧版','按成交额\n计罚','投标前\n计入风险','分开两类\n市场历史','公共单\n独立报价']
    fig,ax=plt.subplots(2,2,figsize=(13.3,8.8))
    fig.subplots_adjust(left=.075,right=.965,bottom=.145,top=.83,hspace=.55,wspace=.17)
    for col,ds in enumerate(DATASETS):
        group=data[data.window.eq(ds)]
        up,low=ax[:,col]
        up.set_title(f'{ds}    公共单直接收益（AUD / 周）',loc='left',size=14,pad=11,weight='bold')
        low.set_title('公共单成交与履约（%）',loc='left',size=14,pad=11,weight='bold')
        up.axhline(0,color='#8396a6',lw=1)
        for k,(a,color) in enumerate(zip(HOM,colors)):
            t=group[group.arm.eq(a)].set_index('stage').loc[STAGES]
            up.bar(x+(k-1)*.24,t.public_margin,.221,color=color,label=labels[k],zorder=2)
            low.plot(x,t.award_rate,'o-',color=color,lw=2)
            low.plot(x,t.public_coverage,'s--',color=color,lw=1.6,ms=5)
        for panel in (up,low):
            panel.set_axisbelow(True)
            panel.set_xlim(-.5,4.5)
            panel.grid(axis='y',color='#e3e9ee')
            panel.set_xticks(x,steps)
            panel.yaxis.set_major_locator(MaxNLocator(nbins=5))
            panel.tick_params(length=0,pad=6)
        low.set_ylim(0,102)
    handles,legend=ax[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='upper right',bbox_to_anchor=(.975,.978),ncol=3,frameon=False,fontsize=12)
    fig.text(.055,.935,'公共订单改价后，成交和履约如何变化？',fontsize=21,weight='bold')
    fig.text(.055,.886,'D 组　/　按订单数量对半分　/　每套数据两个周窗口等权，五个配对种子　/　四家同时采用同一种策略',fontsize=11,color='#485f79')
    fig.text(.055,.056,'上图按四家合计，收入扣除客户罚金和执行增量电费。下图实线为公共订单成交率，虚线为按时交付的公共工作量占比。',fontsize=11)
    fig.text(.055,.023,'两列的收益纵轴尺度不同。各阶段逐步叠加，最后一步仅切换公共单的报价参数。',fontsize=10,color='#536b7c')
    fig.savefig(base/'公共报价分步对照.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    main(p.parse_args().base)
