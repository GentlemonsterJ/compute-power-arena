"""Recreate the input audit charts from the exported seed-101 data, without touching any run."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
DATASETS = {'kestrel': ('Kestrel H100', 288, 552), 'alibaba': ('Alibaba Spot A100', 1320, 2160)}
LIMITS = [
    ('全部单卡任务', 0, np.inf), ('仅去短单 · ≥ 5 分钟', 300, np.inf),
    ('仅去长单 · ≤ 24 小时', 0, 86400), ('5 分钟至 24 小时', 300, 86400),
    ('15 分钟至 24 小时', 900, 86400), ('5 分钟至 48 小时', 300, 172800)
]
INK, SUB, GRID = '#162F45', '#425E74', '#D9E3EB'
RAW, SPREAD, BOTH = '#B65322', '#365E9C', '#007A72'

def setup():
    font = ROOT.parent/'shared_grid/fonts/noto400.ttf'
    for f in (font, font.with_name('noto700.ttf')):
        fm.fontManager.addfont(str(f))
    plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),
                         'font.size':10, 'text.color':INK, 'axes.unicode_minus':False,
                         'axes.labelcolor':SUB, 'xtick.color':SUB, 'ytick.color':SUB,
                         'axes.spines.top':False, 'axes.spines.left':False,
                         'axes.spines.right':False,'axes.spines.bottom':False})
    OUT.mkdir(exist_ok=True)

def read(ds):
    f = pd.read_parquet(ROOT/'data'/f'{ds}_full.parquet')
    assert f.job_id.is_unique and (f.duration_s>0).all()
    ref = pd.read_parquet(ROOT.parent/'inputs'/f'{ds}_101.parquet',
                          columns=['job_id','actual_runtime','gpu_count'])
    assert len(f)==len(ref) and ref.gpu_count.eq(1).all()
    actual = pd.Series(ref.actual_runtime.values,index=ref.job_id.astype(str))
    np.testing.assert_allclose(actual.reindex(f.job_id.astype(str)),f.duration_s,atol=1e-6,rtol=0)
    return f

def heading(fig, title, subtitle):
    fig.text(.045,.948,title,weight='bold',fontsize=19,va='center')
    fig.text(.045,.892,subtitle,fontsize=11,color=SUB,va='center')

def arrivals(frames):
    fig,grid = plt.subplots(4,3,figsize=(13,8.5))
    fig.subplots_adjust(top=.760,left=.185,right=.976,wspace=.195,hspace=.66,bottom=.132)
    heading(fig, '每小时有多少任务到达市场？',
            '每套数据各取两个互不重叠的七天片段，同一行的三组输入使用相同的测试起点。')
    for col,(name,c) in enumerate([('原始时间',RAW),('均匀分散',SPREAD),('均匀分散 + 保留 5 分钟至 24 小时',BOTH)]):
        x0 = grid[0,col].get_position().x0
        fig.text(x0,.828,name,weight='bold',color=c,fontsize=11.4)
    row=0
    for ds,(label,*starts) in DATASETS.items():
        f=frames[ds]
        for start in starts:
            limits=(300,86400)
            def hist(column,filtered=False):
                h=(f[column]//3600-start).astype(int)
                mask=h.between(0,167)
                if filtered:mask &= f.duration_s.between(*limits)
                return np.bincount(h[mask],minlength=168)
            traces=[hist('original_s'),hist('uniform_s'),hist('uniform_s',True)]
            a=grid[row,0].get_position()
            fig.text(.036,a.y0+a.height*.57,label,fontsize=11.3,weight='bold')
            fig.text(.036,a.y0+a.height*.28,f'起点 {start:,} h',color=SUB,fontsize=10)
            upper=max(curve.max() for curve in traces[1:])
            for col,(curve,color) in enumerate(zip(traces,[RAW,SPREAD,BOTH])):
                ax=grid[row,col]
                hi=max(1,curve.max() if col==0 else upper)
                ax.set_axisbelow(True)
                ax.set_xlim(0,168)
                ax.set_ylim(0,hi*1.04)
                ax.set_xticks(range(0,169,24))
                ax.set_yticks([0,hi])
                ax.grid(axis='x',color=GRID,lw=.75)
                ax.grid(axis='y',color=GRID,lw=.8)
                ax.tick_params(axis='both',length=0,pad=4,labelsize=8.5,labelbottom=row==3)
                bounds=np.arange(169)
                ax.stairs(curve,bounds,fill=True,alpha=.21,color=color)
                ax.stairs(curve,bounds,linewidth=1.1,color=color)
                ax.text(0,1.115,f'{curve.sum():,} 笔',transform=ax.transAxes,fontsize=10)
                ax.text(1,1.115,f'峰值 {curve.max():,} 笔/小时',transform=ax.transAxes,ha='right',
                        fontsize=10,weight='bold',color=color)
            row+=1
    fig.text(.045,.055,'横轴为测试时刻（小时），纵轴为每小时订单数。每行原始时间单独缩放，右侧两列共用刻度。',fontsize=10,color=SUB)
    fig.text(.045,.023,'分散时间为合成输入，随机种子 101。筛选基于参考时长，在回放前离线完成。',fontsize=10,color=SUB)
    fig.savefig(OUT/'arrivals.png',dpi=160)
    plt.close(fig)

def retention(frames):
    fig,axes=plt.subplots(1,2,figsize=(12.4,7.1))
    fig.subplots_adjust(left=.224,right=.977,top=.720,bottom=.159,wspace=.107)
    heading(fig, '按时长筛选，保留多少订单和计算量？',
            '按两套完整的单卡轨迹分别统计，分母为各自筛选前的全部订单数或全部参考 GPU 卡时。')
    for i,(ds,(name,*_)) in enumerate(DATASETS.items()):
        v=frames[ds].duration_s
        ax=axes[i]
        ax.set_xlim(0,121)
        ax.set_ylim(-.5,len(LIMITS)-.5)
        ax.set_yticks([])
        ax.set_xticks([0,25,50,75,100],labels=['0%','25%','50%','75%','100%'])
        ax.tick_params(length=0,pad=6,labelsize=9)
        ax.grid(axis='x',color=GRID,lw=.8)
        ax.set_axisbelow(True)
        x0=ax.get_position().x0
        fig.text(x0,.782,name,weight='bold',fontsize=13)
        fig.text(x0,.741,f'{len(v):,} 笔   /   {v.sum()/3600:,.1f} GPU·h',fontsize=10.3,color=SUB)
        for k,(desc,lo,hi) in enumerate(LIMITS):
            y=len(LIMITS)-1-k
            if k==3:ax.axhspan(y-.47,y+.47,color='#EDF7F6',zorder=-3)
            if i==0:
                ax.text(-5,y,desc,va='center',ha='right',fontsize=11,
                        weight='bold' if k==3 else 'normal',color=BOTH if k==3 else INK)
            keep=v.between(lo,hi)
            for off,ratio,color in [(.144,keep.mean(),SPREAD),(-.144,v[keep].sum()/v.sum(),BOTH)]:
                pct=ratio*100
                ax.barh(y+off,pct,height=.225,color=color)
                ax.text(pct+1.9,y+off,f'{pct:.2f}%',va='center',fontsize=9.4,color=color,
                        weight='bold' if k==3 else 'normal')
    for x,c,caption in [(.047,SPREAD,'保留订单占比'),(.237,BOTH,'保留参考卡时占比')]:
        fig.add_artist(Rectangle((x,.048),.015,.019,transform=fig.transFigure,facecolor=c))
        fig.text(x+.024,.058,caption,fontsize=10,va='center')
    fig.text(.48,.058,'双端筛选包含上下限。参考卡时按原始记录的运行时长计算。',va='center',fontsize=10,color=SUB)
    fig.savefig(OUT/'retention.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':
    setup()
    frames={d:read(d) for d in DATASETS}
    arrivals(frames)
    retention(frames)
