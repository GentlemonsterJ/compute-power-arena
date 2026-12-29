"""Offline necessary interval-capacity test. No counterfactual trajectories or model calls."""
from engine import ROOT
import pandas as pd
import numpy as np
import json

def inspect(p):
    m=json.loads(p.read_text())
    k={x:m[x] for x in ['arm','dataset','offset','seed']}
    w=m['warm']
    j=pd.read_parquet(p.parent/'jobs.parquet').query('arrival>=@w').copy()
    j['arrival']-=w
    j['due']-=w
    j['hour']=np.floor(j.arrival+1e-10).astype(int)
    j['work']=j.gpu*j.actual
    j['feas']=j.arrival+j.actual<=j.due+1e-9
    j['lost']=j.feas & ~j.on_time
    j['unstarted']=j.feas & j.start.isna()
    for fld in ('feas','lost','unstarted'):
        j[fld+'_h']=j.work*j[fld]
    j['unplanned_h']=j.unstarted_h*j.first_plan.isna()
    g=j.groupby('hour').agg(arrivals=('job_id','size'),work=('work','sum'),feas_h=('feas_h','sum'),lost_h=('lost_h','sum'),unstarted_h=('unstarted_h','sum'),unplanned_h=('unplanned_h','sum'),n_unstarted=('unstarted','sum'),calls=('asked','sum'),deals=('outsourced','sum'))
    g=g.reindex(range(m['hours']),fill_value=0)
    peak=int(g.arrivals.idxmax())
    for key,x in k.items():g[key]=x
    pk=g.loc[peak]
    best=[0.,np.nan,np.nan,0.,0.]
    f=j.loc[j.feas].sort_values('due')
    a,d,r=f.arrival.to_numpy(),f.due.to_numpy(),f.work.to_numpy()
    for start in np.unique(f.hour):
        ids=a>=start
        supply=m['total_gpu']*(d[ids]-start)
        energy=np.cumsum(r[ids])
        excess=energy-supply
        if not excess.size:continue
        idx=int(excess.argmax())
        if excess[idx]>best[0]:
            best=[excess[idx],start,d[ids][idx],energy[idx],supply[idx]]
    assert best[0]<=g.lost_h.sum()+1e-6
    top_share=100*pk.unstarted_h/g.unstarted_h.sum() if g.unstarted_h.sum() else np.nan
    floor=100*best[0]/j.work.sum()
    max_cover=100*(g.feas_h.sum()-best[0])/j.work.sum()
    assert m['ontime_work_pct']<=max_cover+1e-6
    return g.reset_index(),dict(**k,peak_hour=peak,peak_arrivals=pk.arrivals,peak_work=pk.work,peak_unstarted_h=pk.unstarted_h,
             feasible_unstarted_h=g.unstarted_h.sum(),peak_share_pct=top_share,interval_h=best[1],until_h=best[2],
             subset_work=best[3],max_supply=best[4],shortfall_lower_bound=best[0],additional_miss_pct=floor,
             zero_wait_pct=100*g.feas_h.sum()/j.work.sum(),capacity_upper_pct=max_cover,
             observed_pct=m['ontime_work_pct'],bound_gap=max_cover-m['ontime_work_pct'])
if __name__=='__main__':
    hourly=[]; out=[]
    for a in ['v26base','v26','v26off','v26warm']:
        for p in sorted((ROOT/'runs'/a).glob('*/*/metrics.json')):
            h,b=inspect(p);hourly.append(h);out.append(b)
    assert len(out)==80
    dst=ROOT/'checks'
    pd.concat(hourly).to_csv(dst/'arrival_hours.csv',index=False)
    data=pd.DataFrame(out)
    data.to_csv(dst/'intervals.csv',index=False)
    means=data.groupby(['arm','dataset','offset']).mean(numeric_only=True)
    means.to_csv(dst/'capacity_bounds.csv')
    print(means.loc['v26'].round(3).to_string())

    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    font=ROOT.parent/'shared_grid/fonts/noto400.ttf'
    for face in ('noto400.ttf','noto700.ttf'):fm.fontManager.addfont(str(font.with_name(face)))
    plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'text.color':'#17364e','axes.labelcolor':'#17364e','xtick.color':'#495f70','ytick.color':'#495f70'})
    fig,axs=plt.subplots(4,2,figsize=(12,7.6),gridspec_kw={'width_ratios':[1.55,1]})
    fig.subplots_adjust(top=.83,left=.13,right=.965,wspace=.21,hspace=.56,bottom=.12)
    fig.text(.035,.94,'同一周内，GPU 的空闲时间能否用于交付高峰订单？',size=18,weight='bold')
    fig.text(.035,.885,'左图按提交小时计数，各行纵轴单独缩放。右图用同一批订单的实际参考卡时作为分母。',size=11)
    hist=pd.concat(hourly).query('arm=="v26"')
    for i,(ds,off) in enumerate([('kestrel',288),('kestrel',552),('alibaba',1320),('alibaba',2160)]):
        a,b=axs[i];names=hist[(hist.dataset==ds)&(hist.offset==off)].groupby('hour').arrivals.mean()
        z=means.loc[('v26',ds,off)]
        a.bar(names.index,names,width=1.,color='#47768d')
        h=int(z.peak_hour);a.bar(h,z.peak_arrivals,width=1.1,color='#d36730')
        a.text(h+(4 if h<118 else -4),z.peak_arrivals*.9,f'{h} h · {int(z.peak_arrivals)} 单',ha='left' if h<118 else 'right',va='center',color='#aa400b',fontsize=10)
        a.set_ylabel(ds.title()+'\n起点 '+str(off)+' h',rotation=0,ha='right',va='center',labelpad=14,weight='bold')
        a.set(xlim=(-1,168),ylim=(0,1.12*z.peak_arrivals),xticks=np.arange(0,169,24))
        a.set_yticks([0,z.peak_arrivals])
        vals=[z.zero_wait_pct,z.capacity_upper_pct,z.observed_pct]
        b.barh([2,1,0],vals,color=['#99b3c3','#3b657e','#008677'],height=.68)
        for y,v in zip([2,1,0],vals):b.text(v+1.5,y,f'{v:.2f}%',va='center',size=10)
        b.set(yticks=[2,1,0],yticklabels=['零等待上界','供给上界','实际按时'],xticks=[0,20,40,60,80],xlim=(0,88))
        for ax in [a,b]:
            ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#bdccd4')
            ax.tick_params(length=0,labelsize=9,pad=4)
            ax.set_axisbelow(True);ax.grid(axis='x',alpha=.17)
    axs[-1,0].set_xlabel('相对接单时刻（小时）')
    axs[-1,1].set_xlabel('按时工作量覆盖率（%）')
    fig.text(.035,.018,'供给上界只扣除一个最紧区间能证明的最低缺口，仍允许理想共享和无损执行。上界相同不能排除局部容量不足。',size=9,color='#426076')
    fig.savefig(ROOT/'summary/arrival_bounds.png',dpi=160)
    plt.close(fig)

