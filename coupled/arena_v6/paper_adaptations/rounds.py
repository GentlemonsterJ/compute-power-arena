"""Rebuild public contract margins in invitation order from verified event logs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'half_pricing/results/full'
LEGACY = ('fp','park','ewa')
NEW = ('mahrl','dron','nfsp','decstream')
LABEL = {'fp':'FP','ewa':'EWA','park':'Park','mahrl':'MAHRL (Adapted)',
         'dron':'DRON-D3QN (Inspired)','nfsp':'NFSP-D3QN (Inspired)',
         'decstream':'MAS-DecStream (Adapted)'}
KEY = ['window','seed','layout','arm']
DC = ['DC1','DC2','DC3','DC4']
VALUE = DC+['public_margin']
COLORS = ['#266EAF','#D95D14','#128276','#834C9E']
STYLES = ['-',(0,(5,2.5)),(0,(5.5,1.8,1.2,1.8)),(0,(1.4,1.65))]
MARKS = ['o','s','^','D']


def require(cond,msg):
    if not cond:
        raise ValueError(str(msg))


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-8,equal_nan=False)


def path_rounds(folder,arm,p):
    """A row for every invitation, including passes, rejections and losses."""
    audit=json.loads((folder/'verified.json').read_text())
    require(audit['verified'] and (audit['arm'],audit['window'],audit['seed'],audit['layout'])==
            (arm,p.window,p.seed,p.layout),folder)
    if arm in NEW:
        require(audit['phase']=='test' and audit['paired_inputs'],folder)
    else:
        require(audit['stage']=='full',folder)

    def table(name,cols):
        f=folder/(name+'.parquet')
        h=audit['hashes']
        require(sha256(f.read_bytes()).hexdigest()==h.get(f.name,h.get(name)),f)
        return pd.read_parquet(f,columns=cols.split())

    o=table('orders','job_id time route registered valid decision executor')
    j=table('jobs','job_id public arrival owner budget contract customer fine status settled')
    f=table('feedback','job_id dc public won submitted settled time paid credit energy_cost reward')
    # Preserve the original event index even when two invitations share the same timestamp.
    o['event_ordinal']=np.arange(1,len(o)+1)
    o=o.loc[o.route.eq('public')].sort_values(['time','event_ordinal']).reset_index(drop=True)
    j=j.loc[j.public].set_index('job_id',verify_integrity=True)
    require(len(o)==len(j)==p.test_orders//2==audit['public_count'] and o.job_id.is_unique,folder)
    j=j.loc[o.job_id].reset_index()
    close(o.time,j.arrival)
    close(o.executor,j.owner)
    signed=j.owner.ge(0)
    require(signed.equals(j.status.ne('rejected')),folder)
    f=f.loc[f.public]
    close(f.loc[~f.won,'reward'],0)
    winners=f.loc[f.won].set_index('job_id',verify_integrity=True)
    require(set(winners.index)==set(j.loc[signed,'job_id']) and
            len(winners)==audit['public_signed'],folder)
    w=winners.reindex(o.job_id).reset_index()
    close(j.loc[signed,'owner'],w.loc[signed,'dc'])
    close(j.customer,w.paid.fillna(0))
    close(j.fine,w.credit.fillna(0))
    close(o.loc[signed,'time'],w.loc[signed,'submitted'])
    close(j.loc[signed,'settled'],w.loc[signed,'settled'])
    require((w.loc[signed,'time']+1e-10>=w.loc[signed,'settled']).all(),folder)
    t=o.drop(columns=['route','executor']).rename(columns={'time':'invitation_h'})
    t['round']=np.arange(1,len(o)+1)
    t['winner_dc']=j.owner+1       # zero denotes no signed order
    t['budget']=j.budget
    t['contract_h']=j.contract
    t['status']=j.status
    t['reward_available_h']=w.time
    t['paid']=j.customer
    t['penalty']=j.fine
    t['incremental_energy_cost']=w.energy_cost.fillna(0)
    t['margin']=t.paid-t.penalty-t.incremental_energy_cost
    close(t.margin,w.reward.fillna(0))
    close(t.loc[~signed,'margin'],0.)
    for i,col in enumerate(DC,1):
        t[col]=t.margin.where(t.winner_dc==i,0.).cumsum()
    t['public_margin']=t.margin.cumsum()
    close(t[DC].sum(axis=1),t.public_margin)
    return t.assign(arm=arm,window=p.window,seed=p.seed,layout=p.layout)


def extract(root,plan,arms,out):
    market=[]
    centers=[]
    for arm in LEGACY+arms:
        folder=OLD if arm in LEGACY else root/arm
        m=pd.read_csv(folder/'market.csv')
        c=pd.read_csv(folder/'centers.csv')
        market.append(m.loc[m.arm.eq(arm),KEY+['public_margin','awarded','public_n']])
        centers.append(c.loc[c.arm.eq(arm),KEY+['dc','public_margin']])
    m=pd.concat(market).set_index(KEY,verify_integrity=True)
    c=pd.concat(centers).pivot(index=KEY,columns='dc',values='public_margin')
    require(list(c.columns)==[1,2,3,4],'incomplete DC ledgers')
    rows=[]
    for p in plan.itertuples(index=False):
        ref=None
        rel=Path(p.layout)/f'{p.dataset}_{p.offset_h}'/str(p.seed)
        for arm in LEGACY+arms:
            folder=OLD/rel/arm if arm in LEGACY else root/arm/'paths'/rel
            t=path_rounds(folder,arm,p)
            identity=t[['job_id','invitation_h','contract_h','budget']]
            if ref is None:
                ref=identity
            else:
                pd.testing.assert_frame_equal(ref,identity,check_exact=True,check_dtype=False)
            key=(p.window,p.seed,p.layout,arm)
            require(m.at[key,'public_n']==len(t) and m.at[key,'awarded']==t.winner_dc.gt(0).sum(),folder)
            rows.append(t)
    r=pd.concat(rows,ignore_index=True)
    ends=r.groupby(KEY)[VALUE].last()
    require(len(ends)==len(plan)*(len(LEGACY)+len(arms)),'missing paths')
    target=c.loc[ends.index].copy()
    target.columns=DC
    target['public_margin']=m.loc[ends.index,'public_margin']
    close(ends,target)
    error=(ends-target).abs()
    for name in VALUE:
        ends[name+'_ledger']=target[name]
        ends[name+'_abs_error']=error[name]
    ends.to_csv(out/'terminal_audit.csv')
    r.to_parquet(out/'source_rounds.parquet',index=False,compression='zstd')
    # Layout permutations are not extra observations of the same week.
    per_seed=r.groupby(['window','arm','seed','round'])[VALUE].mean().reset_index()
    counts=per_seed.groupby(['window','arm','round']).size()
    require(counts.eq(plan.seed.nunique()).all(),'missing seed at some rounds')
    per_seed.to_csv(out/'per_seed.csv',index=False)
    mean=per_seed.groupby(['window','arm','round'])[VALUE].mean().reset_index()
    close(mean[DC].sum(axis=1),mean.public_margin)
    mean.to_csv(out/'per_round.csv',index=False)
    return mean,dict(paths=len(ends),public_invitations=len(r),center_ledgers=4*len(ends),
                    max_abs_error_aud=float(error.to_numpy().max()))


def figure(curve,labels,title):
    fig=plt.figure(figsize=(8.2,5.35))
    ax=fig.add_axes([.14,.15,.821,.655])
    ax.spines[['right','top']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.92,color='#dcdfe1')
    x=curve.index.to_numpy()
    n=len(x)
    require(np.array_equal(x,np.arange(1,n+1)),title)
    lo=min(0.,curve.min().min())
    hi=max(0.,curve.max().max())
    span=max(hi-lo,.01)
    ax.set_ylim(lo-.034*span,hi+.06*span)
    y0,y1=ax.get_ylim()
    ticks=MaxNLocator(nbins=5,steps=[1,1.5,2,2.5,3,4,5,6,8,10]).tick_values(y0,y1)
    ax.set_yticks([y for y in ticks if y0<=y<=y1])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:,.2f}'.rstrip('0').rstrip('.')))
    ticks=MaxNLocator(nbins=6,integer=True).tick_values(1,n)
    ax.set_xticks([1]+[int(t) for t in ticks if .075*n<t<.922*n]+[n])
    ax.set_xlim(1-n*.016,n+n*.019)
    ax.set_xlabel('Public auction round',labelpad=4)
    ax.set_ylabel('Cumulative public margin (AUD)',labelpad=5)
    for i,col in enumerate(curve.columns):
        marks=np.floor((np.arange(10)+.23+.225*i)*n/10).astype(int)
        ax.plot(x,curve[col],color=COLORS[i],marker=MARKS[i],markevery=marks.tolist(),
                mfc='white',mec=COLORS[i],mew=1.35,ms=[6.15,5.9,6.45,5.65][i],lw=1.9,
                ls=STYLES[i],solid_capstyle='round',dash_capstyle='round',label=labels[col])
    head=fig.text(.54,.951,title,ha='center',va='center',fontsize=16.5,fontweight='bold')
    legend=ax.legend(loc='lower center',bbox_to_anchor=(.5,1.012),
                     ncol=len(curve.columns),frameon=False,fontsize=14,handlelength=2.25,
                     columnspacing=1.1,handletextpad=.44,borderaxespad=0,borderpad=.2)
    fig.canvas.draw()
    require(len(ax.lines)==len(labels),title)
    for a in (head,legend,ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()):
        box=a.get_window_extent()
        require(fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1),(title,a,box))
    require(legend.get_window_extent().y1<head.get_window_extent().y0,title)
    for l,r in zip(ax.get_xticklabels(),ax.get_xticklabels()[1:]):
        require(r.get_window_extent().x0-l.get_window_extent().x1>1,title)
    return fig


def draw(mean,arms,out):
    mpl.rcParams.update({'font.family':'STIXGeneral','font.size':15,'axes.linewidth':1.55,
        'axes.labelweight':'bold','axes.labelsize':16,'xtick.major.size':5.3,'ytick.major.size':5.3,
        'xtick.major.width':1.3,'ytick.major.width':1.3,'ytick.major.pad':5,'xtick.major.pad':4,
        'pdf.fonttype':42,'path.simplify':False,'axes.edgecolor':'#24272A','axes.labelcolor':'#24272A',
        'xtick.color':'#373B40','ytick.color':'#373B40','figure.facecolor':'white','axes.facecolor':'white'})
    pages=[]
    png=out/'png'
    png.mkdir(exist_ok=True)
    with PdfPages(out/'draft.pdf') as pdf:
        def add(data,labels,title,w,tag):
            path=png/(w.replace(' ','_')+'_'+tag+'.png')
            fig=figure(data,labels,title)
            fig.savefig(path,dpi=300)
            pdf.savefig(fig)
            plt.close(fig)
            with Image.open(path) as image:
                require(min(image.info['dpi'])>299,path)
                image.verify()
            pages.append(dict(page=len(pages)+1,window=w,title=title,file=path.name))
        for w,s in mean.groupby('window',sort=True):
            total=s.pivot(index='round',columns='arm',values='public_margin')
            for family,members in [('MAHRL',['mahrl']),('D3QN',['dron','nfsp']),
                                   ('MAS-DecStream',['decstream']),('Previous',['park','ewa'])]:
                methods=['fp']+[a for a in members if a in arms or a in LEGACY]
                if len(methods)<2:
                    continue
                add(total[methods],{a:LABEL[a] for a in methods},f'{w} · All four data centers',w,
                    f'{family}_vs_FP')
                pages[-1]['title']=f'{w} · {family} vs FP'
            for arm in arms:
                x=s.loc[s.arm.eq(arm)].set_index('round')[DC]
                add(x,{k:k for k in DC},f'{w} · {LABEL[arm]}',w,arm+'_four_DC')
    with pymupdf.open(out/'draft.pdf') as doc:
        doc.set_toc([[1,p['title'],p['page']] for p in pages])
        doc.save(out/'rounds.pdf',garbage=3,deflate=True)
    (out/'draft.pdf').unlink()
    with pymupdf.open(out/'rounds.pdf') as doc:
        require(len(doc)==len(pages) and len(doc.get_toc())==len(pages),'incomplete PDF')
        for page in doc:
            require('Cumulative public margin' in page.get_text(),'missing metric')
    pd.DataFrame(pages).to_csv(out/'index.csv',index=False)
    with zipfile.ZipFile(out/'png.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for row in pages:
            archive.write(png/row['file'],row['file'])
    return len(pages)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=HERE/'results')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--arms',nargs='+',choices=NEW)
    args=parser.parse_args()
    root=args.root.resolve()
    plan=pd.read_csv(HERE/'evaluation_plan.csv')
    if args.smoke:
        root=root/'smoke'
        plan=plan[plan.seed.eq(101)].groupby('dataset').head(1)
    arms=tuple(args.arms or [a for a in NEW if not args.smoke or (root/a/'market.csv').exists()])
    require(len(set(arms))==len(arms) and arms,'empty or duplicate arm list')
    out=root/'round_charts'
    out.mkdir(parents=True,exist_ok=True)
    mean,meta=extract(root,plan,arms,out)
    meta.update(plots=draw(mean,arms,out),smoke=args.smoke,methods=LEGACY+arms,
                seeds=sorted(map(int,plan.seed.unique())),metric='Ex-post public order margin, AUD, by invitation order')
    (out/'verified.json').write_text(json.dumps(meta,indent=2))
    (out/'README.md').write_text(
        '# 公共订单逐轮累计直接收益\n\n'
        '每次公共客户发出邀请计一轮。按邀请时间排序，同一时刻保持订单事件表的原始顺序。'
        '未成交或失标的中心本轮记 0。中标中心本轮记签约金额减实际 SLA 罚金和该单增量电费。'
        '已将最终履约结果归回原始邀请轮次，曲线只用于事后分析。真实策略仍在反馈可见后学习。\n\n'
        '单方法图分别给出四个中心的曲线，跨方法图合计四中心。'
        '不含本地客户、跨中心委托、机房空载电费等项目，不能用作经营总利润。'
        'MAS-DecStream 仅改变本地委托的接单决定，对公共收益的影响通过队列和资源传导。'
        '每个窗口先在同一个种子内平均均衡硬件布局，再对种子等权平均。未做曲线平滑。\n\n'
        'source_rounds.parquet 保留原始任务编号、邀请顺序、成交结果和回报可见时点。winner_dc 为 1 至 4，0 代表流标。'
        'per_seed.csv 和 per_round.csv 分别记录逐种子及均值曲线。terminal_audit.csv 对照中心和市场账本。'
        'verified.json 列出本次纳入的方法、种子、图数和最大核对误差。\n')
    print(json.dumps(meta,indent=2))


if __name__=='__main__':
    main()
