"""Regenerate V7 figures from verified, homogeneous, paired evaluation paths.

From the project root run:
    source coupled/benchmark_v2/env.sh
    python -m arena_v7.charts_v7 [--preview]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf

BASE=Path(__file__).resolve().parent
SEEDS=tuple(range(101,106))
WINDOWS=('Kestrel W1','Kestrel W2','Alibaba W1','Alibaba W2')
PHASES={'A':'Public bidding','B':'Operating decisions'}
SIGNS={'revenue':1,'sold':1,'bought':-1,'credit_in':1,'credit_out':-1,
       'fines':-1,'transfer':-1,'auction':-1,'electricity':-1}
STYLE={
    'fp':('FP','#2268AF','o','-'),
    'park':('Park','#996A04','v','-'),
    'ewa':('EWA','#03806F','^','-'),
    'dron':('DRON-D3QN','#BA365D','P',(0,(5,2.5))),
    'nfsp':('NFSP-D3QN','#40566A','X',(0,(2,1.8))),
    'mahrl':('MAHRL','#7952A6','D',(0,(6,2,1,2))),
    'llm':('Qwen3.5-2B','#D65C15','s',(0,(4.2,3.2))),
}
NAME={'Kestrel':'Kestrel H100','Alibaba':'Alibaba Spot A100'}
BLACK='#24282E'
mpl.rcParams.update({'font.family':'STIXGeneral','font.size':14,'axes.linewidth':1.35,
    'xtick.major.size':4.7,'ytick.major.size':4.7,'xtick.major.width':1.1,'ytick.major.width':1.1,
    'pdf.fonttype':42,'path.simplify':False,'axes.edgecolor':BLACK,'text.color':BLACK,
    'axes.labelcolor':BLACK,'xtick.color':BLACK,'ytick.color':BLACK,'axes.unicode_minus':False,
    'figure.facecolor':'white','axes.facecolor':'white'})


def close(a,b):
    np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),rtol=0,atol=1.e-7,equal_nan=False)


def paths(preview):
    selected={}
    for phase in PHASES:
        for file in sorted((BASE/'runs'/phase).glob('*/*/*/*/verified.json')):
            if file.parent.name not in STYLE:
                continue
            cert=json.loads(file.read_text())
            arm,window,seed=(cert[k] for k in ('arm','window','seed'))
            key=(phase,window,arm,seed)
            if not (cert['verified'] and cert['input_reference_match'] and cert['phase']==phase
                    and cert['target']==0 and cert['hours']==168 and file.parent.name==arm
                    and cert['roles']==[arm]*4 and window in WINDOWS and seed in SEEDS):
                raise ValueError(f'Unexpected evaluation path: {file}')
            if key in selected:
                raise ValueError(f'Multiple layouts for {key}; do not silently reweight seeds')
            selected[key]=file.parent
    ready={}
    for phase in PHASES:
        for window in WINDOWS:
            for arm in STYLE:
                keys=[(phase,window,arm,s) for s in SEEDS]
                if all(k in selected for k in keys):
                    ready.update((k,selected[k]) for k in keys)
                elif not preview:
                    raise RuntimeError(f'Incomplete paired group: {keys[0][:3]}. Use --preview for completed groups.')
    if not ready:raise RuntimeError('No five-seed groups available')
    return ready


def read(item):
    key,p=item
    phase,window,arm,seed=key
    audit=json.loads((p/'verified.json').read_text())
    m,centers=json.loads((p/'metrics.json').read_text())
    if tuple(m[k] for k in ('phase','window','arm','seed'))!=key or m['layout']!=audit['layout']:
        raise ValueError(f'Mismatched metrics in {p}')
    def table(name,cols):
        f=p/(name+'.parquet')
        if sha256(f.read_bytes()).hexdigest()!=audit['hashes'][f.name]:
            raise ValueError(f'Changed input {f}')
        return pd.read_parquet(f,columns=cols.split(),use_threads=False)
    # Preserve event order for simultaneous invitations. Losing or rejected
    # invitations still contribute one full round, with zero order margin.
    orders=table('orders','job_id route time executor')
    o=orders[orders.route=='public'].reset_index(drop=True)
    j=table('jobs','job_id public owner status customer fine budget contract arrival settled')
    j=j.loc[j.public].set_index('job_id',verify_integrity=True)
    if not (o.time.is_monotonic_increasing and o.job_id.is_unique and set(j.index)==set(o.job_id)
            and len(o)==m['public_n']==audit['public_count']):
        raise ValueError(f'Missing or unordered invitations in {p}')
    j=j.loc[o.job_id].reset_index()
    close(o.time,j.arrival)
    close(o.executor,j.owner)
    signed=j.owner.ge(0)
    f=table('feedback','job_id dc public won submitted paid credit energy_cost reward settled time')
    f=f.loc[f.public.astype(bool)]
    won=f.won.astype(bool)
    close(f.loc[~won,'reward'],0.)
    wins=f.loc[won].set_index('job_id',verify_integrity=True)
    if not (set(wins.index)==set(j.loc[signed,'job_id']) and len(wins)==m['awarded']
            and signed.equals(j.status.ne('rejected'))):
        raise ValueError(f'Delivery and sale IDs disagree in {p}')
    w=wins.reindex(o.job_id).astype(float).reset_index()
    close(j.loc[signed,'owner'],w.loc[signed,'dc'])
    close(j.loc[signed,'arrival'],w.loc[signed,'submitted'])
    close(j.loc[signed,'settled'],w.loc[signed,'settled'])
    close(j.customer,w.paid.fillna(0.))
    close(j.fine,w.credit.fillna(0.))
    delta=j.customer-j.fine-w.energy_cost.fillna(0.)
    close(delta,w.reward.fillna(0.))
    close(delta[~signed],0.)
    public=np.r_[0.,delta.cumsum().to_numpy()]
    close(public[-1],m['public_margin'])
    # A ledger entry at hour t belongs to the first observation h >= t.
    ledger=table('ledger','time dc item amount')
    if not (ledger.time.between(0,360).all() and ledger.dc.isin(range(4)).all()
            and ledger['item'].isin(SIGNS).all() and np.isfinite(ledger.amount).all()):
        raise ValueError(f'Unrecognized ledger entry in {p}')
    l=ledger.groupby(['dc','item']).amount.sum().unstack().reindex(index=range(4),columns=list(SIGNS)).fillna(0)
    ref=pd.DataFrame(centers).sort_values('dc')
    close(l,ref[list(SIGNS)])
    close(l @ pd.Series(SIGNS),ref.profit)
    close([l.sold.sum(),l.credit_in.sum()],[l.bought.sum(),l.credit_out.sum()])
    amount=ledger.amount*ledger['item'].map(SIGNS)
    hours=np.bincount(np.ceil(ledger.time).astype(int),weights=amount,minlength=361).cumsum()/4
    close(hours[-1],m['profit'])
    # The same seed uses the same invitation IDs across methods, but different
    # seeds need not expose the same jobs at ordinal k.
    identity=j[['job_id','arrival','contract','budget']]
    record=dict(phase=phase,window=window,arm=arm,seed=seed,layout=m['layout'],public_n=len(o),
                public_margin=float(public[-1]),reported_public=m['public_margin'],
                public_error=abs(float(public[-1])-m['public_margin']),profit_at_168h=hours[168],
                profit=float(hours[-1]),reported_profit=m['profit'],profit_error=abs(float(hours[-1])-m['profit']),
                ledger_events=len(ledger),path=str(p.relative_to(BASE)))
    return key,record,identity,public,hours


def aggregate(preview):
    selected=paths(preview)
    ident,rows,data={},{},{}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for key,r,ids,a,b in pool.map(read,selected.items()):
            phase,window,arm,seed=key
            ref=ident.setdefault((window,seed),(r['layout'],ids))
            if ref[0]!=r['layout']:raise ValueError(f'Unmatched layout at {key}')
            pd.testing.assert_frame_equal(ref[1],ids,check_exact=True)
            rows[key]=r
            data[key]=(a,b)
    results={}
    for phase in PHASES:
        for win in WINDOWS:
            for i,field in enumerate(('public_margin','profit')):
                curves={}
                for arm in STYLE:
                    keys=[(phase,win,arm,s) for s in SEEDS]
                    if keys[0] not in data:continue
                    curves[arm]=np.stack([data[k][i] for k in keys]).mean(0)
                    close(curves[arm][-1],np.mean([rows[k]['reported_public' if i==0 else 'reported_profit'] for k in keys]))
                if curves:
                    results[phase,win,field]=pd.DataFrame(curves).rename_axis('round' if i==0 else 'hour')
    if not preview and (len(rows)!=280 or len(results)!=16):
        raise ValueError('Expected 280 fully verified replays and 16 figures')
    return results,pd.DataFrame(list(rows.values()))


def label_positions(values):
    """Minimum movement and minimum spacing for the right-hand label column."""
    gap=.082
    blocks=[]
    for i,y in enumerate(values):
        blocks.append((y-i*gap,1))
        while len(blocks)>1 and blocks[-2][0]>blocks[-1][0]:
            r,n=blocks.pop()
            l,m=blocks.pop()
            blocks.append(((l*m+r*n)/(m+n),m+n))
    fixed=np.repeat([v for v,_ in blocks],[n for _,n in blocks])
    return np.clip(fixed,.038,.962-(len(values)-1)*gap)+gap*np.arange(len(values))


def plot(key,frame):
    phase,win,field=key
    ds,week=win.split()
    public=field=='public_margin'
    n=len(frame)-1
    fig=plt.figure(figsize=(11.8,5.95))
    ax=fig.add_axes([.097,.15,.595,.715])
    ax.set_title(f'{NAME[ds]}   ·   Week {week[-1]}   ·   ({phase}) {PHASES[phase]}',
                 fontsize=18.7,fontweight='bold',pad=15)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#D9DDE1',lw=.83)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=14,pad=5)
    low=min(0.,float(frame.min().min()))
    high=max(0.,float(frame.max().max()))
    span=max(1.,high-low)
    lo=low-.03*span
    hi=high+.066*span
    ax.set_ylim(lo,hi)
    ax.set_xlim(0,n*1.004)
    ticks=MaxNLocator(nbins=6,steps=[1,1.5,2,2.5,3,4,5,6,8,10]).tick_values(low,high)
    ax.set_yticks([y for y in ticks if lo<=y<=hi])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}' if v==int(v) else f'{v:,.1f}'))
    if public:
        steps=MaxNLocator(nbins=6,integer=True).tick_values(0,n)
        ax.set_xticks([0,*[int(t) for t in steps if 0<t<.91*n],n])
        ax.set_xlabel('Public auction round',fontsize=16,fontweight='bold',labelpad=7)
        ax.set_ylabel('Cumulative public margin (AUD)',fontsize=16,fontweight='bold',labelpad=8)
    else:
        ax.set_xticks([0,48,96,144,168,216,264,312,360])
        for label in ax.get_xticklabels():
            if label.get_text()=='168':label.set_fontweight('bold')
        ax.set_xlabel('Elapsed time (hours)',fontsize=16,fontweight='bold',labelpad=7)
        ax.set_ylabel('Cumulative operating profit per DC (AUD)',fontsize=15.4,fontweight='bold',labelpad=8)
    for ix,arm in enumerate(STYLE):
        if arm not in frame:continue
        label,c,marker,ls=STYLE[arm]
        marks=np.unique(np.rint(n*(np.arange(7)+.10+((ix*4)%7)*.131)/7).astype(int))
        ax.plot(frame.index,frame[arm],label=label,color=c,lw=1.88,ls=ls,marker=marker,markersize=6.3,
                markevery=marks.tolist(),mew=1.3,mec=c,mfc='white',solid_capstyle='round')
    values=frame.iloc[-1].sort_values()
    tags=[]
    for (arm,v),y in zip(values.items(),label_positions((values.values-lo)/(hi-lo))):
        name,c,_,_=STYLE[arm]
        ax.annotate('',xy=(1.047,y),xytext=(n/ax.get_xlim()[1],(v-lo)/(hi-lo)),
                    xycoords=ax.transAxes,textcoords=ax.transAxes,annotation_clip=False,
                    arrowprops=dict(arrowstyle='-',lw=.95,color=c,shrinkA=0,shrinkB=0))
        ax.scatter([n],[v],s=24,facecolors=c,edgecolors='white',lw=.7,zorder=6,clip_on=False)
        for x,txt,side in [(1.057,name,'left'),(1.468,f'{v:,.2f}','right')]:
            tags.append(ax.text(x,y,txt,transform=ax.transAxes,ha=side,va='center',
                                color=c,fontsize=13.5,fontweight='bold'))
    fig.canvas.draw()
    boxes=[t.get_window_extent() for t in tags]
    if any(a.overlaps(b) for i,a in enumerate(boxes) for b in boxes[i+1:]):
        raise RuntimeError(f'Overlapping labels in {key}')
    box=ax.get_tightbbox(fig.canvas.get_renderer())
    if not (fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1)):
        raise RuntimeError(f'Clipped label in {key}')
    if len(ax.lines)!=len(frame.columns):
        raise RuntimeError('Wrong number of curves')
    for arm,line in zip(frame.columns,ax.lines):
        np.testing.assert_array_equal(line.get_xdata(),frame.index)
        np.testing.assert_array_equal(line.get_ydata(),frame[arm].to_numpy())
    return fig


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true',help='Plot only complete five-seed groups into preview/')
    preview=parser.parse_args().preview
    results,audit=aggregate(preview)
    out=BASE/'charts_v7'
    if preview:out=out/'preview'
    out.mkdir(exist_ok=True,parents=True)
    audit.to_csv(out/'path_checks.csv',index=False)
    ends=audit.groupby(['phase','window','arm'])[['public_margin','reported_public','profit_at_168h',
                'profit','reported_profit','public_n']].mean().reset_index()
    ends.to_csv(out/'endpoints.csv',index=False)
    names=[]
    with PdfPages(out/'all_charts.pdf') as pdf:
        for key,table in results.items():
            phase,win,field=key
            stem=phase+'_'+win.replace(' ','_')+'_'+field
            table.to_csv(out/(stem+'.csv'))
            fig=plot(key,table)
            fig.savefig(out/(stem+'.png'),dpi=300)
            fig.savefig(out/(stem+'.pdf'))
            pdf.savefig(fig)
            plt.close(fig)
            with Image.open(out/(stem+'.png')) as image:image.verify()
            names.append(stem)
            print(stem,len(table.columns),'methods',len(table)-1,'rounds' if field=='public_margin' else 'hours',flush=True)
    with pymupdf.open(out/'all_charts.pdf') as doc:
        if len(doc)!=len(results):raise RuntimeError('PDF is incomplete')
        for page,table in zip(doc,results.values()):
            text=page.get_text()
            if not all(STYLE[k][0] in text for k in table.columns):raise RuntimeError('missing method label')
    report=dict(preview=preview,paths=len(audit),seed_count=len(SEEDS),figures=names,
                methods={s:v[0] for s,v in STYLE.items()},phases=PHASES,
                max_public_error_aud=float(audit.public_error.max()),max_profit_error_aud=float(audit.profit_error.max()),
                public_margin='Sum across four sites, averaged across seeds. Each invitation contributes the eventual signed revenue less SLA fine and incremental electricity. Rejections count as rounds with zero margin.',
                profit='Mean of four site operating balances at integer hours including all cash flows posted at or before that hour, then averaged across seeds. Arrivals stop at 168 h. The 192 h settlement tail includes idle electricity.')
    (out/'verified.json').write_text(json.dumps(report,indent=2))
    print(out,len(audit),'verified runs; max absolute error in AUD',audit[['public_error','profit_error']].max().to_dict())


if __name__=='__main__':
    main()
