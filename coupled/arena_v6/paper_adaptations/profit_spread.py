"""Pair the seven unaltered mean balances with common-clock differences versus FP."""
from .plot_seven import ARMS, STYLE, NAME, BASE, plt, FuncFormatter, PdfPages, layout_labels, pymupdf
from .plot_to_finish import DIR, get_cutoffs
import numpy as np
import pandas as pd
from PIL import Image

DEST=DIR/'profit_spread'
LABEL={a:STYLE[a][0] for a in ARMS}
T=168

def read_curves(ds):
    stop=get_cutoffs().loc[ds]
    raw=pd.read_csv(DIR/(ds+'_per_dc.csv'),index_col='hours')
    src=pd.read_csv(DIR/(ds+'_to_finish.csv'),index_col='hours')
    assert list(src)==list(LABEL.values())
    raw.columns=src.columns=ARMS
    for k in ARMS:
        x=src[k].dropna()
        assert x.index[-1]==stop[k] and x.index[0]==0 and x.index[-1]>=T
        np.testing.assert_array_equal(x.index,np.arange(0,stop[k]+.25,.25))
        np.testing.assert_allclose(x,raw.loc[:stop[k],k],rtol=0,atol=1e-9)
    delta=src.loc[:T].sub(src.loc[:T,'fp'],axis=0)
    assert len(delta)==673 and not delta.isna().any().any() and delta.fp.eq(0).all()
    # Verify the common-clock difference against the archived operating-profit checkpoints.
    reference=pd.read_csv(DIR/'endpoints_to_finish.csv').query('dataset==@ds').set_index('arm').loc[ARMS]
    np.testing.assert_allclose(delta.loc[T],reference.profit_at_168h-reference.at['fp','profit_at_168h'],rtol=0,atol=1e-8)
    np.testing.assert_allclose(raw.loc[T],reference.profit_at_168h,rtol=0,atol=1e-8)
    delta.rename(columns=LABEL).to_csv(DEST/f'{ds}_difference_by_hour.csv')
    return src,delta,reference

def num(v):
    return f'{v:+,.2f}'.replace('-','−') if abs(v)>1.e-7 else '0.00'

def draw(fig,ds,frame,kind,box,solo):
    gap=kind=='gap'
    x,y,w,h=box
    ax=fig.add_axes(box)
    if gap:
        ylim,yticks=((-550,64),np.arange(-500,51,100)) if ds=='Kestrel' else ((-65,15),np.arange(-60,11,10))
        xmax=168
    else:
        ylim,yticks=((0,2500),np.arange(0,2501,500)) if ds=='Kestrel' else ((0,280),np.arange(0,281,40))
        xmax=218
    ax.set(xlim=(0,xmax),ylim=ylim,xticks=np.arange(0,xmax+1,24),yticks=yticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:,.0f}'.replace('-','−')))
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d7dde2',lw=.74)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=13.4,pad=4,length=4.5,width=1)
    ax.set_xlabel('Elapsed time (hours)',fontsize=14.5,fontweight='bold',labelpad=5)
    ax.set_ylabel('Profit difference per DC (AUD)' if gap else 'Cumulative profit per DC (AUD)',
                  fontsize=15.2,fontweight='bold',labelpad=9)
    for tick in ax.get_xticklabels():
        if tick.get_text()=='168':tick.set_fontweight('bold')
    if not solo:
        fig.text(x,y+h+.017,'B    Profit difference from FP at the same hour' if gap else 'A    Cumulative operating profit',
                 ha='left',va='bottom',fontsize=17.4,fontweight='bold')
    endvals={}
    order=['fp','nfsp','park','ewa','dron','mahrl','decstream']
    for k in order:
        j=ARMS.index(k)
        series=frame[k].dropna()
        name,c,marker,ls,_=STYLE[k]
        endvals[k]=(series.index[-1],series.iloc[-1])
        n=8
        marks=np.rint((.15+((j*4)%7)*.124+np.arange(n))*(len(series)-1)/n).astype(int)
        width=(1.80 if gap else 1.47) if k!='fp' else (1.35 if gap else 1.65)
        l,=ax.plot(series.index,series.to_numpy(),label=name,lw=width,color=c,ls=ls,
                marker=marker,markevery=marks.tolist(),mfc='white',mew=1.12,ms=5.35,
                dash_capstyle='butt',solid_capstyle='round')
        np.testing.assert_array_equal(l.get_ydata(),series.to_numpy())
        np.testing.assert_array_equal(l.get_xdata(),series.index)
        assert series.min()>=ylim[0] and series.max()<=ylim[1]
        ax.scatter(*endvals[k],s=26,facecolors=c,edgecolors='white',linewidths=.65,clip_on=False,zorder=7)
    ordered=sorted(endvals.items(),key=lambda item:item[1][1])
    # Only label positions are spaced apart; no curve values or time points move.
    norm=lambda z:(z-ylim[0])/(ylim[1]-ylim[0])
    pos=layout_labels(np.array([norm(v) for _,(_,v) in ordered]),.076,.046,.929)
    text=[]
    right=.981
    namex=x+w+.057
    for (key,(tx,v)),height in zip(ordered,pos):
        name,c,*_=STYLE[key]
        yy=y+h*height
        ax.annotate('',xy=(namex-.008,yy),xytext=(x+w*tx/xmax,y+h*norm(v)),xycoords=fig.transFigure,
                    textcoords=fig.transFigure,annotation_clip=False,
                    arrowprops=dict(arrowstyle='-',lw=.88,color=c,alpha=.79,shrinkA=3.1,shrinkB=0))
        for left,label,align in [(namex,name,'left'),(right,num(v) if gap else f'{v:,.2f}','right')]:
            text.append(fig.text(left,yy,label,ha=align,va='center',color=c,fontsize=13.0,fontweight='bold'))
    for left,label,align in [(namex,'Method','left'),(right,'At 168 h (AUD)' if gap else 'At finish (AUD)','right')]:
        text.append(fig.text(left,y+h+.004,label,ha=align,va='bottom',fontsize=12.2,color='#515965',fontweight='bold'))
    assert len(ax.lines)==7
    return text

def save(ds,src,delta,pdf,solo):
    if solo:
        fig=plt.figure(figsize=(13.3,7.3))
        fig.text(.5,.939,NAME[ds]+'   ·   Profit difference from FP',fontsize=21,weight='bold',ha='center')
        labels=draw(fig,ds,delta,'gap',(.095,.14,.61,.706),True)
        tag='vs_FP'
    else:
        fig=plt.figure(figsize=(13.3,16.7))
        fig.text(.5,.966,NAME[ds],fontsize=22.5,weight='bold',ha='center')
        labels=draw(fig,ds,src,'profit',(.095,.454,.61,.465),False)
        labels+=draw(fig,ds,delta,'gap',(.095,.060,.61,.29),False)
        tag='profit_and_gap'
    fig.canvas.draw()
    boxes=[e.get_window_extent() for e in labels]
    assert all(fig.bbox.contains(r.x1,r.y1) for r in boxes)
    assert not any(a.overlaps(b) for i,a in enumerate(boxes) for b in boxes[i+1:])
    path=DEST/f'{ds}_{tag}.png'
    fig.savefig(path,dpi=300)
    fig.savefig('/tmp/'+ds+'_'+tag+'.png',dpi=92)
    pdf.savefig(fig)
    plt.close(fig)
    with Image.open(path) as im:
        assert min(im.info['dpi'])>299
        im.verify()
    print(path,flush=True)

def closest(info,pdf):
    from itertools import combinations
    from matplotlib.ticker import MaxNLocator
    fig,axes=plt.subplots(3,2,figsize=(13.6,9.4))
    fig.subplots_adjust(left=.074,right=.94,top=.846,bottom=.102,hspace=.53,wspace=.29)
    recording=[]
    for col,ds in enumerate(NAME):
        src=info[ds][0].loc[:T]
        dist=sorted(((src[a]-src[b]).abs().mean(),a,b) for a,b in combinations(src,2))
        for ix,(m,a,b) in enumerate(dist):
            # Orient the difference as the higher balance at 168 h minus the other.
            if src.at[T,a]<src.at[T,b]:a,b=b,a
            g=src[a]-src[b]
            recording.append(dict(dataset=ds,rank=ix+1,left=LABEL[a],right=LABEL[b],
                                  mean_absolute_gap=m,at_168h=g.iloc[-1]))
            if ix>=3:continue
            ax=axes[ix,col]
            if ix==0:
                fig.text(ax.get_position().x0,.928,NAME[ds],ha='left',fontsize=21,fontweight='bold')
            c=STYLE[a][1]
            ax.set_title(LABEL[a]+'  −  '+LABEL[b],loc='left',fontsize=15,fontweight='bold',pad=8)
            ax.grid(axis='y',color='#DDE1E6',lw=.8)
            ax.spines[['right','top']].set_visible(False)
            ax.spines['bottom'].set_color('#89929A')
            ax.spines['bottom'].set_linewidth(.8)
            ax.set_xlim(0,168)
            span=g.max()-g.min()
            ax.set_ylim(min(g.min()-.085*span,-.085*span),g.max()+span*.12)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]))
            ax.set_xticks(np.arange(0,169,24))
            ax.tick_params(labelsize=11.7,width=.95,pad=3,length=3.6)
            ax.axhline(0,lw=1,color='#65717E',ls=(0,(4,3)))
            ax.fill_between(g.index,g,0,color=c,alpha=.073,lw=0)
            line,=ax.plot(g.index,g,color=c,lw=1.6,marker=STYLE[a][2],markevery=list(range(96,672,96)),
                          mfc='white',mec=c,ms=5,mew=1.3)
            np.testing.assert_array_equal(line.get_ydata(),src[a]-src[b])
            ax.scatter([168],[g.iloc[-1]],s=30,facecolor=c,edgecolor='white',linewidths=.7,clip_on=False,zorder=6)
            ax.annotate(num(g.iloc[-1]),(168,g.iloc[-1]),xytext=(6,0),textcoords='offset points',
                        ha='left',va='center',color=c,fontweight='bold',fontsize=14,annotation_clip=False)
            if ix==2:ax.set_xlabel('Elapsed time (hours)',fontsize=14,fontweight='bold')
    fig.text(.017,.477,'Cumulative profit difference per DC (AUD)',rotation=90,va='center',fontsize=15,fontweight='bold')
    fig.canvas.draw()
    for ax in axes.flat:
        box=ax.get_tightbbox(fig.canvas.get_renderer())
        assert fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1)
    fig.savefig(DEST/'closest_pairs.png',dpi=300)
    fig.savefig('/tmp/profit_near.png',dpi=95)
    pdf.savefig(fig);plt.close(fig)
    pd.DataFrame(recording).to_csv(DEST/'pairwise_differences.csv',index=False)

def main():
    DEST.mkdir(exist_ok=True)
    info={ds:read_curves(ds) for ds in NAME}
    with PdfPages(DEST/'profit_and_gap.pdf') as pdf:
        for solo in (False,True):
            for ds,(src,delta,ref) in info.items():save(ds,src,delta,pdf,solo)
        closest(info,pdf)
    with pymupdf.open(DEST/'profit_and_gap.pdf') as doc:
        assert len(doc)==5 and all(all(n in doc[i].get_text() for n in LABEL.values()) for i in range(4))
    comparison=pd.concat([ref.assign(gap_to_FP_at_168h=delta.loc[T]) for src,delta,ref in info.values()])
    comparison.to_csv(DEST/'comparison_at_168h.csv')
    print(comparison[['dataset','profit_at_168h','gap_to_FP_at_168h']].round(2))
if __name__=='__main__':main()
