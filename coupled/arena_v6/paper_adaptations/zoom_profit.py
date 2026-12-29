"""Plot the verified, unsubtracted profit balance for the last arrival day and settlement."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .plot_seven import ARMS,STYLE,NAME,BASE,layout_labels,plt,FuncFormatter,PdfPages
from PIL import Image
import pymupdf

DIR=BASE/'results'/'round_charts'/'operating_profit'
RANGE={'Kestrel':(1500,2400,100),'Alibaba':(140,270,10)}
START=144
STOP=168
END=360
def verified(ds):
    t=pd.read_csv(DIR/(ds+'_per_dc.csv'),index_col='hours')
    assert t.columns.tolist()==[STYLE[a][0] for a in ARMS]
    t.columns=ARMS
    np.testing.assert_array_equal(t.index,np.arange(0,END+.25,.25))
    official=pd.read_csv(BASE/'results'/'summary'/'market_summary.csv').set_index(['window','arm'])
    delta=(t.iloc[-1]-official.loc[ds].profit.reindex(ARMS)).abs()
    assert delta.max()<1.e-7 and not t.isna().any().any()
    view=t.loc[START:END]
    lo,hi,step=RANGE[ds]
    assert lo<view.min().min()<=view.max().max()<hi
    return view,float(delta.max())

def chart(ds,t,split=True):
    low,high,step=RANGE[ds]
    fig=plt.figure(figsize=(13.2,7.05))
    if split:
        boxes=[(.084,.139,.317,.703),(.432,.139,.306,.703)]
        bounds=[(START,STOP,6),(STOP,END,48)]
    else:
        boxes=[(.084,.139,.654,.703)]
        bounds=[(START,END,24)]
    tag_art=[]
    axes=[]
    for i,(box,(a,b,dt)) in enumerate(zip(boxes,bounds)):
        ax=fig.add_axes(box)
        axes.append(ax)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d9dfe5',lw=.85)
        ax.spines[['right','top']].set_visible(False)
        ax.set_ylim(low,high)
        ax.set_xlim(a,b)
        ax.set_yticks(np.arange(low,high+.1,step))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:,.0f}'))
        ax.set_xticks(np.arange(a,b+1,dt))
        ax.tick_params(labelsize=13.2,pad=5)
        if i==0:
            ax.set_ylabel('Cumulative operating profit per DC (AUD)',fontsize=16,weight='bold',labelpad=9)
        else:
            ax.tick_params(axis='y',labelleft=False,length=0)
            ax.spines['left'].set_visible(False)
        if split:
            ax.set_title(['Final 24 hours of order arrivals','192-hour settlement period'][i],fontsize=15.6,
                         color='#435464',pad=12)
        else:
            ax.axvspan(STOP,END,color='#f5f8fb',zorder=-3)
            ax.axvline(STOP,lw=1,ls='--',color='#7a8b9b')
            ax.set_title('New orders stop at hour 168',fontsize=14.5,color='#435464',pad=11)
        sub=t.loc[a:b]
        for j,k in enumerate(ARMS):
            name,c,m,ls,_=STYLE[k]
            # Solid/hollow symbol offsets prevent identical x positions on nearby series.
            size=4 if split else 8
            mark=np.rint((np.arange(size)+.10+((j*4)%7)*.134)*(len(sub)-1)/size).astype(int)
            ax.plot(sub.index,sub[k],color=c,lw=(1.68 if ds=='Kestrel' else 1.48),ls=ls,
                    marker=m,markevery=mark.tolist(),mfc='white',mew=1.16,ms=5.25,label=name,
                    solid_capstyle='round',dash_capstyle='butt')
            np.testing.assert_array_equal(ax.lines[-1].get_ydata(),t.loc[a:b,k].values)
    if split:
        for ax,x in zip(axes,[1,0]):
            ax.plot([x-.008,x+.008],[-.01,.01],transform=ax.transAxes,lw=1.4,
                    color='#30353b',clip_on=False)
    fig.text(.411,.042,'Elapsed time (hours)',fontsize=16.5,weight='bold',ha='center')
    fig.text(.5,.946,NAME[ds]+'   ·   Cumulative operating profit',fontsize=21,
             weight='bold',ha='center')
    ax=axes[-1]
    vals=t.iloc[-1].sort_values()
    coords=layout_labels((vals.values-low)/(high-low),.074,.036,.967)
    for (k,v),ty in zip(vals.items(),coords):
        name,c,marker,*_=STYLE[k]
        start_y=.139+.703*(v-low)/(high-low)
        y=.139+.703*ty
        ax.scatter([END],[v],s=20,facecolor=c,edgecolor='white',linewidths=.55,zorder=5,clip_on=False)
        ax.annotate('',xy=(.762,y),xytext=(.738,start_y),xycoords=fig.transFigure,textcoords=fig.transFigure,
                    arrowprops=dict(arrowstyle='-',lw=1.0,color=c,shrinkA=0,shrinkB=0),annotation_clip=False)
        for x,label,ha in [(.768,name,'left'),(.982,f'{v:,.2f}','right')]:
            tag_art.append(fig.text(x,y,label,fontsize=13.4,weight='bold',color=c,ha=ha,va='center'))
    fig.canvas.draw()
    boxes=[txt.get_window_extent() for txt in tag_art]
    assert not any(a.overlaps(b) for j,a in enumerate(boxes) for b in boxes[j+1:])
    assert all(fig.bbox.contains(b.x1,b.y1) for b in boxes)
    all_ticks=[p.get_window_extent() for ax in axes for p in ax.get_xticklabels()]
    assert all(not l.overlaps(r) for l,r in zip(all_ticks,all_ticks[1:]))
    return fig

def main():
    stats={}
    with PdfPages(DIR/'operating_profit_zoom.pdf') as pdf:
        for ds in NAME:
            t,err=verified(ds)
            stats[ds]=dict(from_hour=START,to_hour=END,ylim=RANGE[ds][:2],last_point_max_abs_error_AUD=err,
                         values_changed=False,series=len(t.columns))
            for split in (True,False):
                fig=chart(ds,t,split)
                tag='zoom' if split else 'zoom_linear'
                path=DIR/f'{ds}_per_dc_{tag}.png'
                fig.savefig(path,dpi=300)
                if split:
                    fig.savefig('/tmp/arena_profit_zoom_'+ds+'.png',dpi=96)
                    pdf.savefig(fig)
                plt.close(fig)
                with Image.open(path) as im:
                    assert min(im.info['dpi'])>299
                    im.verify()
                print(path,flush=True)
    with pymupdf.open(DIR/'operating_profit_zoom.pdf') as pdf:
        assert len(pdf)==2
        for p in pdf:
            assert all(STYLE[a][0] in p.get_text() for a in ARMS)
    (DIR/'zoom_audit.json').write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=='__main__':main()
