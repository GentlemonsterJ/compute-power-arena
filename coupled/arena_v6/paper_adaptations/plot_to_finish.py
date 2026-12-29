"""Draw each mean operating-profit series until its last occupied or settled quarter."""
from .plot_seven import ARMS,STYLE,NAME,BASE,plt,FuncFormatter,PdfPages,layout_labels,pymupdf
import numpy as np
import pandas as pd
from PIL import Image

DIR=BASE/'results'/'round_charts'/'operating_profit'
def get_cutoffs():
    ref=pd.read_csv(BASE/'evaluation_plan.csv')
    key=['window','layout','seed','arm']
    cut=pd.read_csv(DIR/'settlement_cutoffs.csv')
    wanted=ref[['window','layout','seed']].merge(pd.DataFrame({'arm':ARMS}),how='cross')
    assert len(cut)==len(wanted)==525
    assert cut.merge(wanted,how='outer',on=key,validate='one_to_one',indicator=True)._merge.eq('both').all()
    c=cut[['last_settlement_h','last_busy_quarter_end_h']]
    assert np.isfinite(c.to_numpy()).all()
    cut['stop_h']=np.ceil(c.max(axis=1)*4)/4
    assert cut.stop_h.between(168,360).all()
    cut['dataset']=cut.window.str.split().str[0]
    return cut.groupby(['dataset','arm']).stop_h.max()

def render(ds,stops):
    raw=pd.read_csv(DIR/(ds+'_per_dc.csv'),index_col='hours')
    assert raw.columns.tolist()==[STYLE[k][0] for k in ARMS]
    np.testing.assert_array_equal(raw.index,np.arange(0,360.25,.25))
    raw.columns=ARMS
    assert raw.iloc[0].eq(0).all()
    fig=plt.figure(figsize=(14.7,7.7))
    xend=218
    ymax,ystep=(2500,500) if ds=='Kestrel' else (280,40)
    ax=fig.add_axes([.075,.129,.605,.756])
    ax.set_xlim(0,xend);ax.set_ylim(0,ymax)
    ax.set_xticks(np.arange(0,xend,24))
    ax.set_yticks(np.arange(0,ymax+1,ystep))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:,.0f}'))
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.85,color='#D6DCE2')
    ax.tick_params(labelsize=14,pad=5)
    ax.set_xlabel('Elapsed time (hours)',fontsize=17,weight='bold',labelpad=9)
    ax.set_ylabel('Cumulative operating profit per DC (AUD)',fontsize=16.5,weight='bold',labelpad=11)
    for tick in ax.get_xticklabels():
        if tick.get_text()=='168':tick.set_weight('bold')
    fig.text(.5,.941,NAME[ds]+'   ·   Cumulative operating profit',fontsize=22,weight='bold',ha='center')
    curves={}
    record=[]
    for j,k in enumerate(ARMS):
        name,c,m,ls,lw=STYLE[k]
        end=stops.at[k]
        s=raw.loc[:end,k]
        assert len(s)==int(4*end)+1 and s.index[-1]==end
        assert s.index[672]==168 and s.max()<ymax and s.min()>=-1.e-10
        curves[name]=s
        marks=np.rint((np.arange(9)+.12+((j*4)%7)*.13)*(len(s)-1)/9).astype(int)
        line,=ax.plot(s.index,s.to_numpy(),color=c,ls=ls,lw=1.83 if k=='fp' else 1.55,
                marker=m,ms=5.9,markevery=marks.tolist(),mfc='white',mew=1.22,
                solid_capstyle='round',dash_capstyle='butt',label=name)
        np.testing.assert_array_equal(line.get_xdata(),s.index)
        np.testing.assert_array_equal(line.get_ydata(),s.values)
        ax.scatter([end],[s.iloc[-1]],s=32,facecolor=c,edgecolor='white',lw=.8,zorder=6)
        record.append(dict(dataset=ds,arm=k,method=name,end_h=end,profit_at_168h=s.at[168],
                           profit_at_end=s.iloc[-1],profit_at_360h=raw.at[360,k]))
    tab=pd.DataFrame(record).sort_values('profit_at_end',ascending=True)
    labels=layout_labels(tab.profit_at_end.to_numpy()/ymax,.069,.045,.92)
    tags=[]
    for pos,r in zip(labels,tab.itertuples(index=False)):
        name,c,*_=STYLE[r.arm]
        y=.129+.756*pos
        start=(.075+.605*r.end_h/xend,.129+.756*r.profit_at_end/ymax)
        ax.annotate('',xy=(.710,y),xytext=start,xycoords=fig.transFigure,textcoords=fig.transFigure,
            arrowprops=dict(arrowstyle='-',lw=.83,color=c,alpha=.73,shrinkA=3.2,shrinkB=0),annotation_clip=False)
        for x,txt,ha in [(.718,name,'left'),(.916,f'{r.end_h:.2f}','right'),(.985,f'{r.profit_at_end:,.2f}','right')]:
            tags.append(fig.text(x,y,txt,fontsize=13.9,color=c,weight='bold',va='center',ha=ha))
    yheader=.129+.756*max(.79,max(labels)+.065)
    for x,word,ha in [(.718,'Method','left'),(.916,'End (h)','right'),(.985,'AUD / DC','right')]:
        tags.append(fig.text(x,yheader,word,fontsize=12.8,color='#505762',weight='bold',ha=ha,va='center'))
    fig.canvas.draw()
    bounds=[t.get_window_extent() for t in tags]
    assert len(ax.lines)==7 and ax.get_xlim()[0]==ax.get_ylim()[0]==0
    assert all(fig.bbox.contains(b.x1,b.y1) for b in bounds)
    assert not any(a.overlaps(b) for i,a in enumerate(bounds) for b in bounds[i+1:])
    pd.DataFrame(curves).rename_axis('hours').to_csv(DIR/(ds+'_to_finish.csv'))
    return fig,tab.iloc[::-1]

def main():
    cut=get_cutoffs()
    tables=[]
    with PdfPages(DIR/'operating_profit_to_finish.pdf') as pdf:
        for ds in NAME:
            fig,log=render(ds,cut.loc[ds])
            out=DIR/(ds+'_to_finish.png')
            fig.savefig(out,dpi=300)
            fig.savefig('/tmp/arena_finish_'+ds+'.png',dpi=90)
            pdf.savefig(fig)
            plt.close(fig)
            with Image.open(out) as im:
                assert min(im.info['dpi'])>299
                im.verify()
            tables.append(log)
            print(out)
    with pymupdf.open(DIR/'operating_profit_to_finish.pdf') as doc:
        assert len(doc)==2 and all(all(STYLE[k][0] in p.get_text() for k in ARMS) for p in doc)
    tab=pd.concat(tables,ignore_index=True)
    tab.to_csv(DIR/'endpoints_to_finish.csv',index=False)
    print(tab.round(2).to_string(index=False))
if __name__=='__main__':main()
