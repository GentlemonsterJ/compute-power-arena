"""Compare seven methods using the archived public-order ledger, without rerunning any agent."""
import argparse
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf

BASE = Path(__file__).resolve().parent
# A dashed line on a solid line and offset hollow markers preserve the two nearly identical paths.
STYLE = {
    'fp': ('FP', '#2268AF', 'o', '-', 2.35),
    'decstream': ('MAS-DecStream + FP', '#D65C15', 's', (0,(4.2,3.3)), 1.85),
    'ewa': ('EWA', '#03806F', '^', '-', 1.92),
    'mahrl': ('MAHRL', '#7952A6', 'D', (0,(6,2,1,2)), 1.84),
    'park': ('Park', '#996A04', 'v', '-', 1.88),
    'dron': ('DRON-D3QN', '#BA365D', 'P', (0,(5,2)), 1.93),
    'nfsp': ('NFSP-D3QN', '#40566A', 'X', '-', 1.78),
}
ARMS=list(STYLE)
WINS = ['Kestrel W1','Kestrel W2','Alibaba W1','Alibaba W2']
NAME={'Kestrel':'Kestrel H100','Alibaba':'Alibaba Spot A100'}
COLOR='#24282E'
mpl.rcParams.update({'font.family':'STIXGeneral','font.size':14,'axes.linewidth':1.35,
                     'xtick.major.size':4.7,'ytick.major.size':4.7,'xtick.major.width':1.1,'ytick.major.width':1.1,
                     'pdf.fonttype':42,'path.simplify':False,'axes.edgecolor':COLOR,'text.color':COLOR,
                     'axes.labelcolor':COLOR,'xtick.color':COLOR,'ytick.color':COLOR,'axes.unicode_minus':False,
                     'figure.facecolor':'white','axes.facecolor':'white'})

def validate(root):
    path=root/'round_charts'
    cols=['window','arm','seed','layout','round','job_id','invitation_h','paid','penalty','incremental_energy_cost','public_margin']
    s=pd.read_parquet(path/'source_rounds.parquet',columns=cols)
    keys=['window','arm','seed','layout']
    assert set(s.arm)==set(ARMS) and set(s.window)==set(WINS) and set(s.seed)==set(range(101,106))
    assert not s.duplicated(keys+['round']).any()
    assert not s.duplicated(keys+['job_id']).any()
    same=s.groupby(['window','seed','layout','round'])
    assert same.size().eq(7).all() and same.job_id.nunique().eq(1).all() and same.invitation_h.nunique().eq(1).all()
    grp=s.groupby(keys)
    assert grp.ngroups==525 and np.array_equal(grp.cumcount().to_numpy()+1,s['round'])
    s['delta']=s.paid-s.penalty-s.incremental_energy_cost
    s['sum']=grp.delta.cumsum()
    np.testing.assert_allclose(s['sum'],s.public_margin,rtol=0,atol=1e-8)
    a=grp['sum'].last().sort_index()
    ledger=pd.read_csv(path/'terminal_audit.csv').set_index(keys,verify_integrity=True).public_margin_ledger.sort_index()
    assert a.index.equals(ledger.index)
    np.testing.assert_allclose(a,ledger,rtol=0,atol=1e-8)
    per_seed=s.groupby(['window','arm','seed','round'])['sum'].mean().reset_index()
    groups=per_seed.groupby(['window','arm','round'])
    assert groups.size().eq(5).all()
    m=groups['sum'].mean().sort_index()
    mean=pd.read_csv(path/'per_round.csv').set_index(['window','arm','round']).sort_index()
    assert m.index.equals(mean.index)
    np.testing.assert_allclose(m,mean.public_margin,atol=1e-8,rtol=0)
    np.testing.assert_allclose(mean[['DC1','DC2','DC3','DC4']].sum(axis=1),m,atol=1e-8,rtol=0)
    results={}
    for k in WINS:
        t=mean.public_margin.loc[k].unstack('arm').loc[:,ARMS]
        assert t.notna().all().all() and np.array_equal(t.index,np.arange(1,len(t)+1))
        results[k]=pd.concat([pd.DataFrame([[0.]*7],columns=ARMS,index=[0]),t]).rename_axis('round')
    for ds in NAME:
        # At p%, take the first floor(N*p/100) invitations in each independent week.
        # Use every empirical jump, no smoothing, and give the two weeks identical weights.
        wk=[results[f'{ds} W{i}'] for i in (1,2)]
        n1,n2=(len(t)-1 for t in wk)
        pts=np.union1d(np.arange(n1+1)*n2,np.arange(n2+1)*n1)
        y=(wk[0].values[pts//n2]+wk[1].values[pts//n1])/2
        results[ds]=pd.DataFrame(y,columns=ARMS,index=100*pts/(n1*n2)).rename_axis('progress_pct')
    ref=pd.read_csv(root/'summary/market_summary.csv').set_index(['window','arm']).public_margin
    ends=pd.DataFrame({k:t.iloc[-1] for k,t in results.items()}).T.rename_axis('window')
    np.testing.assert_allclose(ends,ref.unstack().loc[ends.index,ARMS],rtol=0,atol=1e-8)
    audit=dict(paths=len(a),invitations=len(s),seeds=[101,102,103,104,105],max_error_aud=float((a-ledger).abs().max()),
               rounds={k:len(results[k])-1 for k in WINS},lines_per_chart=7,
               input_sha256=hashlib.sha256((path/'source_rounds.parquet').read_bytes()).hexdigest())
    return results,ends,audit

def layout_labels(raw,spacing,low,high):
    # Isotonic placement minimizes the displacement under a minimum vertical separation.
    blocks=[]
    for i,y in enumerate(raw):
        blocks.append([y-i*spacing,1])
        while len(blocks)>1 and blocks[-2][0]>blocks[-1][0]:
            b,m=blocks.pop(); a,n=blocks.pop()
            blocks.append([(a*n+b*m)/(n+m),n+m])
    z=np.repeat([x for x,n in blocks],[n for x,n in blocks])
    return np.clip(z,low,high-(len(raw)-1)*spacing)+spacing*np.arange(len(raw))

def draw_panel(ax,frame,window,small=False):
    weekly=window in NAME
    ds=window.split()[0]
    title=NAME[ds]+'   ·   '+('Two-week mean' if weekly else 'Week '+window[-1])
    ax.set_title(title,fontsize=15.7 if small else 20,weight='bold',pad=12)
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True); ax.grid(axis='y',lw=.86,color='#D9DDE1')
    ax.tick_params(labelsize=12.3 if small else 14.3,pad=5)
    x=frame.index.to_numpy()
    n=float(x[-1])
    ymin=min(0.,frame.min().min()); ymax=frame.max().max(); span=ymax-ymin
    lo=ymin-.018*span; hi=ymax+.085*span
    ax.set_ylim(lo,hi); ax.set_xlim(0,n*1.008)
    yticks=MaxNLocator(nbins=6,steps=[1,1.5,2,2.5,3,4,5,6,8,10]).tick_values(0,hi)
    ax.set_yticks([y for y in yticks if lo<=y<=hi])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:,.0f}' if v==int(v) else f'{v:,.1f}'))
    xticks=[0,20,40,60,80,100] if weekly else [0,*[int(v) for v in MaxNLocator(nbins=6,integer=True).tick_values(0,n) if 0<v<n*.907],int(n)]
    ax.set_xticks(xticks)
    ax.set_xlabel('Public auction progress (%)' if weekly else 'Public auction round',weight='bold',fontsize=13.6 if small else 16,labelpad=6)
    ax.set_ylabel('Cumulative public margin (AUD)',weight='bold',fontsize=13.6 if small else 16,labelpad=8)
    for j,k in enumerate(ARMS):
        label,c,marker,ls,lw=STYLE[k]
        marks=np.unique(np.searchsorted(x,n*(np.arange(7)+.11+((j*4)%7)*.131)/7))
        ax.plot(x,frame[k].to_numpy(),label=label,color=c,lw=lw*(.84 if small else 1),ls=ls,
                marker=marker,markersize=5.25 if small else 6.5,markevery=marks.tolist(),mew=1.25 if small else 1.4,
                mec=c,mfc='white',solid_capstyle='round',dash_capstyle='butt',drawstyle='steps-post' if weekly else 'default')
    values=frame.iloc[-1].sort_values()
    pos=layout_labels((values.values-lo)/(hi-lo),.087 if small else .073,.043,.974)
    tag=[]
    for k,v,yt in zip(values.index,values.values,pos):
        name,c,marker,_,_=STYLE[k]
        # Leader lines move the labels only, never the data.
        y=(v-lo)/(hi-lo)
        ax.annotate('',xy=(1.035,yt),xytext=(n/ax.get_xlim()[1],y),xycoords=ax.transAxes,textcoords=ax.transAxes,
                    arrowprops=dict(arrowstyle='-',lw=.95,color=c,shrinkA=0,shrinkB=0),annotation_clip=False)
        ax.scatter([n],[v],s=19 if small else 25,facecolors=c,edgecolors='white',linewidths=.7,zorder=6,clip_on=False)
        fs=11.2 if small else 13.6
        tag.append(ax.text(1.049,yt,name,transform=ax.transAxes,ha='left',va='center',color=c,weight='bold',fontsize=fs))
        tag.append(ax.text(1.535 if small else 1.473,yt,f'{v:,.2f}',transform=ax.transAxes,ha='right',va='center',color=c,
                           fontsize=fs,weight='bold'))
    assert len(ax.lines)==7
    return tag

def page(results,keys):
    single=len(keys)==1
    fig=plt.figure(figsize=(11.5,5.85) if single else (19,10.6))
    tags=[]
    for i,k in enumerate(keys):
        xy=[.098,.154,.595,.716] if single else [.064+.5*(i%2),.575-.49*(i//2),.269,.352]
        ax=fig.add_axes(xy)
        tags.append(draw_panel(ax,results[k],k,not single))
    fig.canvas.draw()
    for a,group in zip(fig.axes,tags):
        rec=[e.get_window_extent() for e in group]
        assert not any(u.overlaps(v) for i,u in enumerate(rec) for v in rec[i+1:]),[w.get_text() for w in group]
        box=a.get_tightbbox(fig.canvas.get_renderer())
        assert fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1),box
    return fig

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=BASE/'results')
    root=p.parse_args().root.resolve()
    dest=root/'round_charts'/'seven_methods'
    dest.mkdir(exist_ok=True,parents=True)
    results,ends,audit=validate(root)
    files=[]
    with PdfPages(dest/'seven_methods.pdf') as pdf:
        for key in [*NAME,*WINS,'overview']:
            fig=page(results,[key] if key!='overview' else WINS)
            stem=key.replace(' ','_')+('_weekly_mean' if key in NAME else '')+'_seven'
            image=dest/(stem+'.png')
            fig.savefig(image,dpi=300 if key!='overview' else 230)
            pdf.savefig(fig)
            if key!='overview':
                results[key].rename(columns={k:v[0] for k,v in STYLE.items()}).to_csv(dest/(stem+'.csv'))
            if key in ['Kestrel W1','overview']:
                fig.savefig('/tmp/arena7_'+key.replace(' ','_')+'.png',dpi=98 if key!='overview' else 85)
            plt.close(fig)
            with Image.open(image) as im:im.verify()
            files.append(image.name)
    with pymupdf.open(dest/'seven_methods.pdf') as doc:
        assert len(doc)==7
        for page_ in doc:
            text=page_.get_text()
            assert all(v[0] in text for v in STYLE.values())
    ends.rename(columns={k:v[0] for k,v in STYLE.items()}).to_csv(dest/'endpoints_aud.csv')
    audit['png']=files
    (dest/'verified.json').write_text(json.dumps(audit,indent=2))
    with ZipFile(dest/'seven_png.zip','w',compression=ZIP_DEFLATED) as z:
        for f in files:z.write(dest/f,f)
    print(ends.round(2).to_string())
    print(dest)
if __name__=='__main__':main()
