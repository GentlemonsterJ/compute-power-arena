"""Reconcile public margin with total operating profit, in ledger-time order."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from .plot_seven import ARMS,STYLE,NAME,BASE,layout_labels,plt,FuncFormatter,PdfPages
D=BASE/'results'
OUT=D/'round_charts'/'operating_profit'
LEGACY=BASE.parent/'half_pricing/results/full'
SIGNS=dict(revenue=1,sold=1,bought=-1,credit_in=1,credit_out=-1,fines=-1,transfer=-1,auction=-1,electricity=-1)
PLAN=pd.read_csv(BASE/'evaluation_plan.csv')
END=360
T=np.arange(END*4+1)/4
assert PLAN.hours.eq(168).all()
assert json.loads((LEGACY/'design.json').read_text())['base']['tail']==END-168

def read(task):
    p,k=task
    rel=Path(p.layout)/f'{p.dataset}_{p.offset_h}'/str(p.seed)
    folder=LEGACY/rel/k if k in ['fp','park','ewa'] else D/k/'paths'/rel
    manifest=json.loads((folder/'verified.json').read_text())['hashes']
    def get(key):
        f=folder/(key+'.parquet')
        assert sha256(f.read_bytes()).hexdigest()==manifest.get(f.name,manifest.get(key))
        return pd.read_parquet(f,use_threads=False)
    raw=get('ledger')
    c=get('centers').sort_values('dc')
    assert set(raw.item)<=set(SIGNS) and raw.time.between(0,END).all() and raw.amount.notna().all()
    signed=raw.amount*raw.item.map(SIGNS)
    ledger=raw.groupby(['dc','item']).amount.sum().unstack().reindex(index=range(4),columns=list(SIGNS)).fillna(0)
    np.testing.assert_allclose(ledger,c[list(SIGNS)],rtol=0,atol=1e-7)
    actual=ledger@pd.Series(SIGNS)
    np.testing.assert_allclose(actual,c.profit,rtol=0,atol=1e-7)
    np.testing.assert_allclose([ledger.sold.sum(),ledger.credit_in.sum()],[ledger.bought.sum(),ledger.credit_out.sum()],rtol=0,atol=1e-7)
    buckets=np.searchsorted(T,raw.time.to_numpy(),side='left')
    y=np.bincount(buckets,weights=signed.to_numpy(),minlength=len(T)).cumsum()/4
    np.testing.assert_allclose(y[-1],actual.mean(),rtol=0,atol=1e-7)
    return (p.window,k,p.seed,p.layout),y

def plot(t,ds):
    fig=plt.figure(figsize=(11.8,5.95))
    ax=fig.add_axes([.105,.155,.59,.705])
    ax.set_title(NAME[ds]+'   ·   Mean operating profit per data center',fontsize=18.6,weight='bold',pad=14)
    ax.grid(axis='y',lw=.83,color='#D9DDE1');ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.axvspan(168,360,color='#F2F5F8',zorder=-2)
    ax.axvline(168,lw=1,color='#8494A2',ls='--')
    for x,name in [(84,'Order arrivals'),(264,'Settlement tail')]:
        ax.text(x,.97,name,fontsize=13,ha='center',va='top',color='#516271',transform=ax.get_xaxis_transform())
    ax.set_xlim(0,362);ax.set_xticks([0,48,96,144,168,216,264,312,360])
    low=min(0,t.min().min());high=t.max().max()
    lo=low-(high-low)*.023;hi=high+(high-low)*.139
    ax.set_ylim(lo,hi)
    ax.set_xlabel('Elapsed time (hours)',weight='bold',fontsize=16,labelpad=7)
    ax.set_ylabel('Cumulative operating profit per DC (AUD)',fontsize=15.4,weight='bold',labelpad=8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:,.0f}'))
    for j,k in enumerate(ARMS):
        _,c,m,ls,lw=STYLE[k]
        marks=np.round((np.arange(8)+.1+((j*4)%7)*.135)*180).astype(int)
        ax.plot(T,t[k],color=c,marker=m,markevery=marks.tolist(),mfc='white',mew=1.3,ms=6.2,ls=ls,lw=lw,solid_capstyle='round')
    values=t.iloc[-1].sort_values()
    # Spread the labels (not the recorded endpoints) to separate near-equal methods.
    coords=layout_labels((values.values-lo)/(hi-lo),.084,.05,.955)
    tags=[]
    for (k,v),y in zip(values.items(),coords):
        name,c,*_=STYLE[k]
        ax.scatter([360],[v],s=23,facecolors=c,edgecolors='white',lw=.7,zorder=6)
        ax.annotate('',xy=(1.053,y),xytext=(360/362,(v-lo)/(hi-lo)),xycoords=ax.transAxes,textcoords=ax.transAxes,
            arrowprops=dict(arrowstyle='-',lw=.96,color=c,shrinkA=0,shrinkB=0),annotation_clip=False)
        for x,s,ha in [(1.065,name,'left'),(1.468,f'{v:,.2f}','right')]:
            tags.append(ax.text(x,y,s,ha=ha,va='center',fontsize=13.4,fontweight='bold',color=c,transform=ax.transAxes))
    fig.canvas.draw()
    boxes=[tag.get_window_extent() for tag in tags]
    assert not any(a.overlaps(b) for j,a in enumerate(boxes) for b in boxes[j+1:])
    assert all(fig.bbox.contains(b.x1,b.y1) for b in boxes)
    return fig

def main():
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        items=dict(ex.map(read,[(p,k) for p in PLAN.itertuples(index=False) for k in ARMS]))
    assert len(items)==525
    daily=pd.DataFrame.from_dict(items,orient='index',columns=T)
    daily.index=pd.MultiIndex.from_tuples(daily.index,names=['window','arm','seed','layout'])
    seed=daily.groupby(level=['window','arm','seed']).mean()
    assert seed.groupby(level=['window','arm']).size().eq(5).all()
    weekly=seed.groupby(level=['window','arm']).mean()
    avg=weekly.groupby([weekly.index.get_level_values('window').str.split().str[0],weekly.index.get_level_values('arm')]).mean()
    curves=pd.concat([weekly,avg]).sort_index()
    s=pd.read_csv(D/'summary/market_summary.csv').set_index(['window','arm']).sort_index()
    assert s.index.equals(curves.index)
    diff=(s.profit-curves[360]).abs()
    assert diff.max()<1e-7
    endpoints=pd.read_csv(D/'round_charts'/'seven_methods'/'endpoints_aud.csv',index_col='window')
    bridge=s[['public_rev','public_fine','public_electricity','public_margin','local_rev','transfer','auction','profit_total','profit']].copy()
    bridge['local_fines']=s.fines-s.public_fine
    bridge['remaining_power']=s.electricity-s.public_electricity
    bridge['other_net']=s.local_rev-bridge.local_fines-bridge.remaining_power-s.transfer-s.auction
    bridge['public_per_dc']=bridge.public_margin/4
    bridge['other_per_dc']=bridge.other_net/4
    bridge['recomputed']=bridge.public_per_dc+bridge.other_per_dc
    bridge['at_168h']=curves[168]
    bridge['tail_change']=curves[360]-curves[168]
    bridge['ledger_per_dc']=curves[360]
    bridge['chart_public_total']=[endpoints.at[w,STYLE[k][0]] for w,k in bridge.index]
    np.testing.assert_allclose(bridge.public_margin,bridge.chart_public_total,atol=1e-7,rtol=0)
    np.testing.assert_allclose(bridge.public_margin,s.public_rev-s.public_fine-s.public_electricity,atol=1e-7,rtol=0)
    np.testing.assert_allclose(bridge.recomputed,bridge.profit,atol=1e-7,rtol=0)
    bridge.to_csv(OUT/'reconciliation.csv')
    print('Max endpoint error',diff.max(),'AUD',flush=True)
    print(bridge.loc['Kestrel'][['public_per_dc','other_per_dc','profit','at_168h','tail_change']].round(3).to_string(),flush=True)
    with PdfPages(OUT/'operating_profit.pdf') as pdf:
        for ds in NAME:
            df=curves.loc[ds].loc[ARMS].T
            df.index.name='hours'
            df.rename(columns={k:v[0] for k,v in STYLE.items()}).to_csv(OUT/(ds+'_per_dc.csv'))
            fig=plot(df,ds)
            fig.savefig(OUT/(ds+'_per_dc.png'),dpi=300)
            fig.savefig('/tmp/profit_'+ds+'.png',dpi=90)
            pdf.savefig(fig);plt.close(fig)
    (OUT/'audit.json').write_text(json.dumps(dict(paths=len(daily),centers=len(daily)*4,rows_checked=len(s),max_error_AUD=diff.max(),step_minutes=15,source='ledger.parquet',order_hours=168,tail_hours=192),indent=2))
if __name__=='__main__':main()
