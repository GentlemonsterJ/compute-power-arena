"""Primary learning curves for each DC, one predetermined seed, plus the 12-seed delta sweep."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from experiments.ewa import SPEC,C,ROOT,TAB,FIG,COEF,times,probabilities_at_decisions
from experiments.report_ewa import SCENES,METHODS
from src.metrics.five import HEADER

INK='#132F47';MUTED='#47637A';TEAL='#006C62';WARM='#AC5724'
PALETTE=['#125E99','#009A86','#E17935','#7357A2','#962E61','#689336','#874729','#0581A3','#B79520','#273351']
SEED=SPEC['seeds'][0]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':INK,
  'text.color':INK,'xtick.color':MUTED,'ytick.color':MUTED,'axes.spines.right':False,
  'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'pdf.fonttype':42,
  'axes.titlesize':12,'axes.titleweight':'bold','axes.titlecolor':INK})
def clean(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',lw=.65,color='#DDE5EB')
    ax.tick_params(axis='both',which='major',length=0,pad=5,labelsize=9)
def page(f,title,label,info,foot):
    f.text(.056,.948,label,color=TEAL,fontsize=10,weight='bold')
    f.text(.056,.888,title,fontsize=21,weight='bold')
    f.text(.056,.843,info,color=MUTED,fontsize=11)
    f.text(.056,.033,foot,color=MUTED,fontsize=9.5)
def load(name,scene,d):
    logs=[]
    for dc in range(4):
        suffix='ALL' if scene=='ALL' else scene+str(dc)
        key=f'd{round(10*d)}_{suffix}'
        df=pd.read_parquet(ROOT/name/'learning'/str(SEED)/(key+'.parquet'),use_threads=False)
        x=df.loc[df.dc==dc].copy()
        p=probabilities_at_decisions(x,dc)
        logs.append(x.join(p))
    return logs

def plots(name,scene,delta,pdf):
    logs=load(name,scene,delta)
    total=times(name)[2]/3600
    switch=times(name)[1]/3600
    who=SPEC['datasets'][name]['name']
    desc=SCENES[scene]
    label=f'{who.upper()}      /      {desc.upper()}      /      SEED {SEED}      /      δ = {delta:g}'
    prefix=FIG/(name+'_'+scene+f'_d{round(delta*10)}')
    means=lambda y: y.rolling(75,min_periods=1).mean()
    for mode in ['quotes','probabilities','benefits']:
        if mode=='quotes':
            f,axs=plt.subplots(2,2,figsize=(13.5,8.4),sharex=True,sharey=True)
            page(f,'Seller bids and market prices',label,'Running means over the latest 75 eligible decisions. Each observation uses the price at the auction attempt.',
                 'Horizontal axis in simulation hours. The dotted line marks the switch from the initial λ to the value selected on past data.')
            for dc,(x,ax) in enumerate(zip(logs,axs.flat)):
                y=x.sort_values('decision')
                ax.plot(y.bid_s/3600,means(y.market_price),color='#91AABC',lw=1.45,label='Market price')
                ax.plot(y.bid_s/3600,means(y.bid),color=PALETTE[dc],lw=1.5,label='Submitted bid')
                ax.set_title(f'DC{dc}     /     Mean coefficient {y.coefficient.mean():.3f}',loc='left',pad=8)
                ax.legend(fontsize=8,ncol=2,frameon=False,loc='lower left')
                ax.set_ylim(bottom=0)
                if dc%2==0:ax.set_ylabel('Simulated currency')
        elif mode=='probabilities':
            f,axs=plt.subplots(2,2,figsize=(13.5,8.4),sharex=True,sharey=True)
            page(f,'Selection probability by price coefficient',label,'Each curve uses the pre-bid Softmax probability, averaged over up to 75 recent decisions.',
                 'Horizontal axis in simulation hours. The dotted line marks the change in λ. All ten strategies start at probability 0.10.')
            for dc,(x,ax) in enumerate(zip(logs,axs.flat)):
                y=x.sort_values('decision')
                for j,coef in enumerate(COEF):
                    ax.plot(y.bid_s/3600,means(y[f'preP{j}']),color=PALETTE[j%10],lw=.93,alpha=.9)
                ax.set_title(f'DC{dc}     /     {len(y):,} decisions',loc='left')
                if dc%2==0:ax.set_ylabel('Probability')
            f.legend([Line2D([],[],color=PALETTE[i%10],lw=2) for i in range(len(COEF))],[f'{x:.1f}P' for x in COEF],
                     loc='center',ncol=len(COEF),bbox_to_anchor=(.51,.793),frameon=False,fontsize=9)
        else:
            f,ax=plt.subplots(figsize=(13.5,8.4))
            axs=np.array([ax])
            page(f,'Cumulative realized benefits',label,'Winning orders enter the curve at completion or the common cutoff. Losing a bid contributes zero.',
                 'The vertical dotted line marks the change in λ. Labels show the final realized total for each independent seller.')
            for dc,x in enumerate(logs):
                ax.step(np.r_[0,x.feedback_s.values/3600,total],np.r_[0,x.cumulative.values,x.cumulative.iloc[-1]],
                        where='post',color=PALETTE[dc],lw=1.55,label=f'DC{dc}     {x.cumulative.iloc[-1]:,.0f}')
            ax.axhline(0,color='#8A9BA6',lw=.85)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:,.0f}'))
            ax.set_xlabel('Simulation hours');ax.set_ylabel('Benefits in simulated currency')
            f.legend(loc='center',ncol=4,bbox_to_anchor=(.51,.785),frameon=False)
        for ax in axs.flat:
            clean(ax);ax.set_xlim(0,total);ax.axvline(switch,color=INK,lw=1,alpha=.65,ls=':')
        f.subplots_adjust(left=.095,right=.965,top=.73 if mode!='quotes' else .76,bottom=.12,hspace=.41,wspace=.14)
        pdf.savefig(f)
        if delta==0 and scene=='ALL':f.savefig(str(prefix)+'_'+mode+'.png',dpi=150)
        plt.close(f)

def sweep(pdf):
    stats=pd.read_csv(TAB/'statistics.csv')
    f,axs=plt.subplots(2,3,figsize=(13.5,8.4))
    page(f,'Realized benefits across feedback settings','EWA SELLER     /     BOTH DATASETS     /     12 PAIRED SEEDS',
         'Means and 95% t intervals. Each panel has its own scale. The orange series uses competitors’ bids for hypothetical payoffs.',
         'δ = 0 uses own feedback only. A averages four rotations per seed. B averages four independent centers within one market per seed.')
    for i,(name,cfg) in enumerate(SPEC['datasets'].items()):
        for j,(scene,desc) in enumerate(SCENES.items()):
            ax=axs[i,j];clean(ax)
            part=stats[(stats.dataset==name)&(stats.scene==scene)&(stats.dc=='avg')&(stats.metric=='Benefits')].set_index('Method').loc[METHODS[2:]]
            y=part['mean'].values/1000;err=(part.ci_high.values-part['mean'].values)/1000
            for xx,(val,e) in enumerate(zip(y,err)):
                ax.errorbar(xx,val,yerr=e,fmt='o',markersize=7,capsize=5,color=TEAL if xx==0 else WARM,lw=1.6)
            ax.plot(np.arange(1,len(y)),y[1:],color=WARM,lw=1,alpha=.55)
            ax.set_title(desc.replace('Three ','3 ').replace('Four ','4 '),loc='left',fontsize=11)
            ax.set_xticks(range(len(y)),[f'δ={x:g}' for x in C['deltas']])
            ax.set_xlim(-.45,len(y)-.55)
            ax.margins(y=.24)
            if not j:ax.set_ylabel(cfg['name']+'\nBenefits (thousands)',weight='bold',fontsize=10)
    f.subplots_adjust(left=.10,right=.955,top=.77,bottom=.123,hspace=.44,wspace=.25)
    pdf.savefig(f);f.savefig(FIG/'delta_comparison.png',dpi=155);plt.close(f)

def summary(pdf,name,cfg):
    from matplotlib.patches import Rectangle
    f=plt.figure(figsize=(14.3,10.7))
    def box(x,y,w,h,c):
        f.add_artist(Rectangle((x,y),w,h,facecolor=c,zorder=-1))
    def txt(x,y,s,sz=9.5,fg=INK,bold=False,align='left'):
        f.text(x,y,s,fontsize=sz,weight='bold' if bold else 'normal',ha=align,va='center',color=fg)
    txt(.038,.963,'EWA SELLER (ADAPTED)     /     REVERSE VICKREY      /      12 PAIRED SEEDS',10,TEAL,True)
    txt(.038,.924,cfg['name']+'    /    Market results',21,INK,True)
    txt(.038,.885,f'{cfg["orders"]:,} valid arrivals     •     4 × {cfg["gpu_per_center"]} GPUs     •     {cfg["window_hours"]:,} h     •     Mean ± sample SD     •     Benefits in simulated currency',11,MUTED)
    edges=[.038,.282,.448,.562,.700,.822,.967]
    for i,(scene,label) in enumerate(SCENES.items()):
        frame=pd.read_csv(TAB/name/(scene+'_avg.csv'),keep_default_na=False)
        h=.852-.262*i
        txt(.038,h,label,12,INK,True)
        txt(.966,h,'Rotation average' if i<2 else 'Per-center average',10,MUTED,False,'right')
        box(.038,h-.052,.662,.037,INK);box(.700,h-.052,.267,.037,TEAL)
        for j,col in enumerate(HEADER):
            col=col.replace('Violation Rate','Violation\nRate').replace('Utilization','\nUtilization').replace('Completion Rate','\nCompletion Rate')
            txt(edges[j+1]-.008 if j else .046,h-.033,col,9,'white',True,'right' if j else 'left')
        for k,values in enumerate(frame.values.tolist()):
            y=h-.052-(k+1)*.0275
            bg=('#F2F6FA' if k%2==0 else '#E9EFF5') if k<3 else ('#FFF6E9' if k%2==0 else '#FCEFD9')
            box(.038,y,.929,.0275,bg)
            for j,cell in enumerate(values):
                txt(edges[j+1]-.008 if j else .046,y+.01375,cell,9.65,WARM if k>=3 and not j else TEAL if j>=4 else INK,j==0,'right' if j else 'left')
    txt(.038,.074,'Blue rows use only own feedback or fixed rules. Orange rows use rival bids for hypothetical updates and are reported separately.',10,WARM,True)
    txt(.038,.048,'First three metrics are per seller. The two green columns measure the full market. The four rotations are averaged within each seed.',10,MUTED)
    pdf.savefig(f);plt.close(f)

def main():
    FIG.mkdir(parents=True,exist_ok=True)
    with PdfPages(TAB/'ewa_results.pdf') as pdf:
        for n,cfg in SPEC['datasets'].items():summary(pdf,n,cfg)
        sweep(pdf)
        for n in SPEC['datasets']:plots(n,'ALL',0,pdf)
    with PdfPages(FIG/'learning_all.pdf') as pdf:
        for n in SPEC['datasets']:
            for scene in SCENES:
                for delta in C['deltas']:
                    plots(n,scene,delta,pdf)
    print('Summary, delta sweep and all learning curves complete')
if __name__=='__main__': main()
