"""Paper-ready vector figures. Error bars reflect paired simulation seeds."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from experiments.tables import LABEL,SCENARIOS

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#98A4AE','text.color':'#14283B','axes.labelcolor':'#14283B','axes.titleweight':'bold',
    'axes.titlelocation':'left','xtick.color':'#394E65','ytick.color':'#394E65','pdf.fonttype':42})
colors=['#11786F','#DA7326','#5554A0','#3D8AC3','#AA4465']
df=pd.read_csv('tables/all_metrics.csv',dtype={'policy':str})
delta=pd.read_csv('tables/paired_differences.csv',dtype={'opponents':str})
names=list(LABEL)[:4]

def finish(fig,file,title,foot):
    fig.suptitle(title,x=.064,y=.98,ha='left',weight='bold',size=14)
    fig.text(.064,.012,foot,ha='left',size=8,color='#4F6073')
    fig.tight_layout(rect=(0,.06,1,.94),w_pad=1.8,h_pad=1.8)
    fig.savefig('figures/'+file+'.pdf',bbox_inches='tight')
    fig.savefig('figures/'+file+'.png',dpi=190,bbox_inches='tight')
    plt.close(fig)

def panel(ax,name):
    ax.set_title(LABEL[name],fontsize=10,pad=9)
    ax.grid(axis='y',color='#DCE4EA',lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0)
    ax.yaxis.set_major_locator(MaxNLocator(5))

fig,axes=plt.subplots(2,2,figsize=(9.4,5.3))
for ax,name in zip(axes.flat,names):
    panel(ax,name)
    block=df.query('trace==@name and case=="medium" and scope=="DC0"')
    x=np.arange(5)
    d=block[block.metric=='Benefits'].set_index('policy').loc[list(SCENARIOS)]
    ax.bar(x,d['mean']/1000,.62,color=colors,yerr=(d.hi95-d['mean'])/1000,
           error_kw={'elinewidth':1,'capsize':3,'ecolor':'#14283B'})
    ax.axhline(0,c='#52677A',lw=.8)
    ax.set_xticks(x,['Coop','25%','50%','75%','100%'])
    ax.set_ylabel('DC0 benefits (thousands)')
finish(fig,'benefits','DC0 benefits across market scenarios','Medium pressure  /  95% t intervals over 12 seeds. Cooperative payments use the market price. Percentages indicate aggressive centers.')

fig,axes=plt.subplots(2,2,figsize=(9.4,5.5))
for ax,name in zip(axes.flat,names):
    panel(ax,name)
    x=np.arange(4)
    for j,case in enumerate(['low','medium','high']):
        d=delta.query('trace==@name and case==@case and scope=="DC0" and metric=="Benefits"').sort_values('opponents')
        ax.errorbar(x+.05*(j-1),d['mean']/1000,yerr=(d.hi95-d['mean'])/1000,marker='o',lw=1.6,
                    markersize=4,capsize=2,color=colors[j],label=case.capitalize())
    ax.axhline(0,c='#52677A',lw=.8)
    ax.set_xticks(x); ax.set_ylabel('Benefit difference (thousands)')
    ax.set_xlabel('Aggressive rivals')
axes[0,0].legend(frameon=False,ncol=3,loc='upper right',fontsize=8)
finish(fig,'pressure','Switching DC0 from non-aggressive to aggressive','Reverse Vickrey throughout  /  Paired 95% t intervals. Rival order is DC1, DC2, DC3. Capacity doubles at low pressure and halves at high pressure.')

fig,axes=plt.subplots(2,2,figsize=(9.4,5.3))
for ax,name in zip(axes.flat,names):
    panel(ax,name)
    sys=df.query('trace==@name and case=="medium" and scope=="system"')
    x=np.arange(5)
    for j,(label,metric) in enumerate([('On time / won','Before Due'),('Won / submitted','Tasks'),('On time / submitted','On time submitted')]):
        d=sys[sys.metric==metric].set_index('policy').loc[list(SCENARIOS)]
        ax.errorbar(x,d['mean'],yerr=d.hi95-d['mean'],marker=['o','s','^'][j],lw=1.6,capsize=2,
                    color=colors[j],label=label,markersize=4)
    ax.set_ylim(33,100)
    ax.set_xticks(x,['Coop','25%','50%','75%','100%'])
    ax.set_ylabel('System rate (%)')
axes[0,0].legend(frameon=False,ncol=3,loc='center',fontsize=7,handlelength=1)
finish(fig,'quality','Market coverage and on-time delivery','Medium pressure  /  Batch tasks only. Denominators distinguish service quality for accepted orders from coverage of all submissions.')
