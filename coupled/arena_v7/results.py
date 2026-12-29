"""Reconcile the real traces before reporting. Run with benchmark_v2/env.sh."""
from pathlib import Path
import argparse,json,hashlib,os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from .llm_client import prompt
BASE=Path(__file__).resolve().parent
METHODS=['fp','park','ewa','mahrl','dron','nfsp','llm']
NAMES={'park':'负载加价','ewa':'经验加权','fp':'虚拟博弈','mahrl':'分层强化学习','dron':'对手建模网络','nfsp':'神经虚拟自博弈','llm':'千问 3.5 小模型','park_raw':'负载加价原精度','mahrl_raw':'分层网络未适配'}
METRICS=['profit','delivery_cost','coverage','gpu_util','peak','planned_overload']
OTHER=['public_margin','public_multi_rate','public_signed_rate','public_bids','awarded','public_n','trades','electricity','fines','ask','no_registration','rejected','public_rev','public_electricity','public_fine','ontime','public_ties','reference_h','jobs','dc_peak','measured_after_pct','avg_bid','tail_bill','no_bid','no_bid_jobs','public_bid_rate','public_bid_rate_if_optional','changed_choice','no_quote_jobs','public_tie_rate']
HEAD={'arm':'方法','window':'窗口','seed':'种子','phase':'实验','dataset':'数据集','target':'轮换中心','dc':'中心','profit':'每中心利润（澳元）','profit_total':'四中心总利润','coverage':'按时卡时覆盖率（%）','delivery_cost':'单位交付成本（澳元/卡时）','gpu_util':'显卡利用率（%）','peak':'系统峰值（兆瓦）','planned_overload':'计划越限率（%）','public_margin':'四中心公共贡献利润','public_multi_rate':'多方竞争率（%）','public_signed_rate':'公共成交率（%）','trades':'本地转包量','public_n':'公共订单','public_bids':'公共有效报价','awarded':'公共签约量','electricity':'电费','fines':'违约罚金','avg_bid':'平均报价','no_registration':'公共无人报名','ask':'总询价次数','rejected':'公共流标','public_rev':'公共合同收入','public_electricity':'公共增量电费','public_fine':'公共罚金','ontime':'按时订单比例（%）','public_ties':'同价抽签次数','jobs':'订单总数','reference_h':'参考卡时','dc_peak':'算力中心峰值（兆瓦）','measured_after_pct':'实测纠偏后越限率（%）','tail_bill':'清尾电费','no_bid':'整周无人报价','no_bid_jobs':'公共无有效报价','public_tie_rate':'公共成交并列（%）','public_bid_rate':'公共参拍率（%）','public_bid_rate_if_optional':'公共可选参拍率（%）','changed_choice':'非强制动作偏离规则比例（%）','no_quote_jobs':'两类无报价询价','mean':'差值均值','std':'样本标准差','lo':'区间下界','hi':'区间上界','metric':'指标','contrast':'对照','n':'配对数','sell_n':'承接量','buy_n':'转包量','gain':'轮换利润差','other_gain':'对手平均利润差','same_winner':'中标方相同','chosen':'入选轮次','episode':'轮次','stage':'决策环节','source':'动作来源','cnt':'次数','optional':'有选择次数','changed':'改变次数','new_price':'变价比例','win':'中标比例','delta':'预计贡献差','total':'观察次数','mode_share':'最常用报价占比','mode_bid':'最常用报价','raw_below':'小于最低价','raw_above':'高于最高价','raw_changed':'映射变价数','bill_diff':'电费变化','actual':'实际时长'}
def read(path):return json.loads(path.read_text())
def pct(n,d):return 100*n/d if d else np.nan
def gather(path):
    meta=read(path/'verified.json')
    m,sites=read(path/'metrics.json')
    assert meta['verified'] and meta['input_reference_match'] and meta['hours']==168 and meta['public_lottery_checked']
    assert all(meta[k]<1e-6 for k in ['max_meter_error_h','max_price_error','max_bill_error','max_power_error_mw','max_profit_error','reward_error'])
    assert m['measured_after_pct']==0 and m['public_n']==m['awarded']+m['rejected']
    assert abs(sum(c['profit'] for c in sites)/4-m['profit'])<1e-7
    assert abs(sum(c['sold']-c['bought']+c['credit_in']-c['credit_out'] for c in sites))<1.e-6
    for f,h in meta['hashes'].items():
        if hashlib.sha256((path/f).read_bytes()).hexdigest()!=h:raise ValueError(str(path/f))
    key={k:m[k] for k in ['window','seed','layout','arm','target','phase']}
    m['dataset']=m['window'].split()[0]
    m['no_bid']=int(m['public_bids']==0)
    m['public_bid_rate']=pct(m['public_bids'],4*m['public_n'])
    m['public_tie_rate']=pct(m['public_ties'],m['awarded'])
    records=lambda table,cols=None: pd.read_parquet(path/(table+'.parquet'),columns=cols)
    audit=dict(**key,**{k:meta[k] for k in ('max_meter_error_h','max_price_error','max_bill_error','max_profit_error','reward_error','verified_arrivals','seconds')},files=len(meta['hashes']))
    actions=[]
    if m['target']==0:
        df=records('quotes')
        pub=df[df.public].copy()
        assert len(pub)==m['public_bids']
        if m['arm']!='park_raw':
            assert pub.unit_price.isin([i/10 for i in range(1,16)]).all()
        m['avg_bid']=pub.unit_price.mean()
        mode=pub.unit_price.value_counts()
        m.update(mode_bid=mode.index[0] if len(mode) else np.nan,mode_share=pct(mode.iloc[0],len(pub)) if len(mode) else np.nan,
                 raw_below=int((pub.raw_price<.10).sum()),raw_above=int((pub.raw_price>1.50).sum()),
                 raw_changed=int((abs(pub.raw_price-pub.unit_price)>1e-9).sum()))
        o=records('orders')
        m['no_quote_jobs']=int((o.ask & (o.valid==0) & (o.time>=0)).sum())
        m['no_bid_jobs']=int((o.route.eq('public') & o.valid.eq(0)).sum())
        led=records('ledger')
        m['tail_bill']=led.loc[(led.time>168)&led.item.eq('electricity'),'amount'].sum()
        if m['arm']=='llm':
            for z in pub.itertuples():
                state=json.loads(z.observation)
                r=json.loads(z.llm_response)
                assert r['prompt_sha256']==hashlib.sha256(prompt('public_price',state,[i/10 for i in range(1,16)]).encode()).hexdigest()
                assert (r['index']+1)/10==z.unit_price and np.argmax(r['logits'])==r['index']
        if m['phase']=='B':
            a=records('operations')
            assert a.train.eq(False).all() and (a['index']>=0).all() and (a['index']<a.n_options).all()
            assert set(a.dc)==set(range(4))
            for i,g in a.groupby('dc'):
                assert abs(g.reward.sum()+g.profit_before.iloc[0]-sites[i]['profit'])<1e-6
            optional=a.n_options.gt(1)
            m['changed_choice']=pct(((a['index']!=a.reference_index)&optional).sum(),optional.sum())
            e=a[a.stage=='public_entry']
            assert len(e)==4*m['public_n']
            m['public_bid_rate_if_optional']=pct((e.action=='bid').sum(),(e.n_options>1).sum())
            for (stage,source),g in a.groupby(['stage','source']):
                actions.append(dict(**key,stage=stage,source=source,cnt=len(g),optional=(g.n_options>1).sum(),
                                   changed=(g['index']!=g.reference_index).sum(),enter=(g.action=='bid').sum()))
            if m['arm']=='llm':
                for z in a[a.source=='llm'].itertuples():
                    text=prompt(z.stage,json.loads(z.observation),json.loads(z.options))
                    assert z.prompt_sha256==hashlib.sha256(text.encode()).hexdigest()
                    assert z.index==np.argmax(json.loads(z.probabilities))
    return m,sites,audit,actions

def pairs(g,cols,group):
    out=[]
    for ks,part in g.groupby(group,sort=True):
        if not isinstance(ks,tuple):ks=(ks,)
        assert len(part)==part.seed.nunique()
        for col in cols:
            x=part[col]
            n=x.notna().sum();mean=x.mean();sd=x.std(ddof=1)
            half=2.7764451051977987*sd/np.sqrt(5) if n==5 else np.nan
            out.append(dict(**dict(zip(group,ks)),metric=col,n=n,mean=mean,std=sd,lo=mean-half,hi=mean+half))
    return pd.DataFrame(out)
def diff(a,b,group,cols,label):
    j=a.merge(b,how='inner',on=group,validate='1:1',suffixes=('','_base'))
    out=j[group].copy()
    for c in cols:out[c]=j[c]-j[c+'_base']
    out['contrast']=label
    return out

def sheet(df):
    df=df.copy()
    if 'arm' in df:df.arm=df.arm.map(NAMES)
    if 'metric' in df:df.metric=df.metric.map(lambda k:HEAD.get(k,k))
    return df.rename(columns=HEAD)
def workbook(tabs,path):
    from openpyxl import load_workbook
    from openpyxl.styles import Font,PatternFill,Alignment
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(path,engine='openpyxl') as writer:
        for tab,df in tabs.items():
            d=sheet(df)
            d.to_excel(writer,sheet_name=tab,index=False,na_rep='—')
            ws=writer.sheets[tab]
            ws.freeze_panes='D2'
            ws.auto_filter.ref=ws.dimensions
            ws.sheet_view.showGridLines=False
            for i,c in enumerate(ws[1],1):
                c.fill=PatternFill('solid',fgColor='16465B')
                c.font=Font(bold=True,color='FFFFFF')
                c.alignment=Alignment(vertical='center')
                ws.column_dimensions[get_column_letter(i)].width=max(16,min(40,len(str(c.value))*2+6,)) if c.value!='方法' else 24
            ws.row_dimensions[1].height=24
            for row in ws.iter_rows(min_row=2):
                for c in row:
                    if c.row%2==0:c.fill=PatternFill('solid',fgColor='EFF5F7')
                    if isinstance(c.value,float):c.number_format='#,##0.0000'
    w=load_workbook(path,read_only=True)
    assert w.sheetnames==list(tabs)
    for name,t in tabs.items():assert w[name].max_row==len(t)+1
    w.close()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    paths=sorted([f.parent for folder in ('A','B','rotation') for f in (BASE/'runs'/folder).glob('*/*/*/*/verified.json')])
    dest=BASE/('preview' if args.preview else 'results')
    dest.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        data=list(pool.map(gather,paths))
    market=pd.DataFrame([s[0] for s in data]);sites=pd.DataFrame([r for s in data for r in s[1]])
    verified=pd.DataFrame([s[2] for s in data]);actions=pd.DataFrame([r for s in data for r in s[3]])
    print('paths',len(paths),'files checked',verified.files.sum())
    k=['window','seed','layout']
    m=market.query('target==0').copy()
    assert m.groupby(k)[['jobs','public_n','budget','reference_h']].nunique().max().max()==1
    assert not market.duplicated(k+['phase','arm','target']).any()
    if not args.preview:
        assert len(m)==320 and len(market)==800
        assert market.groupby(['phase','arm','target']).size().eq(20).all()
        assert m.groupby(['phase','window','arm']).seed.nunique().eq(5).all()
        assert set(m.seed)==set(range(101,106))
    groups=m[m.arm.isin(METHODS)].copy()
    columns=METRICS+OTHER
    main_table=groups.groupby(['phase','window','arm'])[columns].mean().reset_index()
    byseed=groups.groupby(['phase','dataset','arm','seed'])[columns].mean().reset_index()
    macro=byseed.groupby(['phase','dataset','arm'])[columns].mean().reset_index()
    sd=groups.groupby(['phase','window','arm'])[columns].std(ddof=1).reset_index()
    ops=actions.groupby(['window','arm','stage'])[['cnt','optional','changed','enter']].sum().reset_index()
    ops['deviation_pct']=100*ops.changed/ops.optional.replace(0,np.nan)
    cols=METRICS+['public_margin','trades','public_signed_rate','public_multi_rate','electricity','fines']
    pairs_all=[diff(groups.query('phase=="B"'),groups.query('phase=="A"'),k+['arm'],cols,'经营减报价')]
    for a,b in [('park','park_raw'),('mahrl','mahrl_raw')]:
        t=m.query('phase=="A" and arm==@a')
        base=m.query('phase=="A" and arm==@b').assign(arm=a)
        pairs_all.append(diff(t,base,k+['arm'],cols,'统一减原精度' if a=='park' else '再适配减冻结'))
    for phase in ('A','B'):
        for arm in METHODS[1:]:
            pairs_all.append(diff(groups.query('phase==@phase and arm==@arm'),
                groups.query('phase==@phase and arm=="fp"').assign(arm=arm),k+['arm'],cols,phase+' 减虚拟博弈'))
    paired=pd.concat(pairs_all,ignore_index=True)
    ci=pairs(paired,cols,['contrast','window','arm'])
    rotation=sites[sites.target==sites.dc].merge(sites.query('arm=="fp" and phase=="B" and target==0')[k+['dc','profit']],
        on=k+['dc'],how='left',validate='m:1',suffixes=('','_ref'))
    rotation['gain']=rotation.profit-rotation.profit_ref
    tot=market[market.target>0].merge(m.query('phase=="B" and arm=="fp"')[k+['profit_total']],on=k,validate='m:1',suffixes=('','_ref'))
    tot['sum_gain']=tot.profit_total-tot.profit_total_ref
    rotation=rotation.merge(tot[k+['arm','target','sum_gain']],on=k+['arm','target'],validate='1:1')
    rotation['other_gain']=(rotation.sum_gain-rotation.gain)/3
    if not args.preview:
        assert len(rotation)==480 and rotation.groupby(['window','seed','arm']).dc.nunique().eq(4).all()
    rot_seed=rotation.groupby(['window','arm','seed'])[['gain','other_gain','profit','profit_ref','public_margin','gpu_util','sell_n','buy_n']].mean().reset_index()
    rot_ci=pairs(rot_seed,['gain','other_gain'],['window','arm'])
    by_dc=sites[sites.target.eq(0)&sites.arm.isin(METHODS)].groupby(['phase','window','arm','dc'])[['profit','public_margin','gpu_util','electricity','fines','sold','bought','public_n','sell_n','buy_n']].mean().reset_index()
    states=pd.read_parquet(BASE/'single_step.parquet')
    assert states.query('arm=="fp"').changed.sum()==0 and states.query('arm=="fp"').delta.abs().max()<1.e-7
    direct=states.groupby(['window','arm']).agg(total=('dc','size'),changed=('changed','mean'),new_price=('new_price','mean'),
        win=('win','mean'),delta=('delta','mean')).reset_index()
    direct['changed']*=100;direct['new_price']*=100;direct['win']*=100
    examples=states.query('arm=="fp"')
    assert not examples.duplicated(['window','seed','dc','job_id']).any()
    print('same-state paired decisions',len(examples),'auctions',len(examples.drop_duplicates(['window','seed','job_id'])))
    byrole=rotation.groupby(['window','arm','dc'])[['profit','profit_ref','gain','other_gain','public_margin','gpu_util']].mean().reset_index()
    sensitivity=m[m.arm.isin(['park','park_raw','mahrl','mahrl_raw'])&m.phase.eq('A')].groupby(['window','arm'])[cols+['raw_below','raw_above','raw_changed','public_bids']].mean().reset_index()
    train=pd.DataFrame([{k:v for k,v in read(f).items() if k in ('dataset','seed','arm','selected','episodes','validation','seconds')}
            for f in sorted((BASE/'business_fit').glob('*/*/*/trained.json'))])
    tabs={'main':main_table,'overall':macro,'seed_week_mean':byseed,'seed_std':sd,'pairs':paired,'ci':ci,'center_means':by_dc,'rotation':rotation,
        'rot_seed':rot_seed,'rot_ci':rot_ci,'rot_centers':byrole,'direct':direct,'actions':actions,'actions_summary':ops,'audit':verified,'market':market,
        'centers':sites,'controls':sensitivity,'training':train}
    for name,df in tabs.items():df.to_csv(dest/(name+'.csv'),index=False,float_format='%.11g')
    small=['phase','window','arm']+METRICS+['public_margin','public_multi_rate','public_signed_rate','trades']
    book={'分周主表':main_table[small],'等权周均':macro[['phase','dataset','arm']+small[3:]],'各中心':by_dc,'经营动作':ops,
          '轮换利润差':rot_ci,'轮换中心':byrole,'轮换明细':rotation,'同状态换价':direct.rename(columns={'changed':'赢家改变率（%）','win':'中标率（%）','new_price':'变价率（%）'}),
          '精度和微调对照':sensitivity,'经营训练':train,'报价训练':pd.read_csv(BASE/'rl_fit/validation_check.csv'),'配对区间':ci,
          '配对差值':paired,'分种子结果':m,'不同种子标准差':sd,'逐路径核验':verified}
    workbook(book,dest/'V7.xlsx')
    print('saved',dest,flush=True)
if __name__=='__main__':main()
