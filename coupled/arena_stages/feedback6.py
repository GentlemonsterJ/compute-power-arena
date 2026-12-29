"""Offline V6 price feedback diagnostics. The online simulator never imports this module."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from dataclasses import asdict
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

from environment import Arena, Platform
from evolve import taskpath
from grid6 import make_power
from planning import broadcast, options, EPS
from scenarios import scenario, PROTO, ROOT

DEST = ROOT/'V6'/'feedback'
PAIRS = {'V6_B':'V6_A','V6_C':'V6_Coff','V6_D':'V6_Doff'}
THRESHOLDS = PROTO['thresholds']
KEYS = ['tag','dataset','offset','seed']


def differs(a,b,tol=EPS):
    if a is None or pd.isna(a):
        return not (b is None or pd.isna(b))
    return b is None or pd.isna(b) or abs(a-b)>tol


def comparison(a,b):
    # The public auction has a single invocation per job in these arms.
    call = 'request' in a and 'request' in b
    bids = lambda row:{q['bidder']:q for q in row.get('bids',())}
    aa,bb = bids(a),bids(b)
    common = set(aa)&set(bb)
    return dict(ask_change=int(('request' in a)!=('request' in b)),
            outsourcing_change=int((a['executor']==a['owner'])!=(b['executor']==b['owner'])),
            executor_change=int(a['executor']!=b['executor']),
            both_traded=int(a['executor']!=a['owner'] and b['executor']!=b['owner']),
            seller_change=int(a['executor']!=a['owner'] and b['executor']!=b['owner'] and a['executor']!=b['executor']),
            planned_change=int(differs(a['planned'],b['planned'])),
            paired_call=int(call), registration_change=len(set(a['participants'])^set(b['participants'])) if call else 0,
            common_bids=len(common), price_change=sum(differs(aa[k]['price'],bb[k]['price']) for k in common),
            bid_time_change=sum(differs(aa[k]['start'],bb[k]['start']) for k in common))


def clone_agent(player,grid):
    # Only the fixed adaptive policy is eligible. Its decision scratch is isolated.
    assert player.kind=='adaptive'
    z=copy(player)
    z.grid=grid
    z.events={}
    z.weights=player.weights.copy()
    z.rng=deepcopy(player.rng)
    return z


class Probe(Arena):
    """Re-execute the original ON path after the two arms have settled.
    A shadow OFF branch uses identical views but never commits a decision.
    """
    def __init__(self,s,off_cfg):
        super().__init__(s,rules=s.rules,detail=False)
        self.capture6=False
        self.shadow_grid=make_power(off_cfg,s)
        self.owners=[]
        self.bidders=[]

    def arrive(self,j):
        if j.arrival<self.s.w:
            return super().arrive(j)
        assert j.id not in self.orders and self.c.get('retry_max',1)==1
        # view() expires old entries in the recent-arrival deque. Copy that
        # container before probing so even this lazy cleanup cannot propagate.
        ghost=copy(self)
        ghost.recent=[deque(q) for q in self.recent]
        i=j.owner
        v=ghost.view(i)
        off_owner=clone_agent(self.players[i],self.shadow_grid)
        old,ask_old,dold=off_owner.outsource(v,j)
        _,ask_on,_=self.players[i].outsource(v,j)  # pure on the owner's observation
        shadow=dict(id=j.id,owner=i,executor=i,planned=dold['reservation'])
        fixed={}
        if ask_old or ask_on:
            views={k:ghost.view(k) for k in range(4) if k!=i}
            off=[clone_agent(a,self.shadow_grid) for a in self.players]
            if ask_old:
                q=Platform(self.c,self.seed)
                q.rng_key=j.id
                r,names,bids,_=q.solicit(j,views,off)
                winner=q.award(j,bids,dold['fallback'],off[i])
                shadow.update(request=r,participants=names,bids=[asdict(b) for b in bids])
                if winner:shadow.update(executor=winner.bidder,planned=winner.start)
            if ask_on:
                # Freeze the actual registered set AND the original menu. The
                # only changed argument inside beliefs.optimize is the grid.
                r=broadcast(j)
                opts={k:self.players[k].participation(w,r) for k,w in views.items()}
                names=tuple(k for k,o in opts.items() if o)
                for k in names:
                    _,detail=off[k].bid(views[k],r,names,opts[k])
                    fixed[k]=detail
        super().arrive(j)
        on=self.rounds[-1]
        assert on['id']==j.id and ('request' in on)==ask_on
        assert tuple(fixed)==tuple(on.get('participants',()))
        switch=differs(on['reservation'],dold['reservation'])
        regret=0.
        if switch:
            assert on['reservation'] is not None and old is not None
            values={o.start:o.cost for o in options(v,j,self.c,self.power)}
            regret=values[old.start]-values[on['reservation']]
            assert regret>=-1.1e-10
        gain=0.
        if ask_old!=ask_on:
            gain=(1 if ask_on else -1)*(on['fallback']-on['ask_expected'])
            assert gain>=-1e-10
        m=comparison(on,shadow)
        self.owners.append(dict(job_id=j.id,dc=i+1,t_h=self.now-self.s.w,
            on_local_h=on['reservation'],off_local_h=dold['reservation'],
            has_local=int(old is not None),local_changed=int(switch),local_gain=regret,
            on_ask=int(ask_on),off_ask=int(ask_old),ask_gain=gain,
            on_executor=on['executor']+1,off_executor=shadow['executor']+1,
            on_planned=on['planned'],off_planned=shadow['planned'],**m))
        for k,counter in fixed.items():
            a=on['decisions'][k]
            ai,bi=a['index'],counter['index']
            menu,alt=a['candidates'],counter['candidates']
            assert [(q['price'],q['start']) for q in menu]==[(q['price'],q['start']) for q in alt]
            first,second=menu[ai],menu[bi]
            gap=first['gain']-second['gain']
            assert gap>=-1.1e-10
            self.bidders.append(dict(job_id=j.id,dc=k+1, t_h=self.now-self.s.w,
                menu_size=len(menu),on_price=first['price'],off_price=second['price'],
                on_start=first['start'],off_start=second['start'],chosen_value=first['gain'],
                alternative_value=second['gain'],bid_gain=gap,bid_changed=int(ai!=bi),
                common=int(ai!=0 and bi!=0),price_changed=int(ai!=0 and bi!=0 and differs(first['price'],second['price'])),
                time_changed=int(ai!=0 and bi!=0 and differs(first['start'],second['start'])),
                pass_changed=int((ai==0)!=(bi==0))))


def rows(path,w):
    with gzip.open(path/'rounds.jsonl.gz','rt') as f:
        a=[r for line in f if (r:=json.loads(line))['time']>=w]
    m={str(r['id']):r for r in a}
    assert len(m)==len(a)
    return m


def percent(num,den): return 100*num/den if den else np.nan


def measures(df,wt):
    get=lambda key:np.sum(df[key]*wt)
    return dict(ask=percent(get('ask_change'),wt.sum()),outsourcing=percent(get('outsourcing_change'),wt.sum()),
                executor=percent(get('executor_change'),wt.sum()),winner=percent(get('seller_change'),get('both_traded')),
                planned=percent(get('planned_change'),wt.sum()),
                registration=percent(get('registration_change'),get('paired_call')*3),
                bid_price=percent(get('price_change'),get('common_bids')),
                bid_time=percent(get('bid_time_change'),get('common_bids')))


def relabel(x,token):return {token+k:v for k,v in x.items()}


class Impulse(Arena):
    """An isolated OFF signal at a single arrival. Metering stays ON throughout."""
    def __init__(self,s,off_cfg,job_id):
        self.shock=job_id
        super().__init__(s,rules=s.rules,detail=False)
        self.shadow_grid=make_power(off_cfg,s)
        self.capture6=False

    def arrive(self,j):
        if j.id==self.shock:
            for a in self.players:a.grid=self.shadow_grid
        try:
            super().arrive(j)
        finally:
            for a in self.players:a.grid=self.power

    def replan(self,reason,event_id=None):
        # All post-auction local scheduling uses the original ON signal.
        for a in self.players:a.grid=self.power
        super().replan(reason,event_id)


def one_shot(s,off_cfg,p,observed,meter,direct):
    from score import window_profit
    # First observed auction/assignment/plan switch, irrespective of P&L.
    mask=(direct.ask_change+direct.planned_change+direct.executor_change+
          direct.price_change+direct.bid_time_change+direct.registration_change)>0
    if not mask.any():
        return dict(has_impulse=0)
    i=np.flatnonzero(mask)[0]
    old=direct.iloc[i]
    a=Impulse(s,off_cfg,old.job_id)
    _,_,orders,g=a.run()
    t=next(idx for idx,r in enumerate(a.rounds) if r['id']==a.shock)
    assert all(r==q for r,q in zip(p.rounds[:t],a.rounds[:t]))
    target=a.rounds[t]
    assert target['executor']+1==old.off_executor
    assert not differs(target['planned'], old.off_planned)
    assert int('request' in target)==old.off_ask
    assert list(observed.job_id)==list(orders.job_id)
    tm=int(target['time'])
    np.testing.assert_allclose(meter['price'][:tm],g['price'][:tm])
    np.testing.assert_allclose(meter['mw'][:tm],g['mw'][:tm])
    a0=observed[observed.arrival>=s.w].reset_index(drop=True)
    b0=orders[orders.arrival>=s.w].reset_index(drop=True)
    zi=window_profit(observed,meter,s)-window_profit(orders,g,s)
    changes=np.array([differs(f,h) for f,h in zip(a0.start,b0.start)])
    rest=np.arange(len(a0))>i
    delta=dict(has_impulse=1,shock_id=a.shock,shock_order_no=i+1,shock_dc=old.dc,
            shock_h=old.t_h,estimate_local=old.local_gain,estimate_ask=old.ask_gain,
            changed_shock_start=int(changes[i]),subsequent_n=rest.sum(),
            subsequent_start_changes=int(changes[rest].sum()),
            earlier_order_start_changes=int(changes[:i].sum()),
            subsequent_executor_changes=int((a0.executor[rest]!=b0.executor[rest]).sum()),
            shock_holder_delta_AUD=zi[old.dc-1],avg_delta_AUD=np.mean(zi),
            **{f'DC{k+1}_delta_AUD':v for k,v in enumerate(zi)})
    return delta


def process(args):
    tag,ds,offset,seed=args
    paths=[taskpath(a,ds,offset,seed) for a in [tag,PAIRS[tag]]]
    a,b=[json.loads((p/'ok.json').read_text()) for p in paths]
    for k in ['w','end','T','contract_hash','order_hash','owner_hash','cap','idle','beta','params']:
        assert a[k]==b[k],(k,a[k],b[k])
    s=scenario(a['cfg'],ds,offset,seed)
    p=Probe(s,b['cfg'])
    _,_,observed,meter=p.run()
    on,off=[pd.read_parquet(q/'jobs.parquet') for q in paths]
    idpre=[m for m in on.columns if m in observed.columns]
    pd.testing.assert_frame_equal(on[idpre],observed[idpre],check_exact=False,rtol=1e-10,atol=1e-10)
    sl=slice(s.w,s.end)
    with np.load(paths[0]/'grid.npz') as ga, np.load(paths[1]/'grid.npz') as gb:
        np.testing.assert_allclose(ga['price'],meter['price'],atol=1e-9)
        pa,pb=ga['price'][sl],gb['price'][sl]
        load_on,load_off=ga['mw'][sl],gb['mw'][sl]
        dp=pa-pb
        de=load_on*pa-load_off*pb
        # Keep actual OFF physical schedules and re-clear the ON network.
        as_if=p.power.prices(load_off,ga['demand'][sl],ga['rrp'][sl])
        direct_bill=((as_if-pb)*load_off).sum(0)
        deltas=pd.DataFrame(dict(dc=np.arange(1,5),price_mae=abs(dp).mean(0),peak_abs_price_gap=abs(dp).max(0),
            physical_bill_delta=de.sum(0),fixed_schedule_rebilling=direct_bill,
            changed_schedule_remainder=de.sum(0)-direct_bill))
    from score import accounts, balance, occupation
    offjobs=off[off.arrival>=s.w]
    onjobs=on[on.arrival>=s.w]
    with np.load(paths[0]/'grid.npz') as ga, np.load(paths[1]/'grid.npz') as gb:
        zon=accounts(onjobs,ga,s)
        zoff=accounts(offjobs,gb,s)
    deltas['profit_delta']=balance(zon)-balance(zoff)
    deltas['electricity_delta']=zon.electricity-zoff.electricity
    off_usage=s.idle+s.beta*occupation(offjobs,s.w,s.end)
    deltas['profit_price_only_delta']=((pb-as_if)*off_usage).sum(0)
    deltas['profit_response_residual']=deltas.profit_delta-deltas.profit_price_only_delta
    ex=[q/'centers.csv' for q in paths]
    if all(q.exists() for q in ex):
        cs=[pd.read_csv(q).sort_values('dc') for q in ex]
        for field in ('profit','electricity'):
            np.testing.assert_allclose(deltas[field+'_delta'],cs[0][field].to_numpy()-cs[1][field].to_numpy(),atol=1e-7)
    on=on[on.arrival>=s.w].set_index('job_id')
    off=off[off.arrival>=s.w].set_index('job_id')
    assert list(on.index)==list(off.index)
    trace,base=[rows(q,s.w) for q in paths]
    direct=pd.DataFrame(p.owners)
    full=pd.DataFrame([dict(job_id=str(j),started_on=on.at[j,'start'],started_off=off.at[j,'start'],
         start_change=int(differs(on.at[j,'start'],off.at[j,'start'])),**comparison(trace[str(j)],base[str(j)])) for j in on.index])
    w=on.actual.to_numpy()*on.gpu.to_numpy()
    assert list(direct.job_id)==list(full.job_id)
    bids=pd.DataFrame(p.bidders)
    if len(bids):bids['reference_h']=bids.job_id.map(dict(zip(direct.job_id,w)))
    summary=dict(n=len(on),registered=len(bids),common_bids_direct=direct.common_bids.sum(),
                 common_bids_full=full.common_bids.sum(),asked_both_direct=direct.paired_call.sum(),
                 asked_both_full=full.paired_call.sum(),mean_abs_price=abs(dp).mean(),
                 max_abs_price=abs(dp).max(),bill_change=de.sum(),scale=p.power.scale)
    for token,weights in [('',np.ones(len(w))),('gpu_',w)]:
        summary.update(relabel(measures(direct,weights),token+'direct_'))
        summary.update(relabel(measures(full,weights),token+'full_'))
        no_direct=((direct.planned_change==0)&(direct.executor_change==0)&(direct.ask_change==0)).to_numpy()
        summary[token+'start_changed']=percent(np.sum(full.start_change*weights),weights.sum())
        summary[token+'start_change_without_initial_switch']=percent(np.sum(no_direct*full.start_change*weights),weights.sum())
        if len(bids):
            bw=bids.reference_h if token else np.ones(len(bids))
            for key in ('price_changed','pass_changed','time_changed','bid_changed'):
                den=(bw*bids.common).sum() if key in ('price_changed','time_changed') else bw.sum()
                summary[token+'fixed_menu_'+key]=percent((bids[key]*bw).sum(),den)
    report=direct.merge(full,on='job_id',suffixes=('_direct','_full'),validate='one_to_one')
    report['reference_h']=w
    shock=one_shot(s,b['cfg'],p,observed,meter,direct)
    for df in [report,bids,deltas]:
        for k,v in zip(KEYS,args):df[k]=v
    return dict(**dict(zip(KEYS,args)),**summary),report,bids,deltas,dict(**dict(zip(KEYS,args)),**shock)


def threshold_tables(owners,bids):
    vals=[]
    for frame,kind,changed,field in [(owners,'local_slot','local_changed','local_gain'),
              (owners,'ask','ask_change_direct','ask_gain'),(bids,'bid','bid_changed','bid_gain')]:
        if frame.empty:continue
        for keys,df in frame.groupby(KEYS):
            mask=df[changed].astype(bool)
            if kind=='local_slot':
                df=df[df.has_local==1]
                mask=mask.loc[df.index]
            gain=df[field].to_numpy()
            for cut in THRESHOLDS:
                m=(gain>cut)&mask.to_numpy()
                vals.append(dict(**dict(zip(KEYS,keys)),decision=kind,threshold_AUD=cut,
                            opportunities=len(df),changed=mask.sum(),above=m.sum(),
                            above_pct=percent(m.sum(),len(df)),
                            above_gpu_pct=percent(df.reference_h[m].sum(),df.reference_h.sum()),
                            median_change_AUD=df.loc[mask,field].median(),
                            p95_change_AUD=df.loc[mask,field].quantile(.95),
                            max_change_AUD=df.loc[mask,field].max()))
    return pd.DataFrame(vals)


def write_report():
    a=pd.read_csv(DEST/'pairs.csv')
    c=pd.read_csv(DEST/'centers.csv')
    x=pd.read_csv(DEST/'threshold_summary.csv')
    shocks=pd.read_csv(DEST/'impulses.csv')
    by=['tag','dataset','offset','dc']
    paired=[]
    for key,g in c.groupby(by):
        for metric in ('profit_delta','electricity_delta','profit_price_only_delta','profit_response_residual','price_mae'):
            z=g[metric]
            sd=z.std(ddof=1)
            err=2.7764451051977987*sd/np.sqrt(len(z)) if len(z)==5 else np.nan
            paired.append(dict(**dict(zip(by,key)),metric=metric,n=len(z),mean=z.mean(),sd=sd,low=z.mean()-err,high=z.mean()+err))
    pd.DataFrame(paired).to_csv(DEST/'center_delta_ci.csv',index=False)
    lines=['# V6 电价反馈的即时决策与后续传导','','## 逐单对照','','每个窗口、每个种子先做一对完整市场运行。B 对 A 为原网，C 对 Coff 为同步复制 32 份，D 对 Doff 为共享馈线。每对只更换结算与预测使用的电价，物理网络相同。正式结果使用 48 小时接单和 72 小时清尾，金额按每个代表副本的 AUD 表示。', '',
        '按每笔订单在反馈开启轨迹上的决策前状态，给中心各自的过滤视图，冻结队列、已公开记录、权重和抽签键。离线在关闭反馈条件下再走一次持有人本地选择、询价、报名、密封报价与成交。真实轨迹与已归档逐单记录和电价序列复核一致。该单步干预不覆盖订单分配后的重排。全程比较允许已发生的排程、历史与履约状态继续影响后续决策。','',
        '下表均为百分比。直接列是单步干预，全程列是独立完整轨迹。询价与开工分母为全部测试订单，报名分母为两臂都发起询价的订单数乘 3，报价分母为两臂均出价的订单与卖方组合数。仅一臂开工也计入实际开工变化。末列为单步干预时询价、执行方和初排均相同，但全程实际开工改变的订单占全部订单的比例。它可能包括以后时段的直接重排与队列传导，不能单独推断因果份额。按种子先求比例再等权平均，分母为零的种子记 NA，不纳入均值。','',
        '|组别与时窗|直接询价|全程询价|直接报名|全程报名|直接报价|全程报价|直接初排|全程开工|直接无变而开工改变|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    fmt=lambda v: 'NA' if pd.isna(v) else f'{v:.3f}'
    for (tag,ds,o),g in a.groupby(KEYS[:3]):
        values=g[['direct_ask','full_ask','direct_registration','full_registration','direct_bid_price','full_bid_price','direct_planned','start_changed','start_change_without_initial_switch']].mean()
        lines.append(f'|{tag[-1]} {ds[0].upper()} {o}|'+ '|'.join(map(fmt,values))+'|')
    lines+=['','## 最优行动的经济差值','',
            '仅比较动作变化不排除近似平局。对每个反馈开启时登记的卖方，额外固定报名名单、候选开工与报价集合，比较两种价格下动作选择。以开反馈的预测收益重估关反馈选出的动作，取差额。放弃是合法候选。与上表直接报价的分母不同。对有本地时隙的订单，在同一可行时隙集合内重算两种选时对应的增量成本差。若询价与不询价之间切换，再取开启反馈条件下两者预期成本差。各动作差值按每次机会计，不能加总为实际利润改善。','',
            '以下合并两个窗口的全部种子，描述重复决策机会次数。阈值单位 AUD，严格大于，详见 [阈值分布](feedback/thresholds.csv)。','',
            '|组别|动作|决策机会|切换|>0|>0.000001|>0.001|>0.01|>0.1|>1|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (tag,ds,k),v in x.groupby(['tag','dataset','decision']):
        v=v.sort_values('threshold_AUD')
        assert v.threshold_AUD.tolist()==[0.,1e-6,.001,.01,.1,1.], 'update threshold headings for new configuration'
        word={'bid':'报价与开工','local_slot':'本地时隙','ask':'询价'}[k]
        lines.append(f'|{tag[-1]} {ds[0].upper()}|{word}|{v.opportunities.iloc[0]}|{v.changed.iloc[0]}|'+'|'.join(map(str,v.above))+'|')
    lines+=['','## 只关一轮的回放','','按时间取每条轨迹上第一笔单步询价、初排、执行方、报名或共同报价发生变化的订单，仅该单的事前决策和拍卖使用关闭反馈的预测。成交后的排程、实际清算和所有后续订单立即恢复原反馈。若没有符合条件的订单则不做干预。检查同一前缀、相同已结算电费和当轮动作一致性。利润差取全开减仅关一轮。此例包含后续队列、履约与历史反馈全部传导，不能把它视作任意订单的一般平均效应。','',
            '|组别|可干预轨迹 / 全部|平均后续开工改变单数|平均后续执行地改变单数|持有人平均利润差 AUD|','|---|---:|---:|---:|---:|']
    for (tag,ds),g in shocks.groupby(['tag','dataset']):
        v=g[g.has_impulse==1]
        cols=('subsequent_start_changes','subsequent_executor_changes','shock_holder_delta_AUD')
        lines.append(f'|{tag[-1]} {ds[0].upper()}|{len(v)} / {len(g)}|'+'|'.join(fmt(v[k].mean()) if len(v) else 'NA' for k in cols)+'|')
    lines+=['','## 经营账本的配对差','',
            '先用关反馈轨迹的逐时实际负荷，在同一电网重算开反馈的价格，计算保持原执行轨迹不变时的纯电价效应。完整窗口利润差减去该金额的余额包含排程、交易、罚金、历史反应与价格的交互，不能单独解释为排队成本。经营电费按签约测试队列归集，物理账单另含预热作业的延续占用。','',
            '|组别|节点价差绝对均值 AUD/MWh|每中心电费差|每中心利润差|单纯改价的利润差|行为与交互的余额|','|---|---:|---:|---:|---:|---:|']
    for (tag,ds),v in c.groupby(['tag','dataset']):
        cols=['price_mae','electricity_delta','profit_delta','profit_price_only_delta','profit_response_residual']
        lines.append(f'|{tag[-1]} {ds[0].upper()}|'+'|'.join(f'{q:.6f}' for q in v[cols].mean())+'|')
    lines+=['','所有变化使用 10⁻⁹ 容差比较数值。直接计价与全程合并结果见 [逐种子表](feedback/pairs.csv)，gpu_ 前缀表示以对应订单的完整参考卡时加权。executor 为执行方变化占全部订单，winner 只使用两臂均成交的订单。原始逐单和报价集合见 feedback/orders.parquet、feedback/menus.parquet。不同中心电费与利润的配对差见 [各中心](feedback/centers.csv) 和 [每窗口五对差的 t 区间](feedback/center_delta_ci.csv)。所有金额为代表副本口径。K 与 A 表示 Kestrel 和 Alibaba。','',
            '复核时先完成 V6 模拟，再从 arena_stages 执行 python feedback6.py。']
    (DEST.parent/'feedback.md').write_text('\n'.join(lines)+'\n')


def combined():
    paths=sorted(DEST.glob('*.csv'))
    with pd.ExcelWriter(DEST/'feedback.xlsx',engine='openpyxl') as f:
        for path in paths:
            pd.read_csv(path).to_excel(f,index=False,sheet_name=path.stem)


def records(groups):
    summary,owners,bids,deltas,shocks=zip(*groups)
    pd.DataFrame(shocks).to_csv(DEST/"impulses.csv",index=False)
    a=pd.DataFrame(summary)
    for name,frames in [('orders',owners),('menus',bids),('centers',deltas)]:
        df=pd.concat(frames,ignore_index=True)
        if name=='centers':
            df.to_csv(DEST/'centers.csv',index=False)
        df.to_parquet(DEST/(name+'.parquet'),index=False)
    a.to_csv(DEST/'pairs.csv',index=False)
    by=['tag','dataset','offset']
    means=a.groupby(by).mean(numeric_only=True).drop(columns='seed')
    means.reset_index().to_csv(DEST/'means.csv',index=False)
    a.groupby(by).std(numeric_only=True).drop(columns='seed').reset_index().to_csv(DEST/'std.csv',index=False)
    cut=threshold_tables(pd.concat(owners,ignore_index=True),pd.concat(bids,ignore_index=True))
    cut.to_csv(DEST/'thresholds.csv',index=False)
    agg=cut.groupby(['tag','dataset','decision','threshold_AUD'])[['opportunities','changed','above']].sum().reset_index()
    agg['above_pct']=100*agg.above/agg.opportunities
    agg.to_csv(DEST/'threshold_summary.csv',index=False)
    write_report()
    combined()
    print(means[['direct_bid_price','full_bid_price','direct_ask','full_ask','direct_planned','start_changed',
                 'start_change_without_initial_switch','fixed_menu_bid_changed','mean_abs_price']].round(4).to_string())


def run():
    if "report" in sys.argv:
        write_report()
        combined()
        return
    args=[(tag,ds,o,seed) for tag in PAIRS for ds,seq in PROTO['offsets'].items() for o in seq for seed in PROTO['seeds']]
    DEST.mkdir(exist_ok=True)
    if 'smoke' in sys.argv:
        print(process(args[0])[0])
        return
    with ProcessPoolExecutor(int(os.environ.get('FEEDBACK_WORKERS',12))) as pool:
        groups=[]
        for t,g in zip(args,pool.map(process,args)):
            print('passed',*t,flush=True)
            groups.append(g)
    records(groups)


if __name__=='__main__':run()
