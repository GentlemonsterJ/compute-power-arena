"""V6 unit, network and physical-dimension audit (read-only to market runs)."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from pypower.case30 import case30

from grid6 import make_power, CFG
from stream import load, INPUT, MODEL

HERE = Path(__file__).resolve().parent
DEST = HERE/'V6'


def profiles():
    d = case30()
    p = make_power({'grid':'original'},None)
    g = p.grid
    pd.DataFrame(dict(
        generator_bus=g.gb+1, min_MW=d['gen'][:,9], max_MW=g.cap,
        quadratic_AUD_per_MW2h=g.cost[:,0], linear_AUD_per_MWh=g.cost[:,1],
        marginal_at_max_AUD_per_MWh=2*g.cost[:,0]*g.cap+g.cost[:,1],
    )).to_csv(DEST/'generators.csv',index=False)
    pd.DataFrame(dict(
        upstream_bus=np.arange(1,31), background_share=g.dist,
        old_load_MW=d['bus'][:,2], dc=[next((i+1 for i,v in enumerate(g.b) if b==v),None) for b in range(30)]
    )).to_csv(DEST/'nodes.csv',index=False)
    f = make_power({'grid':'feeder'},load('kestrel',hours=1))
    branch=pd.DataFrame(dict(
        id=np.arange(1,42), origin=g.edges[:,0], target=g.edges[:,1],
        x_pu=d['branch'][:,3], rateA_MW=g.limits, feeder_origin=f.edges[:41,0], feeder_target=f.edges[:41,1]))
    branch.to_csv(DEST/'lines.csv',index=False)
    tests=[]
    sites=[]
    cutoffs=[]
    ts=pd.read_csv(INPUT/'aemo.csv')
    dem=ts.TOTALDEMAND.to_numpy()
    rrp=ts.RRP.to_numpy()
    for dataset in ['kestrel','alibaba']:
        s=load(dataset,hours=1)
        for i in range(4):
            j=MODEL[dataset]
            assigned_idle=s.cap[i]*(j['idle_gpu_kW']+MODEL['it_per_card_kW'])*s.meta['pue'][i]/1e3
            dgpu=(MODEL['active_tdp']*j['tdp_kW']-j['idle_gpu_kW'])*s.meta['pue'][i]/1e3
            assert np.isclose(s.idle[i],assigned_idle) and np.isclose(s.beta[i],dgpu)
            sites.append(dict(dataset=dataset,dc=i+1,bus=g.b[i]+1,cards=s.cap[i],pue=s.meta['pue'][i],
                  it_W_per_card=1000*MODEL['it_per_card_kW'],gpu_idle_W=1000*j['idle_gpu_kW'],
                  gpu_active_W=1000*j['tdp_kW']*MODEL['active_tdp'],
                  idle_kW=s.idle[i]*1e3,half_kW=(s.idle[i]+s.beta[i]*s.cap[i]*.5)*1e3,full_kW=(s.idle[i]+s.beta[i]*s.cap[i])*1e3))
        for mode,pressure in [('original','none'),('scaled','none')]+[('feeder',k) for k in CFG['headroom']]:
            q=make_power({'grid':mode,'pressure':pressure},s)
            x=np.broadcast_to(s.idle+s.beta*s.cap,(len(ts),4))
            z=q.clear(x,dem,rrp)
            capcheck=abs(z['flow'])/q.limits
            e_balance=abs(z['gen'].sum(1)-z['load'].sum(1)).max()
            e_fast=abs(z['price']-q.prices(x,dem,rrp)).max()
            e_angle=abs(z['angle']@q.by_angle.T-z['flow']).max()
            e_base=abs(z['base'].sum(1)-dem*q.factor).max()
            assert max(e_balance,e_fast,e_angle,e_base)<1e-7 and capcheck.max()<=1+1e-6
            tests.append(dict(dataset=dataset,grid=mode,pressure=pressure,
                        market_run=False,hours=len(ts),engineering_test='always_full',
                        peak_loading_pct=100*capcheck.max(),balance_abs_max_MW=e_balance,
                        forecast_vs_dispatch_max_AUD_MWh=e_fast,angle_error_max_MW=e_angle,
                        background_error_max_MW=e_base))
            if mode=='feeder':
                cutoffs.append(dict(dataset=dataset,pressure=pressure,busy_fraction=CFG['headroom'][pressure],
                    limit_MW=q.limit, available_if_8GW_MW=q.limit-q.bg_factor*8000,
                    min_available_MW=q.limit-q.bg_factor*max(dem),max_available_MW=q.limit-q.bg_factor*min(dem),
                    peak_cap_MW=q.peak_cap,peak_cost=q.peak_price,emergency_cost=q.emergency_price,spur_cap_MW=q.spur_limit))
    for file,data in [('v1_site_power',sites),('physics_check',tests),('v1_feeder_calibration',cutoffs)]:
        pd.DataFrame(data).to_csv(DEST/(file+'.csv'),index=False)
    print(pd.DataFrame(sites).round(6).to_string(index=False))
    print(pd.DataFrame(cutoffs).round(6).to_string(index=False))
    print('Worst case over full synthetic stress',pd.DataFrame(tests).max(numeric_only=True).to_dict())


def measured_tables(rows,pressure):
    if not rows or not pressure:return
    f=DEST/'physics.md'
    mark='## V6 实测结果'
    power=pd.DataFrame(rows)
    v6d=power.query('tag=="V6_D"')
    lines=[f.read_text().split(mark)[0].rstrip(),'',mark,'',
        '下表使用正式共享馈线 D 组，两个窗口、五个种子等权平均。平均功率包含测试及 72 小时清尾。各站点额定状态继承 V5 组合异质组。','','|数据与中心|卡数|空载 kW|平均 kW|满载 kW|','|---|---:|---:|---:|---:|']
    for (ds,dc),v in v6d.groupby(['dataset','dc']):
        lines.append(f'|{ds} DC{dc}|{v.cards.iloc[0]}|{v.idle_MW.mean()*1e3:.4f}|{v.mean_MW.mean()*1e3:.4f}|{v.full_MW.mean()*1e3:.4f}|')
    lines+=['','按默认 γ 和四档剩余容量比较，并在紧张容量下单独变更常规负荷。下表绑定率只考察共享主干，不与全部 46 条线路的平均拥塞率混用。档位依据设备物理规模设定，未使用当期交易或利润数据。','',
        '|数据|组|主干额定 MW|上游剩余容量均值 MW|主干绑定率 %|本地调峰 MWh|应急 MWh|',
        '|---|---|---:|---:|---:|---:|---:|']
    feeders=pd.DataFrame(pressure)
    for ds,v in feeders.groupby('dataset'):
        for case in ['Loose','Mid','D','Peak','LowBG','HighBG','Doff','Local']:
            q=v[v.tag=='V6_'+case]
            if len(q):
                lines.append(f'|{ds}|{case}|{q.limit_MW.mean():.6f}|{q.avg_available_MW.mean():.6f}|{q.binding_pct.mean():.2f}|{q.peaker_energy_MWh.mean():.6f}|{q.emergency_MWh.mean():.6f}|')
    lines+=['','主干拥塞下，边际供电改为本地调峰。若无负荷变化跨过切换点，绑定时的电价仍可保持一致。平均拥塞率因此不能直接等同于单个中心可以改变其他中心电价的机会比例。逐单开关与反事实回放见 [反馈诊断](feedback.md)。']
    f.write_text('\n'.join(lines)+'\n')


def metered():
    rows=[]
    pressure=[]
    for f in sorted((DEST/'runs').glob('*/*/*/ok.json')):
        meta=json.loads(f.read_text())
        s=SimpleNamespace(**{k:np.asarray(meta[k]) for k in ['idle','beta','cap']})
        cfg=meta['cfg']
        p=make_power(cfg,s)
        stamp={k:meta[k] for k in ['tag','dataset','offset','seed']}
        sl=slice(meta['w'],meta['end'])
        with np.load(f.parent/'grid.npz') as grid:
            x=grid['mw'][sl]
            demand=grid['demand'][sl]
            rrp=grid['rrp'][sl]
            real=grid['load'][sl]-grid['base'][sl]
            gen=grid['gen'][sl]
            assert np.allclose(gen.sum(1),grid['load'][sl].sum(1))
            assert np.allclose(real.sum(1),x.sum(1)*p.scale)
            assert np.allclose(x,s.idle+s.beta*grid['busy'][sl])
            assert np.allclose(p.prices(x,demand,rrp),grid['price'][sl])
            for i in range(4):
                rows.append(dict(**stamp,dc=i+1,bus=p.b[i]+1,replicas=p.scale,
                   cards=p.scale*s.cap[i],idle_MW=s.idle[i]*p.scale,
                   mean_MW=x[:,i].mean()*p.scale,peak_MW=x[:,i].max()*p.scale,
                   full_MW=(s.idle[i]+s.beta[i]*s.cap[i])*p.scale,
                   energy_MWh=x[:,i].sum()*p.scale,
                   physical_electricity_AUD=(x[:,i]*grid['price'][sl,i]).sum()*p.scale))
            if 'feeder_limit' in grid:
                limit=grid['feeder_limit'][sl]
                imp=grid['feeder_import'][sl]
                avail=limit-grid['feeder_bg'][sl]
                pressure.append(dict(**stamp,pressure=p.pressure,limit_MW=limit[0],avg_available_MW=avail.mean(),
                   min_available_MW=avail.min(),max_available_MW=avail.max(),
                   peak_limit_util_pct=100*np.max(imp/limit),mean_limit_util_pct=100*np.mean(imp/limit),
                   hours=len(imp),binding_hours=int((np.abs(imp-limit)<1e-9).sum()),
                   binding_pct=100*np.mean(np.abs(imp-limit)<1e-9),
                   peaker_energy_MWh=grid['peaker'][sl].sum(),emergency_MWh=grid['emergency'][sl].sum(),
                   max_scarcity_AUD_MWh=(grid['lmp'][sl,34]-grid['lmp'][sl,7]).max()))
    for file,data in [('site_power',rows),('feeder_dispatch',pressure)]:
        if data:
            tb=pd.DataFrame(data)
            tb.to_csv(DEST/(file+'.csv'),index=False)
            cols=['tag','dataset','offset']+(['dc'] if file=='site_power' else [])
            tb.drop(columns=['seed']).groupby(cols).mean(numeric_only=True).reset_index().to_csv(DEST/(file+'_mean.csv'),index=False)
    measured_tables(rows,pressure)
    print('metered sites and feeder runs',len(rows),len(pressure))


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    profiles()
    metered()
