"""Post-run evidence only. No imports from this module into the live policy."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys, json

import numpy as np
import pandas as pd
from arena_v4.run import digest, dump
from ..analyze import W
from .report import run_stats, summarize, attach_plan, ALL, SCORES
from .adapter import to_tick
from .fp import quote_fp, solve_fp

ROOT=Path(__file__).resolve().parent
KEY=['window','seed','arm']


def read_stats(t):
    root,ds,o,s=t
    tables=[]; sites=[]; decisions=[]; same=None
    for suite in ('main','diagnostics','original'):
        folder=root/suite/f'{ds}_{o}'/str(s)
        grid=json.loads((folder.parent.parent/'parameters.json').read_text())
        configs=json.loads((folder.parent.parent/'configs.json').read_text())
        for arm,c in configs.items():
            if '_dc' in arm:continue
            path=folder/arm
            info=dict(window=W[o],seed=s,arm=arm)
            m,b,f=run_stats(path,info,c['hours'])
            if same is None:same=f
            check=['owner'] if suite=='original' else []
            pd.testing.assert_frame_equal(same.drop(columns=check),f.drop(columns=check),check_exact=True)
            tables.append(dict(**m,suite=suite))
            sites.extend([dict(**x,suite=suite) for x in b])
            if suite!='main':continue
            qt=pd.read_parquet(path/'quotes.parquet')
            fb=pd.read_parquet(path/'feedback.parquet')
            df=qt.merge(fb[['job_id','dc','reward','paid','energy_cost','won','time','credit']].rename(columns={'time':'seen_h'}),
                        on=['job_id','dc'],validate='1:1')
            assert len(df)==len(qt)==len(fb)
            if len(df)==0:continue
            df['same_state_control']=np.nan
            if arm=='ewa':
                p=np.array([json.loads(x) for x in df.probabilities])
                df['max_prob']=p.max(axis=1)
                df['TV_uniform']=abs(p-1/p.shape[1]).sum(axis=1)/2
                df['same_state_control']=np.array(grid['grid'])[(df.draw*len(grid['grid'])).astype(int)]
            if arm=='fp':
                df['same_state_control']=[round(quote_fp(dc=x.dc,registered=(x.dc,),cost=x.unit_cost,
                   ref=c['prior_price'],draw=x.draw,**grid['fp'])[0],12) for x in df.itertuples()]
            if arm=='park':
                df['same_state_control']=[to_tick((x.cost_aud+x.kappa*x.est)/x.hours,c['tick_aud_per_gpu_h'])
                    for x in df.itertuples()] # Both D cohorts use single-GPU orders.
                assert f.gpu_count.eq(1).all()
            df['changed']=(df.same_state_control-df.unit_price).abs().gt(1e-9).where(df.same_state_control.notna())
            df['window']=W[o];df['seed']=s;df['arm']=arm
            decisions.append(df)
    return tables,sites,pd.concat(decisions,ignore_index=True)


def behavior(d):
    rows=[]
    for (w,a),z in d.groupby(['window','arm']):
        win=z.loc[z.won]
        rows.append(dict(window=w,arm=a,bids=len(z),wins=len(win),fees=win.paid.sum(),seller_energy=win.energy_cost.sum(),
            loss_share_win_pct=100*(win.reward<0).mean(),own_margin=win.reward.sum(),mean_quote=z.unit_price.mean(),
            own_cost_exceeds_bid_pct=100*(z.unit_price+1e-9<z.unit_cost).mean(),signed_hours=win.hours.sum(),
            same_state_changed=z.changed.eq(True).sum() if z.changed.notna().any() else np.nan,
            change_pct=100*z.changed.dropna().mean() if z.changed.notna().any() else np.nan,
            mean_max_p=z.max_prob.mean(),max_p=z.max_prob.max(),mean_TV=z.TV_uniform.mean(),
            fp_pred_win=z.fp_win_prob.mean(),actual_win=z.won.mean(),mean_lag_h=(win.seen_h-win.time).mean(),
            fp_brier=((z.fp_win_prob-z.won.astype(float))**2).mean(),
            fp_grid_residual_max=z.fp_residual.max(),fp_offgrid_gap_max=z.fp_continuous_gap.max()))
    return pd.DataFrame(rows)


def compare(d):
    subset=d.set_index(['suite','arm','window','seed']).sort_index()
    rows=[]
    comparisons=[('main','ewa','diagnostics','uniform'),('main','fp','diagnostics','solo_fp'),
                 ('main','park','diagnostics','park_idle'),('main','fp','diagnostics','prior_fp')]
    for a in ALL:
        if a!='markup':
            comparisons.append(('original',a,'original','markup'))
            comparisons.append(('main' if a=='ewa' else 'diagnostics',a if a=='ewa' else 'common_'+a,'diagnostics','common_markup'))
        if a!='ewa':
            comparisons.append(('diagnostics','common_'+a,'main',a))
    for sa,a,sb,b in comparisons:
        delta=subset.loc[(sa,a),SCORES].sort_index()-subset.loc[(sb,b),SCORES].sort_index()
        assert len(delta)==20 and delta.profit.notna().all()
        rows.append(delta.reset_index().assign(contrast=f'{sa}/{a} - {sb}/{b}'))
    return pd.concat(rows,ignore_index=True)


def combine(d,keys):
    g=d.assign(dataset=d.window.str.split().str[0]).groupby(['dataset',*keys,'seed'])
    assert g.size().eq(2).all() and g.window.nunique().eq(2).all()
    return summarize(g[SCORES].mean().where(g[SCORES].count().eq(2)).reset_index(),['dataset',*keys],SCORES,True)


def integrity(root):
    rows=[]
    for suite,n in (('main',340),('diagnostics',160),('original',100)):
        paths=list((root/suite).glob('*/*/*/verified.json'))
        assert len(paths)==n
        for p in paths:
            val=json.loads(p.read_text())
            for k,h in {**val['hashes'],**val['trace_hashes']}.items():
                assert digest(p.parent/k)==h
            assert val['verified'] and len(val['hashes'])==8 and len(val['trace_hashes'])==2
            rows.append(dict(suite=suite,**{k:v for k,v in val.items() if not isinstance(v,(dict,list))}))
    return pd.DataFrame(rows)


def main(root, out):
    out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((root/'main/configs.json').read_text())['markup']
    tasks=[(root,d,o,s) for d,offs in cfg['windows'].items() for o in offs for s in cfg['seeds']]
    with ProcessPoolExecutor(10) as pool:
        parts=list(pool.map(read_stats,tasks))
    metrics,centers=[pd.DataFrame([row for pack in parts for row in pack[n]]) for n in range(2)]
    frames=[]
    for suite,df in metrics.groupby('suite'):
        if suite=='main':
            # The main table additionally includes unilateral trials.
            full=pd.read_csv(root/'tables/market_seeds.csv')
            full=full.loc[full.arm.isin(ALL)].copy()
            np.testing.assert_allclose(df.set_index(KEY).profit.sort_index(),full.set_index(KEY).profit.sort_index())
            frames.append(full.assign(suite='main'))
        else:
            frames.append(attach_plan(df,root/suite))
    allruns=pd.concat(frames,ignore_index=True).sort_values(['suite',*KEY])
    assert len(allruns)==360 and not allruns.duplicated(['suite',*KEY]).any()
    diff=compare(allruns)
    decisions=pd.concat([pack[2] for pack in parts],ignore_index=True)
    decisions.to_parquet(out/'decision_pairs.parquet',index=False)
    behavior_table=behavior(decisions)
    fp_game=[]
    par=json.loads((root/'main/parameters.json').read_text())
    for k in ('fp','prior_fp','common_fp'):
        opts=par['fp'].copy()
        if k=='prior_fp':opts['costs']=par['prior_costs']
        if k=='common_fp':opts['bids']=[b/cfg['prior_price'] for b in par['grid']]
        for n in range(1,4):
            profile=solve_fp(n,**opts)
            for i,s in enumerate(profile.policy):
                for c,mix in zip(profile.costs,s):
                    fp_game.append(dict(method=k,n=n,rank=i+1,unit_cost=c*cfg['prior_price'],mixture=json.dumps(mix),
                                        bids=json.dumps([v*cfg['prior_price'] for v in profile.bids]),win_if_bid=json.dumps(profile.win[i]),
                                        epsilon=profile.residual*cfg['prior_price']))
    audit=integrity(root)
    outputs={'all_markets':allruns,'all_sites':centers,'all_windows':summarize(allruns,['window','suite','arm'],SCORES),
             'datasets':combine(allruns,['suite','arm']),'mechanism_seeds':diff,
             'mechanism_weeks':summarize(diff,['window','contrast'],SCORES,True),
             'mechanism_datasets':combine(diff,['contrast']),'behavior':behavior_table,
             'fp_profiles':pd.DataFrame(fp_game),'checks':audit}
    for name,df in outputs.items():df.to_csv(out/(name+'.csv'),index=False,na_rep='NA')
    with pd.ExcelWriter(out/'diagnostics.xlsx',engine='xlsxwriter') as wr:
        for k,d in outputs.items():
            d.to_excel(wr,sheet_name=k,index=False,na_rep='NA')
            ws=wr.sheets[k];ws.freeze_panes(1,2);ws.autofilter(0,0,len(d),len(d.columns)-1)
            for i,col in enumerate(d.columns):
                ws.set_column(i,i,45 if col in ['contrast','mixture','bids','win_if_bid'] else max(15,len(col)+2))
    print('Verified',len(audit),'paths, matched prior V5 tables',audit.matched_archive_tables.sum())
    print(behavior_table.loc[behavior_table.arm.isin(['fp','ewa','park']),['window','arm','bids','wins','change_pct','max_p','fp_pred_win','actual_win']].round(4).to_string(index=False))
    print(outputs['mechanism_datasets'][['dataset','contrast','profit','profit_lo','profit_hi','coverage']].round(3).to_string(index=False))

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
