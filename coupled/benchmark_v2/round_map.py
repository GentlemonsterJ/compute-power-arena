"""Outcome flags for every hourly decision in every paired scenario."""
def round_map(pdf,alt=False):
    from plots import R, W, names, plt, head, label, finish, muted, teal, blue, red, navy, amber, mpl, np, pd, xt
    f=plt.figure(figsize=(13.5,8.6))
    main=not alt
    head(f,'D 组   |   每一轮实际做了什么' if main else 'D 组   |   求解器在哪些轮次未收敛',
        ('每列是一小时。颜色越深，五个种子里实际发生该行为的次数越多。右侧为每周平均发生的小时数。' if main else
        '每列是一小时。色块标出未收敛的决策，右侧为未收敛轮数合计。两个方法的停止条件不同。'),'168 轮 × 5 个种子')
    p=R.query("phase=='test'").copy()
    p['shift']=(p.deferred>0).astype(int)
    p['migrate']=(p.trades>0).astype(int)
    p['problem']=1-p.converged
    if main:
        series=[('NDANE','shift','NDANE  延期开工',teal),('P2P-CSM','shift','P2P  延期开工',blue),('P2P-CSM','migrate','P2P  跨中心转单',amber)]
    else:
        series=[(m,'problem',m,c) for m,c in zip(['NDANE','P2P-CSM','P2P-Local'],[red,amber,blue])]
    keys=[]
    for i,o in enumerate(names):
        y=.677-i*.182
        w=W.loc[o,'P2P-CSM']
        label(f,.035,y+.125,names[o],navy,12,True)
        label(f,.221,y+.125,f'{w.jobs_mean:,.0f} 单    ·    {w.cards_mean:.0f} 张 GPU    ·    需求 / 容量 {w.pressure_pct_mean:.1f}%',muted,10)
        for j,(m,col,lab,c) in enumerate(series):
            h=y+.072-j*.036
            xx=f.add_axes([.221,h,.665,.0305])
            cnt=p[(p.offset==o)&(p.method==m)].groupby('round')[col].sum()
            keys.append(dict(offset=o,method=m,flag=col,week_mean=cnt.sum()/5,total=cnt.sum()))
            label(f,.035,h+.015,lab,c,10,True)
            label(f,.964,h+.015,(f'{cnt.sum()/5:.1f} h' if main else f'{int(cnt.sum())} 轮'),c,10,True,'right')
            xx.imshow(cnt.values.reshape(1,168),aspect='auto',extent=(.5,168.5,0,1),vmin=0,vmax=5,
                      interpolation='nearest',cmap=mpl.colors.LinearSegmentedColormap.from_list('x',['#E9EFF4',c]))
            xx.set_yticks([])
            xx.set_xticks(xt)
            for b in range(24,168,24):xx.axvline(b+.5,color='white',lw=.9)
            if i!=3 or j!=2:xx.tick_params(labelbottom=False)
    label(f,.035,.048,('浅灰色表示 5 次均未发生。延期开工指本轮有新订单被主动延迟 1 小时。NDANE 仅做本地调度，P2P 指允许交易的 P2P-CSM。' if main else
            '浅灰色表示 5 次均收敛。NDANE 达到内层应答上限，P2P-CSM 达到外层电价反馈上限，未收敛时保留最后可行的计划并标记。'),muted,10)
    from plots import res
    pd.DataFrame(keys).to_csv(res/('action_hours.csv' if main else 'solver_flags.csv'),index=False)
    finish(f,'action_map' if main else 'convergence',pdf)
