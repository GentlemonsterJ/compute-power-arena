"""Read the V2 forecast audit only. Does not depend on market run results."""
from predict import *
from openpyxl.styles import Font,PatternFill
from openpyxl.utils import get_column_letter

def table(cols,rows):
    def line(c): return '| '+' | '.join(map(str,c))+' |'
    return '\n'.join([line(cols),line(['---']*len(cols)),*[line(r) for r in rows]])

def report():
    sel=json.loads((OUT/'pred_selection.json').read_text())
    val=pd.read_csv(OUT/'pred_validation.csv')
    m=pd.read_csv(OUT/'pred_metrics.csv')
    c=pd.read_csv(OUT/'pred_cold.csv')
    whole=m.query('real_bin=="all" and window!="original"')
    result=[]
    early=[]
    forecast=[]
    tails=[]
    for ds,name in NAMES.items():
        x,_=read_data(ds)
        p=pd.read_parquet(OUT/f'pred_{ds}.parquet')
        assert np.array_equal(x.job_id,p.job_id)
        assert np.array_equal(x.v1/3600,p['hist'])
        method=sel[ds]['chosen']
        for i,offset in enumerate(CFG[ds]['evaluation_offsets']):
            df=whole[(whole.dataset==ds)&(whole.offset==offset)]
            assert np.array_equal(p.est[(p.arrival>=offset)&(p.arrival<offset+48)],p[method][(p.arrival>=offset)&(p.arrival<offset+48)])
            for r in df.itertuples():
                if r.method in ('hist','cond','knnmean'):
                    result.append([name+' '+r.window,r.method,r.n,f'{r.mae_h:.3f}',f'{r.rmse_h:.3f}',
                                   f'{r.work_ratio:.3f}',f'{r.under_reserved_pct:.2f}%',f'{r.p85_cov_pct:.2f}%'])
            archive=p[(p.arrival>=offset)&(p.arrival<offset+48)].copy()
            archive['dataset']=ds
            archive['window']=f'W{i+1}'
            archive['actual_h']=x.y.loc[archive.index]/3600
            archive['residual_h']=archive.est-archive.actual_h
            forecast.append(archive[['dataset','window','job_id','arrival','actual_h','hist','est','residual_h','q50','q85','q95','cond']])
        z=m[(m.dataset==ds)&(m.window!='original')&(m.method==method)&(m.real_bin!='all')].copy()
        tails.append(z)
        for win in ['original','W1','W2']:
            df=c[(c.dataset==ds)&(c.window==win)&(c.origin=='window')]
            for k in ('cold','hist','cond','coldprior'):
                if win=='original' and k=='hist':continue
                a=df[df.method==k]
                early.append([name+' '+win,k,*[f'{v:.2f}' if pd.notna(v) else 'NA' for v in a.mae_h]])
    f=pd.concat(forecast,ignore_index=True)
    f.to_parquet(OUT/'offline_test_errors.parquet',index=False)
    selected_tail=pd.concat(tails,ignore_index=True)
    vrows=[]
    for method in CFG['candidate_point']:
        row=[method]
        for ds in NAMES:
            z=val[(val.dataset==ds)&(val.method==method)]
            row.extend([f'{v:.4f}' for v in z.loss]+[f'{z.score.iloc[0]:.4f}'])
        vrows.append(row)
    with pd.ExcelWriter(OUT/'prediction_audit.xlsx',engine='openpyxl') as writer:
        for tab,frame in [('预测全表',whole),('时间外验证',val),('冷启动',c),('入选预测分层',selected_tail),
                          ('所有方法按时长分层',m),('测试窗误差仅离线',f)]:
            frame.to_excel(writer,index=False,sheet_name=tab)
            ws=writer.book[tab]
            ws.freeze_panes='C2'
            ws.auto_filter.ref=ws.dimensions
            for i,col in enumerate(frame.columns):
                ws.column_dimensions[get_column_letter(i+1)].width=max(17,len(col)+4)
                ws[1][i].font=Font(color='FFFFFF',bold=True)
                ws[1][i].fill=PatternFill('solid',fgColor='1B4D68')
                if pd.api.types.is_float_dtype(frame[col]):
                    for k in range(2,len(frame)+2):ws.cell(k,i+1).number_format='0.0000'
    txt=f"""# V2 数据层时长预测与履约风险

**Kestrel 按历史验证选择近邻均值，Alibaba 保留全局 P85。** K 的两个测试窗平均绝对误差均下降，但预留不足率同时上升。A 的条件分组在两个测试窗表现不稳定。继续采用冻结选择，未按市场收益改动。这里的测试单数是独立订单，预测器与随机种子无关。市场风险通过 V2-A 冻结合约和 V2-B 重生成合约另行验证。

## 数据来源与信息边界

- Kestrel 读取本地 01_Kestrel_GPU_202501.csv 的 30,004 条已完成 GPU 作业，保留 9,868 条 gpu-h100 单卡单节点。提交时间、处理器请求（13 种，1–104）、QoS（9,819 条 normal，49 条 high）和 req_limit_s（28 个取值）可用于预测。每个估计均受用户申报时限约束，实际时长超过申报时限的选中记录为零。样本 ID 仅用于对齐，未读取历史排队、开工、完工字段。无用户级 ID 和内存请求，QoS 未验证为客户交付等级。仅含完成记录会引入选择偏差。
- Alibaba 从 466,867 条作业中保留 14,514 条 Spot、单卡单实例、A100-SXM4-80GB。使用提交时间、CPU 请求（12 种，1–32）及匿名组织类别（10 种）。组织能在提交时识别是仿真假设，只在估计服务内部匹配同类公开历史，未向对手披露。没有用户时限、内存或可直接用作客户服务等级的资料。两套轨迹的卡型、卡数及节点或实例数在筛选后恒定。时钟特征使用相对轨迹小时模 24，A 的绝对时区未知。
- [Alibaba 官方字段说明](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2026-spot-gpu/README.md) 给出 duration 的单位为秒。[配套 GFS 论文](https://arxiv.org/abs/2509.11134) 所列[作者模拟器的读入函数](https://github.com/Sjtucitlab/Spot/blob/e998d5453e626a0b743b3fd5137c54c987db780b/utils.py#L46-L68) 用 duration 初始化剩余工作量。[运行策略](https://github.com/Sjtucitlab/Spot/blob/e998d5453e626a0b743b3fd5137c54c987db780b/policy/spot.py#L36-L55) 在运行列表中扣减该值，[抢占分支](https://github.com/Sjtucitlab/Spot/blob/e998d5453e626a0b743b3fd5137c54c987db780b/policy/spot.py#L147-L174) 另加恢复开销。由此采用其作为参考服务需求。没有逐次分配、驱逐和恢复的时间戳，无法单凭该列确认真实历史为连续不可抢占执行。统一市场的不可中断规则是业务假设。
- 报告流沿用 V1 的独立回放假设，记录在提交时刻加参考时长再加 24 h 后发布。仅使用发布时间严格早于本次提交的最近 4,096 条报告，不读取未发布记录数量。与仿真内处理速度无关。不同方法使用同一报告源。若实际只能使用自家订单的完成日志，结果不能直接迁移。
- V1 轨迹文件的 ID、提交秒数和真实时长与原始表筛选结果逐行一致。复算 hist 在 K 的 9,868 条、A 的 14,514 条上逐笔相同。时长回放绝不改变原始到达或执行时长，真实分组仅出现在离线评测。

## 候选与冷启动

分位值采用升序列表中从零计的 floor((n−1)q) 项。全部输出为小时。全局与近邻在样本量不足 32 时使用下述回退，条件分组可在同组有 16 条时先启用。该门槛为工程设定。

|列名|计算与输入|
|---|---|
|hist、med、p95、nocap|分别为 V1 全局 P85 封顶 24 h、无统一封顶的 P50、P95、P85。缺报告时取 V1 的 1 h。K 的单笔申报上限始终生效|
|cond、condcap、cond50|条件分布 P85、加 24 h 上限的条件 P85、条件 P50。K 逐级放宽 QoS + CPU 桶 + 同申报值、QoS + 同申报值、同申报值。A 按组织 + CPU 桶 + 同 6 h 时段、组织 + CPU 桶、组织、CPU 桶放宽。最后退到全局或结构先验|
|knn、knn85、knnmean|使用已发布样本标签的轻量非参数监督回归。对至多 64 条最近邻取 P50、P85 或均值，距离相同优先较新报告。无拟合步骤、无可训练网络|
|cold、hist、cond、coldprior|冷启动 A 到 D 比较。cold 在每个测试窗开始清空时长历史，hist 继承已发布报告，cond 继承并分组。coldprior 清空历史并用结构先验替代 1 h。各窗外保留历史。prior 在有历史且不足 32 条时对全局 P85 使用同样的先验，coldcond 另做条件分布重置|
|est|测试前冻结的选择结果。冻结时点之前保持 hist，防止将后来的验证结果回填到原始前缀|
|q50、q85、q95|未统一封顶的条件历史分位数，供后续时长变量分离使用。与 c50、c85、c95 相同。不同于入选估计器所属分布的分位数|

近邻距离为 log2(1+CPU) 的绝对差，加类别不一致时的 4 分，加小时圆周距离除以 12 再乘 0.5，K 另加 2 倍 log2(申报秒数) 的绝对差。类别为 K 的 QoS 或 A 的组织。CPU 分桶上界为 1、4、8、16、32、64、128。报告不足时近邻均值回退采用先验三个分位点的平均。权重与阈值为工程假设。

零历史先验按可见业务分层。K 仅知上限，按 [0, 申报时长] 均匀先验取分位数。A 只包含一个资源业务层，借用作者模拟器 3,600 s Spot 保障区间作为指数分布中位尺度，P85 约 2.74 h。保障时长不能证明真实分布形状。该先验仅为敏感性检验，未读取未来数据做校准。coldprior 与 prior 延续 24 h 上限。原始前缀中两套数据均无更早历史，历史预热无法凭空产生。

## 选择规则与样本

K 在轨迹小时 [96,144)、[144,192) 验证，264 h 冻结。A 在 [336,708)、[708,1080) 验证，1,296 h 冻结。按冻结时已发布的真实标签计算验证误差。K 两折分别有 713、1,877 条可用，A 有 464、435 条，另有一条在冻结前尚未发布，未参与选型。忽略未发布样本会使长尾评价偏乐观。测试窗分别从 K 的 288、552 h 和 A 的 1,320、2,160 h 开始，均为 48 小时，系统预热另在此前 24 h 进行。测试标签不参与选择。

每折损失为 0.35 × MAE / 平均参考时长 + 0.15 × RMSE / 平均参考时长 + 0.25 × abs(ln(预计卡时/参考卡时)) + 0.25 × 三个分位数与目标覆盖率的平均绝对差。最后一项使用 0–1 比例。最终得分为两折等权均值加 0.25 倍两折总体标准差。按预先配置列表的顺序打破平局。低分优先，不使用市场利润。相同分布中的不同点预测共享分位覆盖率。

{table(['候选','K 折一','K 折二','K 得分','A 折一','A 折二','A 得分'],vrows)}

## 主要测试结果

以下 P85 覆盖表示对应分布的 P85 命中率。对于 knnmean，点预测是近邻均值，故不足率与 P85 覆盖率之和未必等于 100%。

{table(['窗口','方法','单数','MAE h','RMSE h','卡时比','点预测不足','P85 覆盖'],result)}

K 的 W1 总卡时比尽管接近 1，≤1 h 的 465 笔仍把 133.28 GPU·h 估成 1,114.16；(24,72] h 的 38 笔把 1,479.53 估成 474.84。总量相近来自误差相抵。K 的 W2 也有明显的短单高估。A 的 W1 有 7 笔超过 72 h，参考 571.39 GPU·h，仅估计 25.06。即使加入条件分组或近邻，两个窗口平均绝对误差仍未同时优于 V1。

**单独删除全局 P85 上限没有改变任何订单。** 不设 24 h 上限时，全轨迹全局 P85 的最高预测仅 K 17.69 h、A 8.37 h。按条件分组且使用结构先验时两者最高可达 40.80 h、163.51 h。条件估计允许更长预约，同时也可能严重高估。继续保留分离合同预算和资源预留的对照。

## 冷启动误差

表中为各窗口开始后累计前若干小时提交订单的 MAE，单位 h。没有到达时为 NA。original 是原始前缀，cold 与 hist 完全相同。另存以首笔订单为时间原点的结果，仍截断于到达期末。

{table(['数据与窗口','初始化','1 h','6 h','24 h','48 h'],early)}

K 原始首笔订单在第 9,728 秒。以首单为零点，严格前 240 s 有 246 笔，第 241 s 的同批 6 笔计入后共 252 笔，其中 126 笔真实时长超过 17 h。首单后一小时共 252 笔，V1 估计 252 GPU·h，实际 2,222.01，宽先验仍会过度估计至 6,048。A 的原始前 48 h 只有两笔，不能据这两笔判断先验好坏。真实窗口中历史预热也未总能改善逐单 MAE，需同时检查预留不足与履约违约。

## 指标与复核文件

- 误差 d = 预测 − 参考。MAE 为平均绝对值，RMSE 为均方根，Median AE 为绝对值的中位数。mean_over_h、mean_under_h 在各自高估或低估子集中分别取绝对误差均值。覆盖率按参考时长不超过相应分位预测的单数占比计算。
- under_reserved_pct、over_reserved_pct 分别按点估计小于和大于实际时长的单数占全部订单比例计算。这里仅测假定按点估计预留的输入风险，V3 独立预留需使用其实际预约时长重算。shortage_ref_pct 与 surplus_ref_pct 为两方向偏差卡时除以全部参考卡时。weighted_* 按真实参考卡时加权，仅用于离线审计。零分母留空。
- 参数在 pred_config.json。pred_validation.csv 给出两折全部候选，pred_selection.json 记录原始文件摘要、样本量和选择。pred_metrics.csv 对全部点估计按参考时长五档列出误差。pred_cold.csv 同时报窗口和首单起点。prediction_audit.xlsx 提供分表。offline_test_errors.parquet 含事后标签，禁止在线读取。
- pred_数据集.parquet 是仿真供给文件，仅包含键、到达时间和候选预测，families_数据集.parquet 是各方法的逐单分位和公开历史量。仅使用单个订单到达时的对应行。运行前先执行合成样本测试。首次烟测因 hist 与 pandas 内置方法同名而停止，已改为按列名取值，记录在 predict_failures.log。

在 coupled/arena_stages 运行如下命令，环境还需安装项目已有的 pandas、numpy、pyarrow 和 openpyxl。

```bash
source env.sh
python predict.py --smoke
python predict.py
python predict_report.py
```
"""
    (OUT/'PREDICTION.md').write_text(txt,encoding='utf-8')

if __name__=='__main__':report()
