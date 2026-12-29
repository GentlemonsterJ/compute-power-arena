from pathlib import Path
import json
arms={}
def add(name,stage,ref,desc,**kw):
    arms[name]={**(arms[ref] if ref else {}),**kw,'ref':ref,'stage':stage,'desc':desc}
add('v20',0,None,'冻结原始 V6_D',forecast='old',reserve='old',mode='legacy',shares='B',p=60,r=60,start=60,hold=False,late=0,hours=48,warm=24,grid='feeder',pressure='tight')
add('v21e',1,'v20','仅更新估时，预留下限为新估时',forecast='new')
add('v21r',1,'v20','仅更新预留，保留旧估时下限',reserve='new')
add('v21',1,'v20','更新估时与预留，合同保持不变',forecast='new',reserve='new')
add('v22m',2,'v21','仅改变迁移许可',mode='mobile_only')
add('v22t',2,'v21','仅改变本地自主等待范围',mode='wait_only')
add('v22m0',2,'v21','业务混合，要求预计按时',mode='mix')
add('v22m1',2,'v22m0','外包最迟软交期后 1h',late=1)
add('v22',2,'v22m0','外包最迟软交期后 4h，原交期罚金',late=4)
add('v22m3',2,'v22m0','外包最迟硬截止',late='hard')
add('v22old',2,'v20','旧估时和预留，单独开放外包迟交 4h',late=4)
add('v23hold',3,'v22','同秒批后披露',hold=True)
add('v23r',3,'v23hold','重排改为 15 分钟',r=15)
add('v23',3,'v23r','出清改为 15 分钟',p=15)
add('v23p5',3,'v23','出清改为 5 分钟',p=5)
add('v23fine',3,'v23','开工搜索网格改为 15 分钟',start=15)
for tag,share,desc in [('v24a','A','均衡'),('v24c','C','高集中'),('v24cycle','cycle','6 小时分段'),('v24','smooth','平滑动态')]:
    add(tag,4,'v23',desc,shares=share)
add('v25off',5,'v24','紧馈线，关闭反馈',grid='feeder_fixed')
add('v25orig',5,'v24','原 IEEE 30',grid='original')
add('v25peak',5,'v24','高压力馈线',pressure='peak')
add('v25peakoff',5,'v25peak','高压力馈线，关闭反馈',grid='feeder_fixed')
add('v26base',6,'v20','原始七天基准',hours=168)
add('v26',6,'v26base','新场景七天',**{k:v for k,v in arms['v24'].items() if k not in ('stage','ref','desc','hours')},hours=168)
add('v26off',6,'v26','七天关闭反馈',grid='feeder_fixed')
add('v26warm',6,'v26','七天，72h 状态预热',warm=72)
Path('design.json').write_text(json.dumps(dict(windows={'kestrel':[288,552],'alibaba':[1320,2160]},seeds=[101,102,103,104,105],arms=arms),ensure_ascii=False,indent=2))
