import pandas as pd,numpy as np,json,sys
from pathlib import Path
def check(stage):
 p=Path(stage)
 data=[]
 for q in sorted(p.glob('runs/*/*/*/ok.json')):
    m=json.loads(q.read_text())
    j=pd.read_parquet(q.parent/'jobs.parquet'); j=j[j.arrival>=m['w']]
    data.append(dict(dataset=m['dataset'],offset=m['offset'],seed=m['seed'],case=m['tag'],n=len(j),ask=j.asked.sum(),wins=j.outsourced.sum(),on_time=j.on_time.mean()*100,cover=j.actual[j.on_time].sum()/j.actual.sum()*100,unstarted=j.start.isna().sum(),post_h=((j.start+j.worked_h/j.gpu).clip(upper=m['end'])-j.hard).clip(lower=0).mul(j.gpu).sum(),fine=j.fine.sum()))
 a=pd.DataFrame(data);a.to_csv(p/'gate.csv',index=False)
 assert len(a)==len(json.loads((p/'config.json').read_text()))*20
 assert (a.groupby(['dataset','offset','seed']).n.nunique()==1).all()
 b=a.groupby(['case','dataset']).mean().drop(columns=['offset','seed'])
 print(b.round(2).to_string());(p/'gate.txt').write_text(b.round(4).to_string()+'\n')
if __name__=='__main__':check(sys.argv[1])
