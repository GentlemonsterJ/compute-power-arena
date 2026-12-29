from scenarios import *
C=json.loads((ROOT/'configs/services.json').read_text())
out={}
for ds,(lo,cut) in {'kestrel':(96,264),'alibaba':(336,1296)}.items():
    df=pd.read_parquet(ROOT/f'V2/pred_{ds}.parquet').query('arrival>=@lo and arrival<@cut')
    quant=C['billing_quantum_h']
    b=np.ceil((df.q50+df.q85)/2/quant)*quant
    out[ds]=dict(from_h=lo,until_h=cut,count=len(df),median_q50=float(df.q50.median()),median_q85=float(df.q85.median()),
        average_b=float(b.mean()),old_average_est=float(df['knnmean' if ds=='kestrel' else 'hist'].mean()),
        norm=float(df['knnmean' if ds=='kestrel' else 'hist'].mean()/(b.mean()*np.dot(C['price'],C['prob']))))
(ROOT/'V3/calibration.json').write_text(json.dumps(out,indent=2))
print(out)
