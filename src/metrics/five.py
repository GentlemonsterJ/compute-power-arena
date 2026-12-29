"""Five-v1. One input row per valid arrival, one outcome per input row."""
import numpy as np

CENTER = ['Benefits', 'Market Share (%)', 'SLA Violation Rate (%)']
SYSTEM = ['GPU Utilization (%)', 'On-time Completion Rate (%)']
METRICS = CENTER + SYSTEM
HEADER = ['Method'] + [name+' '+direction for name,direction in zip(METRICS,'↑↑↓↑↑',strict=True)]

def pct(numerator, denominator):
    return 100.0*numerator/denominator if denominator else np.nan

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

def evaluate(arrivals, ledger, capacity, horizon):
    """Inputs are ordered by row_id. Missing times are NA. All clocks in seconds."""
    n=len(arrivals)
    require(horizon>=0 and len(capacity)==4 and min(capacity)>=0, 'bad observation window or capacity')
    for frame in (arrivals,ledger):
        require(np.array_equal(frame.row_id.to_numpy(),np.arange(n)), 'missing, duplicate or unordered arrivals')
    require(np.array_equal(arrivals.job_id,ledger.job_id) and arrivals.job_id.is_unique, 'job id mismatch')
    a=arrivals.arrival_time.to_numpy()
    due=arrivals.due_time.to_numpy()
    gpu=arrivals.gpu_count.to_numpy()
    require(((a>=0)&(a<horizon)&(due>=a)&(gpu>0)).all(),'invalid arrival or contract')
    dc=ledger.winner.to_numpy()
    require(np.isin(dc,[-1,0,1,2,3]).all(),'unknown DC')
    won=dc>=0
    start=ledger.start_s.to_numpy(float)
    end=ledger.finish_s.to_numpy(float)
    started=~np.isnan(start)
    done=~np.isnan(end)
    require((~started | (won&(start>=a)&(start<=horizon))).all(),'bad start')
    require((~done | (started&(end>=start)&(end<=horizon))).all(),'bad completion')
    timely=done&(end<=due)
    late=done&~timely
    open_order=won&~done
    status=ledger.status.to_numpy()
    require(np.all(np.where(won,status==np.where(open_order,'unfinished',np.where(timely,'on_time','late')),
                            np.isin(status,['unawarded','rejected']))),'inconsistent terminal state')
    revenue=ledger.revenue.to_numpy(float)
    penalty=ledger.penalty.to_numpy(float)
    require(np.isfinite(revenue+penalty).all() and ((revenue>=0)&(penalty>=0)).all(),'invalid settlement')
    require((won | ((revenue==0)&(penalty==0))).all(),'unawarded order has payment or penalty')
    busy=np.where(started,(np.where(done,end,horizon)-start)*gpu,0.)
    require(np.allclose(busy,ledger.gpu_seconds,rtol=1e-12,atol=1e-8),'invalid occupied seconds')
    physical=sum(capacity)*horizon
    require(busy.sum()<=physical+1e-6,'capacity exceeded')
    common={'arrivals':n,'awarded':int(won.sum()),'unawarded':int((~won).sum()),
            'on_time':int(timely.sum()),'late':int(late.sum()),'unfinished':int(open_order.sum()),
            'not_started':int((open_order&~started).sum()),
            'used_gpu_hours':busy.sum()/3600,'available_gpu_hours':physical/3600,
            SYSTEM[0]:pct(busy.sum(),physical),SYSTEM[1]:pct(timely.sum(),n)}
    centers=[]
    for i in range(4):
        mask=dc==i
        count=int(mask.sum())
        success=int((mask&timely).sum())
        income=revenue[mask].sum()
        fine=penalty[mask].sum()
        centers.append({'dc':i,'arrivals':n,'won':count,'on_time':success,
                        'late':int((mask&late).sum()),'unfinished':int((mask&open_order).sum()),
                        'not_started':int((mask&open_order&~started).sum()),'revenue':income,'penalties':fine,
                        CENTER[0]:income-fine,CENTER[1]:pct(count,n),CENTER[2]:pct(count-success,count)})
    return centers,common
