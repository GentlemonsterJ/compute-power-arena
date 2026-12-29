"""Check that the V7 production adapter reproduces the training selection scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import pandas as pd

from arena_v6.paper_adaptations import history
from .experiment import play, metrics
from .rl import ADAPTED, checkpoint


def one(task):
    ds, seed = task
    path = ADAPTED/ds/str(seed)
    meta = json.loads((path/"trained.json").read_text())
    reports = pd.read_csv(path/"learning.csv")
    val_seed = seed + 999983
    x, hours, off = history.inputs(ds,"validation",val_seed)
    hw, cpu = history.hardware(ds,"validation")
    scores = {}
    for label, epoch in (("mahrl_raw",0),("mahrl",meta["best_episode"])):
        for d in range(4):
            assert bool(checkpoint(label,ds,seed,d)[2])
        if epoch in scores:
            continue
        y,a,m = play(ds,off,val_seed,[label]*4,x,hours,hw,cpu,training=True,model_seed=seed)
        assert a["verified"] and a["reward_error"] < 1e-7
        _,dc = metrics(y,dict(seed=seed,window="validation",layout="past",arm=label),hours,a,m)
        pred = pd.DataFrame(dc).set_index("dc").sort_index()
        logged = reports.query('window=="validation" and episode==@epoch').set_index("dc").sort_index()
        fields = ["public_margin","public_bids","public_rev","public_fine","public_n","profit"]
        np.testing.assert_allclose(pred[fields],logged[fields],rtol=0.,atol=1e-8)
        scores[epoch] = pred.public_margin.mean()
    train = reports.query('window=="train"')
    return dict(dataset=ds,seed=seed,pretrained_episode=meta["warm_start"][0]["episode"],
                validation_baseline=scores[0],validation_selected=scores[meta["best_episode"]],
                selected_episode=meta["best_episode"],train_quotes=int(train.lower_n.sum()),
                train_updates=int(train.updates.sum()),reward_reconciliation_max=reports.audit_error.max(),
                max_validation_abs_error=abs(scores[meta["best_episode"]]-meta["best_validation"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=5)
    args = p.parse_args()
    tasks = [(ds,seed) for ds in ["kestrel","alibaba"] for seed in range(101,106)]
    with ProcessPoolExecutor(args.workers) as pool:
        frame = pd.DataFrame(pool.map(one,tasks))
    print(frame.to_string(index=False))
    frame.to_csv(ADAPTED/"validation_check.csv",index=False)


if __name__ == "__main__":
    main()
