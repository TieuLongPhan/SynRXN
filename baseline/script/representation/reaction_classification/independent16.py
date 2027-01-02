"""Fit each of the six EC and SynTemp levels from scratch on its own labels."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from features16 import WORK, sha
from fit16 import baselines, fit
from split16 import LEVELS, SIZES


def run(n,trial):
    start=time.time()
    seed=42 if trial in ('primary','repeat') else int(trial)
    d=dict(np.load(WORK/f'{n}-split.npz'))
    x=np.load(WORK/f'{n}.npy',mmap_mode='r')
    assert len(x)==len(d['ids'])
    models=[]
    levels={}
    for j,(level,k) in enumerate(zip(LEVELS[n],SIZES[n],strict=True)):
        # Register a one-level output shape under its own name. The original
        # table's dimensionality stays intact for the independent centroids.
        task=f'{n}.{level}'
        SIZES[task]=(k,)
        subset={col:d[col] for col in ('train','valid','test')}
        subset['y']=d['y'][:,j:j+1]
        prediction,history=fit(task,x,subset,seed)
        models.append(prediction[0])
        levels[level]=history
    out=np.concatenate((np.stack(models)[:,None],baselines(n,x,d)),axis=1).astype(np.int16)
    base=WORK/f'{n}-classification-{trial}'
    test=d['test']
    np.savez(base,ids=d['ids'][test],y=d['y'][test],roots=d['roots'][test],pred=out)
    info=dict(seed=seed,trial=trial,code_sha256=sha(Path(__file__)),levels=levels,independent_levels=True,
              trainer_sha256=sha(Path(__file__).with_name('fit16.py')),features_sha256=sha(WORK/f'{n}.npy'),
              split_sha256=sha(WORK/f'{n}-split.npz'),job=os.environ.get('SLURM_JOB_ID'))
    base.with_suffix('.json').write_text(json.dumps(info))
    print(n,trial,'complete',round(time.time()-start,2),flush=True)


if __name__=='__main__':
    for n in map(int,sys.argv[1:]):
        for trial in os.environ.get('TRIALS','primary repeat 17 29 43').split():
            run(n,trial)
