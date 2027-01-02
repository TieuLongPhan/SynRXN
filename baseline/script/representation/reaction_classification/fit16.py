"""SynRFP classification. One shared hidden layer, one prediction head per label level."""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from torch import nn
from features16 import WORK, sha
from split16 import SIZES

BATCH=1024
SETTINGS=dict(hidden=64,batch=BATCH,lr=.005,patience=3,epochs=12,optimizer='Adam',loss='summed cross-entropy')
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def chunks(rows):
    for i in range(0,len(rows),BATCH):
        yield rows[i:i+BATCH]


def fit(n,x,d,seed):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    sizes=SIZES[n]
    y=torch.from_numpy(d['y'].astype(np.int64))
    train,valid,test=(d[p] for p in ('train','valid','test'))
    model=nn.Sequential(nn.Linear(2048,SETTINGS['hidden']),nn.ReLU(),nn.Linear(SETTINGS['hidden'],sum(sizes)))
    optimizer=torch.optim.Adam(model.parameters(),lr=SETTINGS['lr'])
    def logits(rows):
        values=torch.from_numpy(np.unpackbits(x[rows],axis=1).astype(np.float32))
        return model(values).split(sizes,dim=1)
    def loss(rows):
        return sum(nn.functional.cross_entropy(h,y[rows,j]) for j,h in enumerate(logits(rows)))
    history=[]
    best=float('inf')
    best_epoch=0
    for epoch in range(1,SETTINGS['epochs']+1):
        model.train()
        for rows in chunks(rng.permutation(train)):
            optimizer.zero_grad(set_to_none=True)
            objective=loss(rows)
            objective.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val=sum(len(rows)*loss(rows).item() for rows in chunks(valid))/len(valid)
        history.append(val)
        print(n,seed,epoch,round(val,5),flush=True)
        if val < best:
            best_epoch,best,state=epoch,val,copy.deepcopy(model.state_dict())
        elif epoch-best_epoch>=SETTINGS['patience']:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        pred=np.hstack([np.array([h.argmax(1).numpy() for h in logits(rows)]) for rows in chunks(test)])
    return pred,dict(settings=SETTINGS,validation=history,best_epoch=best_epoch)


def baselines(n,x,d):
    sizes=SIZES[n]
    y,train,test=(d[p] for p in ('y','train','test'))
    def matrix(rows):
        return normalize(csr_matrix(np.unpackbits(x[rows],axis=1).astype(np.float32)))
    centers=[np.zeros((k,2048),dtype=np.float32) for k in sizes]
    for rows in chunks(train):
        features=matrix(rows)
        for j,k in enumerate(sizes):
            code=csr_matrix((np.ones(len(rows),dtype=np.float32),(y[rows,j],np.arange(len(rows)))),shape=(k,len(rows)))
            centers[j]+=(code@features).toarray()
    out=np.empty((len(sizes),2,len(test)),dtype=np.int16)
    for j,k in enumerate(sizes):
        support=np.bincount(y[train,j],minlength=k)
        out[j,0,:]=support.argmax()
        weights=np.ascontiguousarray(normalize(centers[j]).T)
        def predict(rows):
            sim=matrix(rows)@weights
            sim[:,support==0]=-np.inf
            return sim.argmax(axis=1)
        out[j,1,:]=np.concatenate([predict(rows) for rows in chunks(test)])
    return out


def run(n,trial):
    start=time.time()
    seed=42 if trial in ('primary','repeat') else int(trial)
    d=dict(np.load(WORK/f'{n}-split.npz'))
    x=np.load(WORK/f'{n}.npy',mmap_mode='r')
    assert len(x)==len(d['ids'])
    model,info=fit(n,x,d,seed)
    out=np.concatenate((model[:,None],baselines(n,x,d)),axis=1).astype(np.int16)
    base=WORK/f'{n}-classification-{trial}'
    test=d['test']
    np.savez(base,ids=d['ids'][test],y=d['y'][test],roots=d['roots'][test],pred=out)
    info.update(seed=seed,trial=trial,code_sha256=sha(Path(__file__)),features_sha256=sha(WORK/f'{n}.npy'),
                split_sha256=sha(WORK/f'{n}-split.npz'),job=os.environ.get('SLURM_JOB_ID'))
    base.with_suffix('.json').write_text(json.dumps(info))
    print(n,trial,'complete',round(time.time()-start,2),flush=True)


if __name__=='__main__':
    for n in map(int,sys.argv[1:]):
        for trial in os.environ.get('TRIALS','primary repeat 17 29 43').split():
            run(n,trial)
