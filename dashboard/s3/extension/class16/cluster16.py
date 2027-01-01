"""Lloyd k-means, matched negative control, and an independent character n-gram model.

All fits are transductive. K is fixed from the declared label vocabulary.
Each unique endpoint group is initialized and assigned once. Its multiplicity
weights centroid updates, so the objective includes the full held-out set.
"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix, vstack, issparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from features16 import WORK, read, sha
from split16 import SIZES, endpoints

BATCH=2048
SETTINGS=dict(iterations=12,projection_seed=42,n_dimensions=96,ngram_range=[3,5],hash_size=8192)


def transform(n,indices):
    packed=np.load(WORK/f'{n}.npy',mmap_mode='r')
    main=vstack([csr_matrix(np.unpackbits(packed[indices[i:i+BATCH]],axis=1).astype(np.float32))
                 for i in range(0,len(indices),BATCH)],format='csr')
    hasher=HashingVectorizer(analyzer='char',ngram_range=tuple(SETTINGS['ngram_range']),lowercase=False,
                            n_features=SETTINGS['hash_size'],norm=None,dtype=np.float32,alternate_sign=False)
    projection=np.random.default_rng(SETTINGS['projection_seed']).standard_normal(
        (SETTINGS['hash_size'],SETTINGS['n_dimensions']),dtype=np.float32)
    needed=set(indices)
    rows={i:endpoints(r['rxn']).split('>>') for i,r in enumerate(read(n)) if i in needed}
    def project(batch):
        left,right=zip(*(rows[i] for i in batch))
        return (hasher.transform(right)-hasher.transform(left))@projection
    alt=np.vstack([project(indices[i:i+BATCH]) for i in range(0,len(indices),BATCH)])
    return normalize(main),normalize(alt)


def assign(x,c):
    # All features are nonzero unit vectors or zero vectors. The omitted
    # row norm has no effect on which centroid is closest to a given row.
    ct=np.ascontiguousarray(c.T)
    offset=.5*np.sum(c*c,axis=1)
    pred=np.empty(x.shape[0],dtype=np.int32)
    for i in range(0,x.shape[0],BATCH):
        scores=x[i:i+BATCH]@ct
        scores-=offset
        pred[i:i+BATCH]=scores.argmax(axis=1)
    return pred


def lloyd(x,weights,initial):
    k=len(initial)
    centers=x[initial]
    if issparse(centers):
        centers=centers.toarray()
    prev=None
    steps=0
    # Empty clusters retain their previous centers. We report how many are used.
    for _ in range(SETTINGS['iterations']):
        pred=assign(x,centers)
        if prev is not None and np.array_equal(pred,prev):
            return pred,steps
        membership=csr_matrix((weights,(pred,np.arange(len(weights)))),shape=(k,len(weights)))
        mass=np.asarray(membership.sum(axis=1)).ravel()
        occupied=mass>0
        sums=membership@x
        if issparse(sums):
            sums=sums.toarray()
        centers[occupied]=sums[occupied]/mass[occupied,None]
        steps+=1
        prev=pred
    return assign(x,centers),steps


def run(n,trials):
    d=dict(np.load(WORK/f'{n}-split.npz'))
    test=d['test']
    _,first,inverse,counts=np.unique(d['groups'][test],return_index=True,return_inverse=True,return_counts=True)
    weights=counts.astype(np.float32)
    assert weights.sum()==len(test)
    x,alt=transform(n,test[first])
    for trial in trials:
        seed=42 if trial in ('primary','repeat') else int(trial)
        start=time.time()
        out=np.empty((len(SIZES[n]),3,len(test)),dtype=np.int16)
        info=dict(settings=SETTINGS,steps=[],seed=seed,trial=trial,code_sha256=sha(Path(__file__)),
                  features_sha256=sha(WORK/f'{n}.npy'),split_sha256=sha(WORK/f'{n}-split.npz'),
                  job=os.environ.get('SLURM_JOB_ID'))
        for j,k in enumerate(SIZES[n]):
            rng=np.random.default_rng(seed)
            initial=rng.choice(len(first),k,replace=False)
            main,m_steps=lloyd(x,weights,initial)
            # Permute fitted assignments between groups. Keep duplicate queries together.
            shuffled=rng.permutation(main)
            other,a_steps=lloyd(alt,weights,initial)
            out[j]=np.array([main,shuffled,other])[:,inverse]
            info['steps'].append([m_steps,a_steps])
        base=WORK/f'{n}-clustering-{trial}'
        np.savez(base,ids=d['ids'][test],y=d['y'][test],roots=d['roots'][test],pred=out)
        base.with_suffix('.json').write_text(json.dumps(info))
        print(n,trial,'complete',round(time.time()-start,2),flush=True)


if __name__=='__main__':
    for n in map(int,sys.argv[1:]):
        run(n,os.environ.get('TRIALS','primary repeat 17 29 43').split())
