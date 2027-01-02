"""Deterministic split manifests. Pair both available views before withholding overlaps."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from features16 import read,sha,source,COUNT,WORK


LEVELS={72:('ec1','ec2','ec3'),75:('label_0','label_1','label_2')}
SIZES={72:(8,63,176),73:(50,),74:(50,),75:(143,356,680),76:(1000,),77:(1000,),78:(10,),79:(10,)}
TWIN={73:74,74:73,76:77,77:76,78:79,79:78}


def endpoints(s):
    return '>>'.join('.'.join(sorted(x.split('.'))) for x in s.split('>>'))


def manifest(n):
    m=COUNT[n]
    parent=np.arange(m,dtype=np.int32)
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=int(parent[i])
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:
            parent[max(a,b)]=min(a,b)

    by_id={}
    held=np.zeros(m,dtype=bool)
    target=np.empty((m,len(SIZES[n])),dtype=np.int32)
    levels=LEVELS.get(n,('label',))
    groups=np.empty(m,dtype=np.int32)
    for view in [n]+([TWIN[n]] if n in TWIN else []):
        lookup={}
        visited=np.zeros(m,dtype=bool)
        for idx,row in enumerate(read(view)):
            key=hashlib.blake2b(endpoints(row['rxn']).encode(),digest_size=16).digest()
            is_test=row['split']=='test' if view!=75 else key[0]<51
            y=[int(row[v]) for v in levels]
            if view==n:
                by_id[row.get('split','')+':'+row['r_id']]=i=idx
                target[i]=y
                held[i]=is_test
                groups[i]=lookup.setdefault(key,i)
            else:
                i=by_id[row.get('split','')+':'+row['r_id']]
                assert np.array_equal(y,target[i]) and is_test==held[i]
            assert not visited[i]
            visited[i]=True
            union(i,lookup.setdefault(key,i))
        assert visited.all()
    assert len(by_id)==m and (target>=0).all() and (target<np.array(SIZES[n])).all()
    roots=np.array([find(i) for i in range(m)],dtype=np.int32)
    test_group=np.zeros(m,dtype=bool)
    test_group[roots[held]]=True
    duplicate=test_group[roots]&~held
    # Reserve a deterministic 10% of remaining groups solely for MLP early stopping.
    val_group=np.array([hashlib.sha256(('split:'+x).encode()).digest()[0]<26 for x in by_id])
    valid=~test_group[roots]&val_group[roots]
    train=~(test_group[roots]|valid)
    assert (held.astype(int)+duplicate+train+valid==1).all()
    assert not set(roots[train]) & set(roots[valid])
    ids=np.array(list(by_id),dtype='S')
    assert len(set(ids))==len(ids)
    return dict(ids=ids,y=target,groups=groups,roots=roots,train=np.flatnonzero(train),
                valid=np.flatnonzero(valid),test=np.flatnonzero(held),overlap=np.flatnonzero(duplicate))


def prepare(n):
    p=WORK/f"{n}-split.npz"
    d=manifest(n)
    np.savez(p,**d)
    print(n,{k:len(v) for k,v in d.items()},'unique test queries',len(np.unique(d['groups'][d['test']])),flush=True)


if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    for n in map(int,sys.argv[1:]):
        prepare(n)
