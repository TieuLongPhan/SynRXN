"""Batched fitting interfaces for the sparse fingerprint design."""
import ctypes as c
import os
import subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import sparse
from features import HERE, check, sha, cache, encode, ENDPOINTS, partition

JOBS=int(os.getenv("S4_WORKERS","5"))
P=c.c_void_p
I=c.c_int
D=c.c_double


def ptr(a):
    check(a.flags.c_contiguous,"Bad native layout")
    return a.ctypes.data_as(P)


def ints(a):
    return np.ascontiguousarray(a,dtype=np.int32)


@lru_cache(None)
def kernels():
    source=HERE/"kernels.cpp"
    lib=Path("kernels-"+sha(source)[:14]+".so").resolve()
    if not lib.exists():
        tmp=lib.with_suffix("."+str(os.getpid())+".tmp")
        subprocess.run([os.getenv("CXX","c++"),"-O3","-std=c++17","-pthread","-shared","-fPIC",
                        "-march=native",str(source),"-o",str(tmp)],check=True)
        tmp.replace(lib)
    mod=c.CDLL(str(lib))
    mod.grow.argtypes=[I]*5+[P]*7+[D,I,I,I,I,I,P]
    mod.grow.restype=P
    mod.forest_predict.argtypes=[P,I,I,I,P,P,P,P,I]
    mod.forest_predict.restype=None
    mod.free_forest.argtypes=[P]
    mod.free_forest.restype=None
    return mod


class Predictor:
    def __init__(self,design,model):
        self.design=design
        self.model=model

    def __call__(self,idx):
        idx=ints(idx)
        z=self.design
        out=np.empty(len(idx))
        z.mod.forest_predict(self.model,len(idx),z.bits.shape[1],z.bins.shape[1],
                             ptr(idx),ptr(z.bins),ptr(z.bits),ptr(out),JOBS)
        return out

    def __del__(self):
        if hasattr(self,"model") and self.model:
            self.design.mod.free_forest(self.model)


class Forest:
    def __init__(self,d):
        self.mod=kernels()
        self.tr=ints(d["tr"])
        self.y=np.ascontiguousarray(d["y"][self.tr],np.float64)
        self.w=np.ascontiguousarray(d["w"],np.float64)
        full=sparse.hstack([d["x"],d["z"]],format="csr")
        train=full[self.tr]
        hi=train.max(axis=0).toarray().ravel()
        lo=train.min(axis=0).toarray().ravel()
        keep=hi!=lo
        flag=(full.data!=1.) & (full.data!=0.)
        numeric=np.zeros(full.shape[1],bool)
        numeric[full.indices[flag]]=True
        mat=full[:,keep & ~numeric].astype(np.uint8)
        mat.eliminate_zeros()
        self.bits=np.ascontiguousarray(mat.toarray())
        job=d["info"]["job"]
        raw=cache("bh_context" if job=="bh" else "source" if job=="row" else job)
        blocks=[(*item,True) for item in d["ep"].items()]+[(*item,False) for item in raw.items()]
        alltrain=partition(job,d["info"]["fold"],d["meta"])[0]
        begin=offset=0
        ids=[]
        rows=[]
        selected=np.flatnonzero(keep & ~numeric)
        for k,item,endpoint in blocks:
            width=2048 if endpoint else encode({k:item},alltrain,len(full.indptr)-1)[0].shape[1]
            lo,hi=np.searchsorted(selected,[begin,begin+width])
            begin+=width
            if lo==hi:
                continue
            code=item[1]
            _,first=np.unique(code,return_index=True)
            block=mat[first,lo:hi].tocoo()
            rows.append((block.row+offset,block.col+lo))
            ids.append(code+offset)
            offset+=len(first)
        check(begin==full.shape[1],"Field boundaries")
        self.codes=ints(np.stack(ids,axis=1))
        a,b=(np.concatenate(v) for v in zip(*rows))
        values=sparse.csr_matrix((np.ones(len(a),np.uint8),(a,b)),shape=(offset,mat.shape[1]))
        self.cols=ints(values.indices)
        self.ptr=ints(values.indptr)
        check(self.bits.size<2**31,"Matrix offset overflow")
        numbers=full[:,keep & numeric].toarray()
        self.bins=np.zeros(numbers.shape,np.uint16)
        self.stride=1
        for i,v in enumerate(numbers.T):
            bins=np.unique(v[self.tr])
            check(len(bins)<65535,"Too many bins")
            mid=(bins[:-1].astype(float)+bins[1:])/2
            self.bins[:,i]=np.searchsorted(mid,v)
            self.stride=max(self.stride,len(bins))
        check(np.isfinite(self.y).all() and np.all(self.w>0),"Invalid training data")

    def fit(self,config,seed,trees=500):
        leaf,fraction=config
        model=self.mod.grow(len(self.tr),self.bits.shape[1],self.bins.shape[1],self.stride,leaf,
                           *map(ptr,(self.ptr,self.cols,self.tr,self.bins,self.bits,self.y,self.w)),
                           fraction,trees,seed,JOBS,self.codes.shape[1],len(self.ptr)-1,ptr(self.codes))
        return Predictor(self,model)

