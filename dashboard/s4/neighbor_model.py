"""Cache fieldwise distances. Distinct recorded training cells receive equal weight."""
import ctypes as c
import os
import subprocess
import numpy as np
from scipy.spatial.distance import cdist
from fast import P,I,ptr,ints
from features import HERE,encode,partition,check,cache,sha
from pathlib import Path

class Neighbors:
    def __init__(self,d):
        file=HERE/"neighbors.cpp"
        lib=Path("neighbors-"+sha(file)[:12]+".so").resolve()
        if not lib.exists():
            subprocess.run([os.getenv("CXX","c++"),"-O3","-std=c++17","-march=native",
                    "-pthread","-fPIC","-shared",str(file),"-o",str(lib)],check=True)
        self.fn=c.CDLL(str(lib)).search
        self.fn.argtypes=[I,I,I,P,P,P,P,P,P,I,P]
        self.fn.restype=None
        tr=d["tr"]
        _,first,idx,count=np.unique(d["cell"][tr],return_index=True,return_inverse=True,return_counts=True)
        self.response=np.bincount(idx,weights=d["y"][tr])/count
        for part in ("x","z"):
            check((d[part][tr]!=d[part][tr[first[idx]]]).nnz==0,"Different inputs in one cell")
        job=d["info"]["job"]
        base=cache("source" if job=="row" else job)
        tr_all=partition(job,d["info"]["fold"],d["meta"])[0]
        codes=[]
        matrices=[]
        for block,endpoint in ((d["ep"],True),(base,False)):
            for k,raw in block.items():
                code=raw[1]
                _,ind=np.unique(code,return_index=True)
                x=encode({k:raw},tr_all,len(code),endpoint)[0][ind].astype(float)
                q=np.array(x.multiply(x).sum(1)).ravel()
                dist=q[:,None]+q[None,:]-2*(x@x.T).toarray()
                matrices.append(np.maximum(dist,0))
                codes.append(code)
        self.size=ints([len(m) for m in matrices])
        self.offset=ints(np.cumsum([0]+[m.size for m in matrices[:-1]]))
        self.lut=np.concatenate([m.ravel() for m in matrices])
        self.inputs=ints(np.column_stack(codes))
        self.train=ints(self.inputs[tr[first]])
        self.outputs={}
        check(len(first)>=10 and len(self.lut)<2**31,"Invalid training size")

    def fit(self,config,seed):
        k,w=config
        def predict(idx):
            key=idx.tobytes()
            if key not in self.outputs:
                query=ints(self.inputs[idx])
                out=np.empty((len(query),8))
                self.fn(len(self.train),len(query),len(self.size),*map(ptr,(self.train,query,
                        self.size,self.offset,self.lut,self.response)),int(os.getenv("S4_NEIGHBORS","2")),ptr(out))
                check(np.isfinite(out).all(),"Missing neighbor")
                self.outputs[key]=out
            return self.outputs[key][:,[1,3,5,10].index(k)*2+int(w==1.)]
        return predict
