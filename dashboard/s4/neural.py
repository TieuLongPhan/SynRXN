"""Chemprop molecular encoder from scratch with shared endpoint weights and a condition head."""
from functools import lru_cache
from importlib.metadata import version
import time
import numpy as np
import torch
from torch import nn
from rdkit import Chem
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.data import BatchMolGraph
from chemprop.nn import BondMessagePassing, MeanAggregation
from features import ENDPOINTS, check

check(version("chemprop")=="2.3.1","Unexpected Chemprop")
featurize=SimpleMoleculeMolGraphFeaturizer()


@lru_cache(None)
def graph(name):
    return featurize(Chem.MolFromSmiles(name))


class Project(torch.autograd.Function):
    """Full-batch sparse context multiplication without densifying raw context."""
    @staticmethod
    def forward(ctx, weight, x):
        ctx.mat=x
        ctx.device=weight.device
        return torch.from_numpy(x @ weight.detach().cpu().numpy()).to(ctx.device)

    @staticmethod
    def backward(ctx, grad):
        return torch.from_numpy(ctx.mat.T @ grad.cpu().numpy()).to(ctx.device),None


class Model(nn.Module):
    def __init__(self,width,depth,hidden,dropout):
        super().__init__()
        self.encoder=BondMessagePassing(d_h=hidden,depth=depth,dropout=dropout)
        self.mean=MeanAggregation()
        self.ctx=nn.Parameter(torch.empty(width,48))
        nn.init.normal_(self.ctx,std=.04)
        self.project=nn.Linear(2*hidden,48)
        self.head=nn.Sequential(nn.ReLU(),nn.Dropout(dropout),nn.Linear(48,1))

    def forward(self,graphs,indices,c):
        g=self.mean(self.encoder(graphs),graphs.batch)
        a,b=indices
        w=self.project.weight
        left,right=w.chunk(2,1)
        endpoint=(nn.functional.linear(g,left)[a]+nn.functional.linear(g,right)[b])+self.project.bias
        return self.head(endpoint+Project.apply(self.ctx,c)).flatten()


def pack(d,idx,device):
    names={}
    ids=[]
    for key in ENDPOINTS:
        _,codes,_,smiles,_=d["ep"][key]
        ids.append(torch.tensor([names.setdefault(t,len(names)) for t in smiles[codes[idx]]],device=device))
    g=BatchMolGraph([graph(name) for name in names])
    g.to(device)
    return g,ids,d["z"][idx]


def load_batches(d,device):
    tr,va=d["tr"],d["va"]
    w=d["w"]
    avg=np.average(d["y"][tr],weights=w)
    scale=np.average((d["y"][tr]-avg)**2,weights=w)**.5 or 1.
    good=va[~d["bad"][va]]
    return (pack(d,tr,device),pack(d,good,device),torch.tensor(w,dtype=torch.float32,device=device),
            torch.tensor((d["y"][tr]-avg)/scale,dtype=torch.float32,device=device),avg,scale)


def train(d,batches,config,seed,lossfn,device="cpu",epochs=100):
    torch.manual_seed(seed)
    net=Model(d["z"].shape[1],*config).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=.003,weight_decay=1e-5)
    tr,va,w,y,avg,scale=batches
    best=np.inf
    history=[]
    for epoch in range(epochs):
        net.train()
        opt.zero_grad(set_to_none=True)
        loss=(w*(net(*tr)-y)**2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        net.eval()
        with torch.no_grad():
            p=net(*va).detach().cpu().numpy().astype(float)*scale+avg
        score=lossfn(p)
        check(np.isfinite(score),"Nonfinite validation")
        history.append(float(score))
        if score<best:
            best=score
            chosen=epoch
            state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if epoch-chosen>=15:
            break
    return dict(config=config,seed=seed,history=history,chosen=chosen,validation=best),state


def predict(d,config,state,batches,device):
    net=Model(d["z"].shape[1],*config)
    net.load_state_dict(state)
    net.to(device).eval()
    test=d["te"][~d["bad"][d["te"]]]
    with torch.no_grad():
        return net(*pack(d,test,device)).cpu().numpy().astype(float)*batches[-1]+batches[-2]


if __name__=="__main__":
    import resource
    from features import features
    torch.set_num_threads(3)
    d=features("source",0)
    for device in ("cpu","mps"):
        if device=="mps" and not torch.backends.mps.is_available():
            continue
        batches=load_batches(d,device)
        print("device",device)
        for config in [(2,300,0.),(3,600,.2)]:
            t=time.monotonic()
            run,_=train(d,batches,config,17,lambda p:np.abs(p).mean(),device,4)
            print(config,round((time.monotonic()-t)/4,4),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
