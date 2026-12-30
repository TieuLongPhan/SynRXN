"""Exact expected observed ranking under ties, grouped errors and paired resampling."""
from math import comb
from itertools import combinations
from collections import defaultdict
import numpy as np
from prepare import check


def expected_best(y,p,k):
    """Best observed response among top k, marginalizing over uniformly broken ties."""
    k=min(k,len(y))
    check(k>0 and len(p)==len(y) and np.isfinite(p).all() and np.isfinite(y).all(),"Invalid ranking")
    boundary=np.partition(p,-k)[-k]
    sure=y[p>boundary]
    tied=np.sort(y[p==boundary])
    take=k-len(sure)
    floor=sure.max() if len(sure) else -np.inf
    if take==len(tied):
        return max(floor,tied[-1])
    if take==1:
        return np.maximum(tied,floor).mean()
    # For the maximum to have index i, all other drawn candidates must precede it.
    return sum(max(floor,tied[i])*comb(i,take-1)/comb(len(tied),take)
               for i in range(take-1,len(tied)))


def rank(y,p):
    best=y.max()
    return np.array([best-expected_best(y,p,1),best-expected_best(y,p,3),
        100*np.mean(y[p==p.max()]>=best-5)])


def codes(x):
    return np.unique(x,return_inverse=True)[1]


def avg(values,g):
    return np.bincount(g,weights=values)/np.bincount(g)


def group_indices(g):
    order=np.argsort(g,kind="stable")
    return np.split(order,np.flatnonzero(np.diff(g[order]))+1)


def panels(meta):
    ids=codes(meta["cell_id"])
    rows=group_indices(ids)
    first=np.array([i[0] for i in rows])
    response=np.array([np.median(meta["y"][idx]) for idx in rows])
    panel=codes(meta["panel_id"][first])
    groups=codes(meta["component_id"])
    order=[i for i in group_indices(panel) if len(i)>=5]
    actual=np.isin(panel[ids],[panel[i[0]] for i in order])
    check(np.array_equal(actual,meta["ranking_eligible"]),"Candidate eligibility mismatch")
    check(len(order)==429 and all(len(set(groups[first[i]]))==1 for i in order),"Panel coverage")
    return dict(ids=ids,truth=response,order=order,component=np.array([groups[first[i[0]]] for i in order]),
                size=np.array(list(map(len,order))),first=first)


def score(meta,predictions,tab,ranking):
    g=codes(meta["component_id"])
    absolute=np.abs(predictions-meta["y"])
    component=np.stack([avg(row,g) for row in absolute])
    cell=np.stack([avg(row,tab["ids"]) for row in absolute])
    stats=dict(component_mae=component.mean(1),row_mae=absolute.mean(1),
               rmse=np.sqrt((absolute**2).mean(1)),cell_mae=cell.mean(1))
    detail=dict(component=component.mean(0),row=absolute.mean(0))
    if ranking:
        pv=np.stack([avg(row,tab["ids"]) for row in predictions])
        values=np.array([[rank(tab["truth"][ix],v[ix]) for ix in tab["order"]] for v in pv])
        for k,label in enumerate(("regret1","regret3","within5")):
            stats[label]=values[:,:,k].mean(1)
            detail[label]=values[:,:,k].mean(0)
            for group,lo,hi in (("5_9",5,10),("10_24",10,25),("25_49",25,50),("50plus",50,1000000)):
                mask=(tab["size"]>=lo)&(tab["size"]<hi)
                if mask.any():
                    stats[label+"_"+group]=values[:,mask,k].mean(1)
    out={k:float(np.mean(v)) for k,v in stats.items()}
    out["seeds"]=[{k:float(v[i]) for k,v in stats.items()} for i in range(len(predictions))]
    out["families"]={k:float(absolute[:,meta["reaction_class"]==k].mean()) for k in np.unique(meta["reaction_class"])}
    return out,detail


def bootstrap(groups,n,seed=20271223,draws=2000):
    rng=np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(draws)])


def contrast(v,g,weights):
    """Averages use scored units as the denominator, resampling whole dependence groups."""
    m=weights.shape[1]
    s=weights@np.bincount(g,weights=v,minlength=m)
    n=weights@np.bincount(g,minlength=m)
    check(np.all(n>0),"Empty bootstrap draw")
    return float(np.mean(v)),s/n


def band(point,draws):
    return dict(gain=float(point),pointwise=np.quantile(draws,[.025,.975]).tolist())


def simultaneous(primary):
    # All columns use the very same component samples.
    actual=np.array([r[0] for r in primary])
    draws=np.stack([r[1] for r in primary],axis=1)
    std=draws.std(0,ddof=1)
    residual=np.divide(draws-actual,std,out=np.zeros_like(draws),where=std>1e-12)
    factor=float(np.quantile(np.abs(residual).max(1),.95))
    half=factor*std
    return factor,np.column_stack([actual-half,actual+half])


def summarize(meta,details,tab):
    g=codes(meta["component_id"])
    m=g.max()+1
    weights=bootstrap(g,m)
    grp=dict(component=np.arange(m),row=g,regret1=tab["component"])
    models=["knn","ridge","forest","mpnn"]
    combos=[]
    def effect(first,second,kind):
        diff=details[first][kind]-details[second][kind]
        return contrast(diff,grp[kind],weights)
    keys=[(model,kind) for model in models for kind in ("component","regret1")]
    values=[effect(("flat",model),("source",model),kind) for model,kind in keys]
    factor,bounds=simultaneous(values)
    for (model,kind),(point,draws),interval in zip(keys,values,bounds):
        combos.append(dict(model=model,metric=kind,**band(point,draws),simultaneous=interval.tolist(),
                           reference=2 if kind=="component" else 5))
    extra=[]
    for model in models:
        for a,b in (("flat","retained"),("retained","source"),("source","row"),("retained","corrected")):
            if b=="corrected" and model!="ridge":
                continue
            for kind in (("row","component") if b=="row" else ("component","regret1")):
                extra.append(dict(model=model,first=a,second=b,metric=kind,
                                  **band(*effect((a,model),(b,model),kind))))
    pairs=[]
    for a,b in combinations(models,2):
        mae=band(*effect(("source",b),("source",a),"component"))
        regret=band(*effect(("source",b),("source",a),"regret1"))
        pairs.append(dict(a=a,b=b,mae=mae,regret=regret,
                          reversed=bool(mae["gain"]*regret["gain"]<0)))
    controls=[]
    for m,kind in keys:
        controls.append(dict(model=m,metric=kind,**band(*effect(("source","median"),("source",m),kind))))
    return dict(primary=combos,secondary=extra,model_pairs=pairs,critical_value=factor,controls=controls)
