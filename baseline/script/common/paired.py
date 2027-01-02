"""Descriptive paired uncertainty for the pre-existing S3 test populations.

Use the same sampled groups for all methods. Never average different endpoints.
"""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import hashlib
import numpy as np

DRAWS = 2000
MIN_GROUPS = 10


def group_ids(groups):
    mapping = {}
    indices = np.array([mapping.setdefault(g,len(mapping)) for g in groups], dtype=np.int32)
    return indices, len(mapping)


def bootstrap(indices, n, statistics, key):
    """Recompute all three scores from per-group numerators and denominators."""
    data = np.array(statistics, dtype=np.float64)
    if data.shape != (len(indices), 3, 2) or not np.isfinite(data).all():
        raise ValueError("Invalid paired sufficient statistics")
    compact = np.zeros((n,3,2),dtype=np.float64)
    np.add.at(compact,indices,data)
    def ratio(v):
        if np.any(v[...,1] <= 0):
            raise ValueError("Missing score denominator")
        return v[...,0]/v[...,1]
    actual = ratio(compact.sum(0))
    if n < MIN_GROUPS:
        return actual,None
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"big")
    rng = np.random.default_rng(seed)
    draws = np.empty((DRAWS,3))
    # Limit memory even for fifty thousand independent tests.
    batch = max(1,min(200,250000//n))
    for i in range(0,DRAWS,batch):
        idx = rng.integers(n,size=(min(batch,DRAWS-i),n))
        draws[i:i+batch] = ratio(compact[idx].sum(axis=1))
    return actual,draws


def paired(key, label, groups, values, unit, higher=False, ratio=False, basis="released targets"):
    idx,n = group_ids(groups)
    if not n:
        raise ValueError("No groups")
    stats = np.asarray(values,dtype=np.float64)
    if not ratio:
        stats = np.stack((stats,np.ones_like(stats)),axis=-1)
    point, draws = bootstrap(idx,n,stats,key+"/"+label)
    return summarize(key,label,unit,n,len(idx),point,draws,higher,basis)


def summarize(key,label,unit,n,items,point,draws,higher,basis):
    sign = 1 if higher else -1
    result = dict(id=key,label=label,grouping=unit,groups=n,items=items,basis=basis,
                  scores=list(map(float,point)),replicates=0 if draws is None else len(draws))
    for j,k in enumerate(("control","alternative"),1):
        result[k] = dict(gain=float(sign*(point[0]-point[j])),interval=None)
        if draws is not None:
            diff = sign*(draws[:,0]-draws[:,j])
            result[k]["interval"] = np.quantile(diff,[.025,.975]).tolist()
    return result


def average_precision(labels, methods, groups, key):
    """Group bootstrap with non-interpolated precision and tied score blocks."""
    idx,n = group_ids(groups)
    y = np.asarray(labels,dtype=int)
    if not np.isin(y,[0,1]).all() or np.unique(y).size!=2:
        raise ValueError("Nonbinary or single-class population")
    valid = []
    for v in methods:
        v = np.asarray(v)
        order = np.argsort(-v,kind="stable")
        last = np.r_[np.flatnonzero(np.diff(v[order])),len(y)-1]
        valid.append((order,last))
    def score(weights):
        pos = float(weights@y)
        if pos==0 or pos==weights.sum():
            return [np.nan]*3
        out = []
        for order,last in valid:
            tp = np.cumsum((weights*y)[order])[last]
            seen = np.cumsum(weights[order])[last]
            out.append(np.sum(np.diff(np.r_[0,tp])*tp/np.maximum(seen,1))/pos)
        return out
    point = np.array(score(np.ones(len(y))))
    if n<MIN_GROUPS:
        return point,None,n
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"big"))
    trials = np.array([score(np.bincount(rng.integers(n,size=n),minlength=n)[idx]) for _ in range(DRAWS)])
    trials = trials[np.isfinite(trials).all(axis=1)]
    return point,trials if len(trials)>=.95*DRAWS else None,n
