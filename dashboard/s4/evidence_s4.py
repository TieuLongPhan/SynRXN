"""Integrity and coverage checks shared by the private and portable reports."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent


def require(condition,message):
    if not condition:
        raise ValueError(message)


def hashes():
    # Only the nearest-neighbor dispatch changed after three workers had started.
    # Reconstruct the earlier bytes so recorded hashes can be checked in a clean checkout.
    current=(HERE/"experiment.py").read_text()
    previous=re.sub(r'        if model=="knn":.*?runner=fast.Forest\(d\)',
                    '        runner=fast.Forest(d) if model=="forest" else fast.Neighbors(d)',
                    current,flags=re.S)
    return [hashlib.sha256(code.encode()).hexdigest() for code in (previous,current)]


def check_code(model,code):
    required={"features.py","experiment.py","prepare.py"}
    if model in ("forest","knn"):
        required.update(["fast.py","kernels.cpp"])
    if model=="knn":
        required.update(["neighbors.cpp","neighbor_model.py"])
    if model=="mpnn":
        required.add("neural.py")
    require(set(code)==required,"Incomplete model code provenance")
    for name,digest in code.items():
        actual=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
        old=(name=="experiment.py" and model!="knn" and digest==hashes()[0])
        require(actual==digest or old,"Code mismatch "+name)


def cross_family(rows):
    """One vote per task. Separate the original units and all qualification labels."""
    groups=defaultdict(list)
    for r in rows:
        if r["stage"]=="Compared":
            groups[r["family"]].append(r)
    out=[]
    for key,items in sorted(groups.items()):
        a=sum(r["versus_control"]=="ahead" for r in items)
        b=sum(r["versus_other"]=="ahead" for r in items)
        both=sum(r["versus_control"]==r["versus_other"]=="ahead" for r in items)
        lost=sum(r["versus_control"]=="ahead" and r["versus_other"]=="behind" for r in items)
        positive=sum(all(s["interval"] and s["interval"][0]>0 for s in r["endpoints"]) for r in items)
        negative=sum(all(s["interval"] and s["interval"][1]<0 for s in r["endpoints"]) for r in items)
        out.append(dict(family=key,tasks=len(items),tables=len({r["id"].split("-")[0] for r in items}),
                        ahead_control=a,ahead_other=b,ahead_both=both,ahead_control_behind_other=lost,
                        incomplete_intervals=sum(any(not s["interval"] for s in r["endpoints"]) for r in items),
                        positive_intervals=positive,negative_intervals=negative))
    return out


def failures(job,meta):
    """Recompute bad molecular slots directly from the cached strings for every input row."""
    from features import cache
    import numpy as np
    bh=job=="bh"
    blocks=[cache("bh_endpoints" if bh else "endpoints"),
            cache("bh_context" if bh else "source" if job=="row" else job)]
    reasons=defaultdict(list)
    for endpoint,block in zip([True,False],blocks):
        for k,raw in block.items():
            if raw[0]!="mol":
                continue
            _,ids,labels,names,_=raw
            valid=np.array([name is not None and (bool(name) or not endpoint) for name in names])
            for idx in np.flatnonzero(~valid[ids]):
                reasons[idx].append(k+("_invalid" if labels[ids[idx]] else "_missing"))
    mask=np.zeros(len(meta["y"]),bool)
    mask[list(reasons)]=True
    ledger=[dict(row=int(i),id=str(meta["sample_id"][i]),reasons=v) for i,v in sorted(reasons.items())]
    path=Path("failures")
    path.mkdir(exist_ok=True)
    content="".join(json.dumps(r)+"\n" for r in ledger).encode()
    (path/(job+".jsonl")).write_bytes(content)
    return mask,dict(rows=len(ledger),by_field=dict(Counter(k for r in ledger for k in r["reasons"])),
                     proof=hashlib.sha256(content).hexdigest())


def example():
    """First informative pre-AL panel in the fixed substrate order, first paired start."""
    from bridge import S3,run_paths,frozen_curve
    import numpy as np
    import pyarrow.parquet as pq
    frame=pq.read_table(S3/"work/minot.parquet").to_pandas()
    frame=frame[frame.source_table==56].reset_index(drop=True)
    groups=frame.substrate_group.to_numpy()
    y=100*frame.conversion_fraction.to_numpy()
    g=next(z for z in sorted(set(groups)) if np.ptp(y[groups==z])>0)
    idx=np.flatnonzero(groups==g)
    trial=json.loads(run_paths(S3)["56-sequential_optimization"].read_text())["trials"][g][0]
    starts=np.searchsorted(idx,trial["control"]["picks"][:2])
    actual=y[idx]
    result={}
    with np.load("matched-56.npz") as data:
        require(np.array_equal(data["ids"],frame.record_id.to_numpy(str)),"Unmatched example")
        for k in ("mlp","ridge","morgan"):
            pred=data[k][idx]
            curve=frozen_curve(actual,pred,starts)
            eligible=np.setdiff1d(np.arange(len(idx)),starts)
            best=eligible[pred[eligible]==pred[eligible].max()]
            result[k]=dict(curve=curve.tolist(),first=(best+1).tolist(),estimated=float(pred[best[0]]),
                           measured=actual[best].tolist())
    return dict(table=56,group_hash=hashlib.sha256(str(g).encode()).hexdigest(),
                count=len(idx),best=float(max(actual)),best_positions=(np.flatnonzero(actual==max(actual))+1).tolist(),
                start=(starts+1).tolist(),measured=actual[starts].tolist(),methods=result)


def panel_example(meta,tab):
    """Reproducible illustration independent of which method performed better."""
    import numpy as np
    from experiment import folder
    pred=np.full(len(meta["y"]),np.nan)
    fail=np.zeros(len(pred),bool)
    for fold in range(5):
        with np.load(folder("source",fold,"ridge")/"test.npz") as z:
            pred[z["idx"]]=z["seed17"]
            fail[z["idx"]]=z["fallback"]
    ids=tab["ids"]
    cells=np.bincount(ids)
    p=np.bincount(ids,weights=pred)/cells
    invalid=np.bincount(ids,weights=fail)>0
    for ix in tab["order"]:
        if np.ptp(tab["truth"][ix])==0 or invalid[ix].any() or cells[ix].max()==1:
            continue
        first=tab["first"][ix[0]]
        y=tab["truth"][ix]
        ranks=np.argsort(-p[ix],kind="stable")
        return dict(panel=str(meta["panel_id"][first]),fold=int(meta["outer_fold"][first]),
                    candidates=len(ix),rows=int(cells[ix].sum()),best=float(y.max()),
                    regret=float(y.max()-y[p[ix]==p[ix].max()].mean()),
                    choices=[dict(candidate=int(i)+1,rows=int(cells[ix[i]]),prediction=float(p[ix[i]]),
                                  measured=float(y[i]),chosen=bool(p[ix[i]]==max(p[ix])),
                                  measurements=meta["y"][ids==ix[i]].tolist()) for i in ranks])
    raise ValueError("Missing example panel")
