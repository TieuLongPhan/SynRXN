"""Exploratory follow-up to S4. Hold each ridge setting fixed across the two splits.

Run inside the existing S4 work directory. No original predictions or choices change.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge

from audit import load_record
from experiment import GRID, make_loss, fill, folder
from features import features, cache, check, sha, HERE, reserve, save
from scoring import bootstrap, codes, avg, simultaneous

OUT=Path("split-check")
JOBS=("row","source")
MODELS=("knn","ridge","forest","mpnn")


def refit(job,fold):
    reserve()
    d=features(job,fold)
    root=folder(job,fold,"ridge")
    record=json.loads((root/"done.json").read_text())
    check(d["info"]==record["info"] and sha(root/"test.npz")==record["predictions"],"Changed split or test file")
    with np.load(root/"test.npz") as z:
        original=z["seed17"]
    tr,te=d["tr"],d["te"]
    prediction=[]
    loss=make_loss(d)
    indices=[ix[~d["bad"][ix]] for ix in [d["va"],te]]
    for config,attempt in zip(GRID["ridge"],record["attempts"],strict=True):
        reserve()
        alpha,weight=config
        X=sparse.hstack([d["x"],d["z"]*weight],format="csr")
        estimator=Ridge(alpha=alpha,solver="lsqr",max_iter=300,tol=1e-5)
        estimator.fit(X[tr],d["y"][tr],sample_weight=d["w"])
        validation=loss(estimator.predict(X[indices[0]]))
        check(list(config)==attempt["config"] and abs(validation-attempt["validation"])<1e-6,
              "Different validation result")
        values=fill(d,te,estimator.predict(X[indices[1]]))
        if list(config)==record["selected"]["config"]:
            check(np.allclose(values,original,atol=1e-6,rtol=0),"Different selected predictions")
        prediction.append(values)
        print(job,fold,alpha,weight,"validation matched",flush=True)
    OUT.mkdir(exist_ok=True)
    path=OUT/f"{job}-{fold}.npz"
    tmp=path.with_suffix(".pending.npz")
    np.savez_compressed(tmp,idx=te,p=np.stack(prediction),reference=record["predictions"],
                        inputs=sha("encoded/index.json"),validation=sha(root/"attempts.jsonl"))
    tmp.replace(path)


def summarize():
    meta=cache("hi")
    g=codes(meta["component_id"])
    n=int(g.max()+1)
    check(n==285 and len(g)==39354,"Scope changed")
    weights=bootstrap(g,n)
    errors={}
    files={}
    ledger=[]
    masks={}
    for job in JOBS:
        runs={}
        bad=np.zeros(len(g),bool)
        for model in MODELS:
            coverage=np.zeros(len(g),int)
            for fold in range(5):
                ix,p,flag=load_record(job,fold,model,meta,ledger)
                if not fold:
                    runs[model]=np.empty((len(p),len(g)))
                runs[model][:,ix]=p
                coverage[ix]+=1
                if model=="ridge":
                    path=OUT/f"{job}-{fold}.npz"
                    files[path.name]=sha(path)
                    with np.load(path) as z:
                        check(np.array_equal(ix,z["idx"]) and str(z["reference"])==ledger[-1]["saved_predictions"]
                              and str(z["validation"])==ledger[-1]["attempt_sha256"]
                              and str(z["inputs"])==sha("encoded/index.json"),"Stale follow-up")
                        check(z["p"].shape==(8,len(ix)) and np.isfinite(z["p"]).all(),"Incomplete follow-up")
                        check(np.all(z["p"][:,flag]==p[0,flag]),"Changed fallback")
                        selected=GRID["ridge"].index(tuple(ledger[-1]["config"]))
                        check(np.allclose(z["p"][selected],p[0],atol=1e-6,rtol=0),"Selected model changed")
                        for i,pred in enumerate(z["p"]):
                            if not fold:
                                runs[i]=np.empty((1,len(g)))
                            runs[i][0,ix]=pred
                if model==MODELS[0]:
                    bad[ix]=flag
                check(np.array_equal(bad[ix],flag),"Unmatched fallbacks")
            check((coverage==1).all(),"Test membership")
        masks[job]=bad
        errors[job]={k:np.abs(pred-meta["y"]) for k,pred in runs.items()}
    check(np.array_equal(masks["row"],masks["source"]),"Different populations")
    valid=~masks["row"]
    clean=codes(meta["component_id"][valid])
    rows=[]
    for category,keys in [("tuned",MODELS),("fixed",range(8))]:
        contrasts=[]
        for k in keys:
            a,b=[errors[job][k] for job in JOBS]
            def by_group(e):
                return np.stack([avg(s,g) for s in e])
            row,grouped=by_group(a),by_group(b)
            delta=(grouped-row).mean(0)
            contrasts.append((delta.mean(),weights@delta/n))
            leave=(delta.sum()-delta)/(n-1)
            rows.append(dict(kind=category,model=k if category=="tuned" else "ridge",
                       config=[] if category=="tuned" else list(GRID["ridge"][k]),
                       row=float(row.mean()),grouped=float(grouped.mean()),gap=float(delta.mean()),
                       per_record_gap=float((b-a).mean()),valid_gap=float(avg((b-a).mean(0)[valid],clean).mean()),
                       higher=int((delta>1e-6).sum()),tied=int((abs(delta)<=1e-6).sum()),
                       lower=int((delta< -1e-6).sum()),leave_one_out=[float(leave.min()),float(leave.max())],
                       seed_gaps=(grouped-row).mean(1).tolist()))
        _,bounds=simultaneous(contrasts)
        for r,interval in zip(rows[-len(keys):],bounds,strict=True):
            r["interval"]=interval.tolist()
    return dict(source=sha(HERE/"data.js"),predictions=files,rows=len(g),groups=n,
                valid=int(valid.sum()),valid_groups=len(set(clean)),comparisons=rows)


if __name__=="__main__":
    if "--fit" in sys.argv:
        for job in JOBS:
            for f in range(5):
                refit(job,f)
    report=summarize()
    dest=HERE/"split-data.js"
    js="window.SPLIT = "+json.dumps(report,allow_nan=False,indent=2)+";\n"
    if "--write" in sys.argv:
        dest.write_text(js)
    else:
        check(dest.read_text()==js,"Follow-up changed")
    print("PASS · all 39,354 test rows, 4 selected models and 8 matched ridge settings")
