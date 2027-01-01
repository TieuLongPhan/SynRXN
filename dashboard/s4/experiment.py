"""Run one frozen setting at a time. Outer targets are never used for model selection."""
import argparse
from itertools import product
from pathlib import Path
import json
import time
import os
import resource
import traceback
import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge
from features import features, JOBS, sha, check, save, reserve, HERE, PLAN

SEEDS=PLAN["training"]["stochastic_final_seeds"]
GRID={}
for model,key in zip(PLAN["models"][1:],("knn","ridge","forest","mpnn")):
    GRID[key]=list(product(*model["search"].values()))
GRID["median"]=[()]
GPU=os.environ.get("S4_DEVICE","cpu")


def populations():
    for setting in JOBS:
        for f in range(5):
            yield setting,f
    for f in range(3):
        yield "bh",f


def fill(d,idx,p):
    values=np.full(len(idx),d["info"]["median"],float)
    valid=~d["bad"][idx]
    check(len(p)==int(valid.sum()) and np.isfinite(p).all(),"Invalid model outputs")
    values[valid]=p
    return values


def make_loss(d):
    idx=d["va"]
    local=d["component"][idx]
    counts=np.bincount(local)
    weights=1./counts[local] if d["info"]["job"]!="row" else np.ones(len(idx))
    weights/=weights.sum()
    def loss(p):
        return float(weights@np.abs(fill(d,idx,p)-d["y"][idx]))
    return loss


def log(folder,record):
    with (folder/"attempts.jsonl").open("a") as f:
        f.write(json.dumps(record,allow_nan=False)+"\n")


def execute(d,model,folder):
    reserve()
    if (folder/"done.json").exists():
        check(json.loads((folder/"done.json").read_text())["predictions"]==sha(folder/"test.npz"),"Stale result")
        return
    folder.mkdir(parents=True,exist_ok=True)
    info=d["info"]
    loss=make_loss(d)
    actual,valid=[idx[~d["bad"][idx]] for idx in (d["te"],d["va"])]
    x,z,tr=d["x"],d["z"],d["tr"]
    src=[HERE/(name+".py") for name in ("features","experiment","prepare")]
    if model=="mpnn":
        import torch,neural
        torch.set_num_threads(int(os.environ.get("S4_TORCH_THREADS","2")))
        batches=neural.load_batches(d,GPU)
        src.append(HERE/"neural.py")
    if model in ("forest","knn"):
        import fast
        src.extend([HERE/"fast.py",HERE/"kernels.cpp"])
        if model=="knn":
            from neighbor_model import Neighbors
            src.extend([HERE/"neighbors.cpp",HERE/"neighbor_model.py"])
            runner=Neighbors(d)
        else:
            runner=fast.Forest(d)
    if model=="ridge":
        design={weight:sparse.hstack([x,z*weight],format="csr") for weight in (.5,1.)}
    def fit(config,seed):
        if model=="mpnn":
            return neural.train(d,batches,config,seed,loss,GPU)
        if model=="ridge":
            alpha,w=config
            X=design[w]
            estimator=Ridge(alpha=alpha,solver="lsqr",max_iter=300,tol=1e-5)
            estimator.fit(X[tr],d["y"][tr],sample_weight=d["w"])
            predict=lambda idx:estimator.predict(X[idx])
        elif model in ("forest","knn"):
            predict=runner.fit(config,seed)
        else:
            predict=lambda idx:np.full(len(idx),info["median"])
        s=loss(predict(valid))
        check(np.isfinite(s),"Nonfinite validation loss")
        return dict(config=config,seed=seed,validation=s),predict
    def trial(config,seed):
        t=time.monotonic()
        record=dict(config=config,seed=seed)
        try:
            result,artifact=fit(config,seed)
        except Exception:
            log(folder,dict(**record,error=traceback.format_exc()))
            raise
        result["seconds"]=time.monotonic()-t
        log(folder,result)
        print(folder,config,seed,round(result["validation"],5),round(result["seconds"],2),flush=True)
        return result,artifact
    attempts=[]
    best=None
    for config in GRID[model]:
        result,artifact=trial(config,17)
        attempts.append(result)
        if best is None or result["validation"]<best[0]["validation"]:
            best=(result,artifact)
    chosen=best[0]
    save(folder/"choice.json",chosen)
    seeds=SEEDS if model in ("forest","mpnn") and info["job"]!="bh" else [17]
    pred={}
    for seed in seeds:
        result,artifact=best if seed==17 else trial(chosen["config"],seed)
        if seed!=17:
            attempts.append(result)
        if model=="mpnn":
            torch.save(artifact,folder/f"selected-{seed}.pt")
            p=neural.predict(d,chosen["config"],artifact,batches,GPU)
        else:
            p=artifact(actual)
        pred["seed"+str(seed)]=fill(d,d["te"],p)
    np.savez_compressed(folder/"test.npz",idx=d["te"],fallback=d["bad"][d["te"]],**pred)
    save(folder/"done.json",dict(model=model,info=info,selected=chosen,attempts=attempts,seeds=seeds,
         device=GPU if model=="mpnn" else "cpu",predictions=sha(folder/"test.npz"),
         code={p.name:sha(p) for p in src},inputs=sha("encoded/index.json"),
         peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def folder(setting,fold,model):
    return Path("fits")/setting/str(fold)/model


def expected(setting):
    if setting=="bh":
        return ["median","ridge","forest"]
    if setting=="corrected":
        return ["ridge"]
    return list(GRID)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("models",nargs="+",choices=list(GRID))
    cli.add_argument("--settings",nargs="+",default=list(JOBS)+["bh"])
    cli.add_argument("--folds",nargs="+",type=int,default=list(range(5)))
    args=cli.parse_args()
    for setting,f in populations():
        if setting not in args.settings or f not in args.folds:
            continue
        names=[m for m in args.models if m in expected(setting)]
        if not names:
            continue
        d=features(setting,f)
        for model in names:
            execute(d,model,folder(setting,f,model))
