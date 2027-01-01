"""Cross-family comparisons and fixed five-observation Minot replays on held-out substrates."""
from collections import Counter
import csv
from functools import lru_cache
import json
from pathlib import Path
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import Ridge
from minot_benchmark import screening_rows,BLOCKS
from prepare import HERE,sha,save,check
from report import run_paths
from screens import folds,labels,ranking
from policies import replay
from scoring import expected_best

S3=Path(os.environ.get("S3_RUNS","../s3"))
MORGAN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=512,includeChirality=True)


@lru_cache(None)
def fingerprint(s):
    mol=Chem.MolFromSmiles(s)
    if mol is None:
        return None
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return MORGAN.GetFingerprintAsNumPy(mol)


def s3_matrix():
    path=HERE.parent/"s3/data.js"
    matrix=json.loads(path.read_text().removeprefix("window.S3 = ").rstrip(";\n"))
    check(len(matrix)==63,"S3 changed")
    rows=[]
    for row in matrix:
        signs=[]
        for s in row["scores"]:
            check(not s["replication"]["changed_order"],"Repeat changed")
            signs.append(np.sign(s["paired"]["alternative"]["gain"]))
        result="ahead" if min(signs)>0 else "behind" if max(signs)<0 else "mixed"
        rows.append(dict(id=row["id"],family=row["family"],task=row["name"],dataset=row["dataset"],
            stage=row["stage"],versus_control=row["outcome"].lower(),versus_other=result,
            primary=row["method"],other=row["scores"][0]["other"],unit=row["unit"],
            endpoints=[dict(name=s["label"],primary=s["model"],control=s["control"],other=s["alt"],
                        gain=s["paired"]["alternative"]["gain"],interval=s["paired"]["alternative"]["interval"])
                       for s in row["scores"]]))
    return dict(source_hash=sha(path),rows=rows)


def record_curve(trial,idx,y):
    curves={}
    for method in ("model","greedy","control"):
        picks=trial[method]["picks"]
        check(len(set(picks))==len(picks)==5 and set(picks)<=set(idx),"Panel picks")
        check(picks[:2]==trial["control"]["picks"][:2],"Different starts")
        curve=y[idx].max()-np.maximum.accumulate(y[picks])
        check(np.allclose(curve,trial[method]["curve"],atol=1e-8),"Changed history")
        curves[method]=curve
    return curves


def frozen_curve(values,scores,start):
    """Two common initial observations, then take top predictions ignoring observed outcomes."""
    remaining=np.ones(len(values),bool)
    remaining[start]=False
    observed=np.maximum.accumulate(values[start])
    rest=np.maximum(values[remaining],observed[-1])
    result=list(observed)+[expected_best(rest,scores[remaining],k) for k in (1,2,3)]
    return values.max()-np.array(result)


def paired_panels(panels,number):
    rng=np.random.default_rng(20271223+number)
    draws=rng.integers(len(panels),size=(2000,len(panels)))
    def stats(values):
        x=np.array(values)
        return dict(mean=float(x.mean()),interval=np.quantile(x[draws].mean(1),[.025,.975]).tolist())
    methods=list(panels[0]["mae"])
    results={}
    for m in methods:
        mae=stats([v["mae"][m] for v in panels])
        regret=stats([v["top"][m] for v in panels])
        results[m]=dict(mae=mae,regret=regret)
    curves={}
    for m in panels[0]["curves"]:
        arr=np.stack([v["curves"][m] for v in panels])
        gain=stats([v["curves"]["control"][-1]-v["curves"][m][-1] for v in panels])
        curves[m]=dict(mean=arr.mean(0).tolist(),vs_random=gain)
    contrasts=[]
    for a,b in (("mlp","ridge"),("morgan","ridge")):
        contrasts.append(dict(a=a,b=b,mae=stats([v["mae"][b]-v["mae"][a] for v in panels]),
                    regret=stats([v["top"][b]-v["top"][a] for v in panels]),
                    after5=stats([v["curves"][b][-1]-v["curves"][a][-1] for v in panels])))
    return dict(table=number,rows=sum(v["size"] for v in panels),groups=len(panels),
                informative=sum(v["informative"] for v in panels),methods=results,curves=curves,paired=contrasts)


def recipe_check(number,frame,y,groups,pred,record):
    """Reconcile S3 recipe ranking with the S4 per-well analysis."""
    refs=labels(number)
    recipes=[refs[k][1] for k in frame.record_id]
    values,panels,skipped=ranking(number,np.arange(len(y)),groups,recipes,y,
                                  {"model":pred["mlp"],"ridge":pred["ridge"]})
    check(all(np.isclose(values[k],v) for k,v in record["scores"].items()),"S3 recipe score drift")
    check(len(panels)+len(skipped)==len(set(groups)),"Missed substrate")
    return dict(wells=len(y),unique=len(set(zip(groups,recipes))),scored=len(panels),
                excluded=len(skipped),network=values["model"],ridge=values["ridge"],random=values["control"])


def run():
    matrix=s3_matrix()
    raw,_,literature=screening_rows()
    ledger={r["record_id"]:r for r in raw}
    path=S3/"work/minot.parquet"
    data=pq.read_table(path)
    excluded=json.loads(data.schema.metadata[b"excluded_parser_rows"])
    check(len(excluded)==24 and len(set(excluded))==24,"Parser exclusions")
    df=data.to_pandas()
    check(set(ledger)==set(df.record_id)|set(excluded) and len(df)==5968 and
          df.record_id.is_unique and df.substrate_group.nunique()==93,"Minot population mismatch")
    for row in df.to_dict("records"):
        check(all(row[k]==v for k,v in ledger[row["record_id"]].items()),"Source input changed")
    paths=run_paths(S3)
    report=[]
    proof={"Minot":sha(path)}
    for number in (56,53,54,55):
        frame=df[df.source_table==number].reset_index(drop=True)
        key=str(number)+"-condition_ranking"
        p=paths[key]
        record=json.loads(p.read_text())
        archive=p.with_suffix(".csv")
        check(sha(archive)==record["predictions_sha256"],"Changed S3 predictions")
        seq=str(number)+"-sequential_optimization"
        sequential=json.loads(paths[seq].read_text())
        for item in (key,seq):
            r=next(z for z in json.loads((HERE.parent/"s3/data.js").read_text()[12:-2]) if z["id"]==item)
            proof[item]=sha(paths[item])
            check(proof[item]==r["scores"][0]["paired"]["evidence"][item+".json"],"Wrong S3 evidence")
        scores=pd.read_csv(archive,index_col="record_id",float_precision="round_trip").loc[frame.record_id]
        y=100*frame.conversion_fraction.to_numpy()
        groups=frame.substrate_group.to_numpy()
        # S3 ranking stores network outputs as fractions and ridge as percentage points.
        pred={"mlp":100*scores.model.to_numpy(),"ridge":scores.ridge.to_numpy()}
        blocks=[[fingerprint(r[k]) for k in BLOCKS] for r in frame.to_dict("records")]
        check(all(a is not None for v in blocks for a in v),"Unparsable Morgan input")
        x=np.array([np.concatenate(row) for row in blocks],dtype=np.float32)
        wl=np.unpackbits(np.frombuffer(b"".join(frame.wl_bits),np.uint8).reshape(len(frame),256),axis=1)
        pred["morgan"]=np.full(len(frame),np.nan)
        pred["median"]=np.full(len(frame),np.nan)
        for fold,(tr,va,te) in folds(number,frame.assign(group_id=groups)):
            check(not (set(groups[tr])&set(groups[te])) and not (set(groups[va])&set(groups[te])),"Substrate leak")
            check(record["folds"][fold]==dict(train=len(tr),validation=len(va),test=len(te)),"Changed fold")
            import torch
            from torch import nn
            torch.set_num_threads(1)
            info=record["fits"][fold]
            file=p.parent/f"ranking-{number}-{fold}-{info['seed']}.pt"
            check(sha(file)==info["checkpoint"],"Changed S3 neural checkpoint")
            state=torch.load(file,map_location="cpu",weights_only=True)
            check(np.isclose(state["mean"],np.mean(y[tr])/100) and
                  np.isclose(state["std"],np.std(y[tr])/100 or 1.),"Network response scale")
            net=nn.Sequential(nn.Linear(wl.shape[1],512),nn.ReLU(),nn.Linear(512,1))
            net.load_state_dict(state["weights"])
            with torch.no_grad():
                z=net.eval()(torch.tensor(wl[te],dtype=torch.float32)).flatten().numpy().astype(float)
            rebuilt=100*(z*state["std"]+state["mean"])
            check(np.allclose(rebuilt,pred["mlp"][te],atol=1e-5,rtol=1e-6),"Neural replay or units")
            for name,features in (("ridge",wl),("morgan",x)):
                fitted=Ridge(alpha=10,solver="lsqr").fit(features[tr],y[tr]).predict(features[te])
                if name=="ridge":
                    check(np.allclose(pred[name][te],fitted,rtol=1e-6,atol=1e-5),"Original ridge mismatch")
                else:
                    pred[name][te]=fitted
            pred["median"][te]=np.median(y[tr])
        check(all(np.isfinite(v).all() for v in pred.values()),"Missing prediction")
        panels=[]
        for g in sorted(set(groups)):
            idx=np.flatnonzero(groups==g)
            trials=sequential["trials"][g]
            check(len(trials)==20,"Unpaired budget")
            outcomes=[]
            features=np.column_stack([np.ones(len(idx)),wl[idx]]).astype("f")
            features/=np.linalg.norm(features,axis=1,keepdims=True)
            class Kernel:
                def __getitem__(self,picked):
                    return (features[picked] @ features.T).astype(float)
            for seed,t in enumerate(trials,42):
                values=record_curve(t,idx,y)
                for policy in ("model","greedy","control"):
                    _,picks=replay(Kernel(),y[idx],5,2,seed,policy)
                    check(idx[picks].tolist()==t[policy]["picks"],"Adaptive policy replay mismatch")
                starts=np.searchsorted(idx,t["control"]["picks"][:2])
                for method in ("ridge","mlp","morgan"):
                    values[method]=frozen_curve(y[idx],pred[method][idx],starts)
                outcomes.append(values)
            curves={k:np.mean([v[k] for v in outcomes],axis=0) for k in outcomes[0]}
            panels.append(dict(size=len(idx),informative=int(np.ptp(y[idx])>0),
                 mae={k:float(abs(v[idx]-y[idx]).mean()) for k,v in pred.items()},
                 top={k:float(y[idx].max()-expected_best(y[idx],v[idx],1)) for k,v in pred.items()},
                 curves=curves))
        result=paired_panels(panels,number)
        for method in ("greedy","model","control"):
            check(np.isclose(result["curves"][method]["mean"][-1],sequential["scores"][method]),"Wrong replay")
        print(number,result["rows"],result["groups"],result["paired"])
        report.append(result)
        result["varying"]=paired_panels([p for p in panels if p["informative"]],number)
        result["replayed_checkpoints"]=len(record["fits"])
        result["unit"]="percentage points"
        result["recipe_check"]=recipe_check(number,frame,y,groups,pred,record)
        result["replayed_histories"]=len(panels)*20*3
        save(f"panels-{number}.json",[{**v,"curves":{k:p.tolist() for k,p in v["curves"].items()}} for v in panels])
        np.savez_compressed(f"matched-{number}.npz",ids=frame.record_id.to_numpy(str),**pred)
    save("bridge.json",dict(s3=matrix,panels=report,inputs=proof,literature=literature,
          failed=len(excluded),script=sha(Path(__file__)),screening=len(ledger)))


if __name__=="__main__":
    run()
