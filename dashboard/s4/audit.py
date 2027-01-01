"""Rebuild the result tables only from complete, matched tests and trial ledgers."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,gzip,json,math,sys
from importlib.metadata import version
import numpy as np

from experiment import GRID,SEEDS,expected,folder
from evidence_s4 import failures,check_code,cross_family,example,panel_example
from features import partition,cache,h,encode,ENDPOINTS,JOBS,BH_NAMES
from prepare import check,sha,save,reserve,verify,HERE,PLAN,PREP
from scoring import panels,score,summarize,contrast,band,bootstrap,codes,avg

ORDER=("median","knn","ridge","forest","mpnn")


def verify_search(model,job,record):
    trials=record["attempts"]
    grid=GRID[model]
    seeds=SEEDS if model in ("forest","mpnn") and job!="bh" else [17]
    check(record["seeds"]==seeds and len(trials)==len(grid)+len(seeds)-1,"Incomplete grid")
    for t,config in zip(trials[:len(grid)],grid,strict=True):
        check(t["config"]==list(config) and t["seed"]==17,"Trial identity")
    best=min(trials[:len(grid)],key=lambda t:t["validation"])
    check(record["selected"]==best,"Not the best validation score")
    for t,s in zip(trials[len(grid):],seeds[1:],strict=True):
        check(t["config"]==best["config"] and t["seed"]==s,"Seed or config mismatch")
    for t in trials:
        check(math.isfinite(t["validation"]) and t["seconds"]>=0,"Invalid trial")
        if model=="mpnn":
            history=t["history"]
            k=history.index(min(history))
            check(k==t["chosen"] and len(history)==min(100,k+16) and min(history)==t["validation"],
                  "Invalid early stopping")
    return best


def load_record(job,f,m,meta,ledger):
    path=folder(job,f,m)
    run=json.loads((path/"done.json").read_text())
    info=run["info"]
    check_code(m,run['code'])
    check((info["job"],info["fold"],run["model"])==(job,f,m),"Misfiled result")
    check(sha(path/"test.npz")==run["predictions"] and run["inputs"]==sha("encoded/index.json"),"Changed predictions or data")
    raw=list(map(json.loads,(path/"attempts.jsonl").read_text().splitlines()))
    check(raw==run["attempts"],"Unreported attempt")
    choice=verify_search(m,job,run)
    check(choice==json.loads((path/"choice.json").read_text()),"Changed selection")
    tr,va,te=partition(job,f,meta)
    cells=meta["cell_id"][tr]
    _,ix,counts=np.unique(cells,return_inverse=True,return_counts=True)
    weights=1./counts[ix]
    cutoff=info["median"]
    lower=np.sum(weights[meta["y"][tr]<cutoff])
    upper=np.sum(weights[meta["y"][tr]>cutoff])
    check(max(lower,upper)<=weights.sum()/2+1e-6 and cutoff in meta["y"][tr],"Wrong fallback")
    check(info["members"]==[h.identity("ids",meta["sample_id"][i].tolist()) for i in (tr,va,te)],
          "Different split membership")
    with np.load(path/"test.npz") as z:
        check(np.array_equal(z["idx"],te),"Missing or reordered rows")
        flag=z["fallback"]
        check(flag.dtype==bool and flag.sum()==info["failed_test"],"Wrong fallback count")
        p=np.stack([z["seed"+str(s)] for s in run["seeds"]])
        check(p.shape==(len(run["seeds"]),len(te)) and np.isfinite(p).all(),"Test coverage")
        check(np.all(p[:,flag]==cutoff),"Wrong test fallback")
        if m=="median":
            check(np.all(p==cutoff),"Control changed")
    checkpoints=[]
    if m=="mpnn":
        checkpoints=[sha(path/f"selected-{s}.pt") for s in SEEDS]
    ledger.append(dict(job=job,fold=f,model=m,seeds=run["seeds"],config=choice["config"],
        validation=choice["validation"],n_trials=len(raw),seconds=sum(t["seconds"] for t in raw),
        training=len(tr),validation_rows=len(va),test=len(te),failed_train=info["failed_train"],
        failed_valid=info["failed_valid"],failed_test=info["failed_test"],denominator=info["members"][2],
        adapter=info["adapter_sha256"],device=run["device"],saved_predictions=run["predictions"],
        checkpoint_hashes=checkpoints,attempt_sha256=sha(path/"attempts.jsonl"),
        code=run["code"],peak_rss=run["peak_rss"]))
    return te,p,flag


def grouped(meta,tab,ledger):
    results=[]
    detail={}
    fallback={}
    masks={}
    categories={}
    for job in JOBS:
        fail,categories[job]=failures(job,meta)
        for m in ORDER:
            if m not in expected(job):
                continue
            allflags=np.zeros(len(meta["y"]),bool)
            seen=np.zeros(len(allflags),int)
            for f in range(5):
                idx,p,flag=load_record(job,f,m,meta,ledger)
                if f==0:
                    full=np.full((len(p),len(allflags)),np.nan)
                check(np.array_equal(flag,fail[idx]),"Different parse failures")
                full[:,idx]=p
                seen[idx]+=1
                allflags[idx]=flag
            check(np.all(seen==1) and np.isfinite(full).all(),"Not exactly one test prediction per seed")
            check(np.array_equal(masks.setdefault(job,allflags),allflags),"Different model fallback masks")
            stats,observations=score(meta,full,tab,job!="row")
            fallback[job]=int(allflags.sum())
            results.append(dict(job=job,model=m,rows=len(seen),fallback=0 if m=="median" else fallback[job],
                outside=int(((full<0)|(full>100)).sum()),**stats))
            detail[job,m]=observations
    check(np.array_equal(masks["source"],masks["row"]),"Diagnostic population drift")
    common=~(masks["source"]|masks["flat"]|masks["retained"])
    g=codes(meta["component_id"][common])
    clean=np.bincount(tab["ids"],weights=~common)==0
    eligible=np.array([clean[i].all() for i in tab["order"]])
    for r in results:
        if r["job"] in ("flat","retained","source"):
            v=detail[r["job"],r["model"]]["row"][common]
            r["common_mae"]=float(avg(v,g).mean())
            r["common_regret1"]=float(detail[r["job"],r["model"]]["regret1"][eligible].mean())
    with (PREP/"panel_cards.csv").open(newline="") as stream:
        cards={p["panel_id"]:p for p in csv.DictReader(stream)}
    check(len(cards)==669 and sum(p["independent_probability_sample"]=="True" for p in cards.values())==200
          and sum(p["separate_targeted_sample"]=="True" for p in cards.values())==60,"Review samples")
    records=[cards[meta["panel_id"][tab["first"][ix[0]]]] for ix in tab["order"]]
    check(all(p["ranking_candidate"]=="True" for p in records),"Review panels")
    known=np.array([bool(p["uv_wavelength_nm"]) for p in records])
    fold=np.array([int(p["outer_fold"]) for p in records])
    masks={"All ranked panels":np.ones(len(fold),bool),"All inputs parsed":eligible,
           "Known wavelength":known,"Unknown wavelength":~known,
           **{f"Fold {f}":fold==f for f in range(5)}}
    # Descriptive follow-up. Keep the original outcomes, folds and selected settings.
    sensitivity=[]
    for model in ORDER[1:]:
        first=detail["flat",model]["regret1"]
        second=detail["source",model]["regret1"]
        for label,mask in masks.items():
            delta=(first-second)[mask]
            wins=int(np.sum(delta>1e-6))
            losses=int(np.sum(delta< -1e-6))
            sensitivity.append(dict(model=model,subset=label,panels=len(delta),
                flat=float(first[mask].mean()),source=float(second[mask].mean()),
                gain=float(delta.mean()),better=wins,tied=len(delta)-wins-losses,worse=losses))
    return dict(records=results,sensitivity=sensitivity,common=int(common.sum()),common_groups=int(g.max()+1),
                common_panels=int(eligible.sum()),fallback=fallback,categories=categories,
                **summarize(meta,detail,tab))


def transfer(meta,ledger):
    report=[]
    failed,_=failures("bh",meta)
    for f,name in enumerate(BH_NAMES):
        tr,va,te=partition("bh",f,meta)
        labels=meta["source"]
        check(set(labels[te])=={name} and name not in labels[tr] and len(set(labels[tr]))==6,"BH source leak")
        check(len(set(meta["reactants"][te])&set(meta["reactants"][tr]))==0,"Shared BH reactants")
        g=codes(meta["component_id"][te])
        cells=codes(meta["cell_id"][te])
        H=bootstrap(g,len(set(g)),20271223+f)
        models={}
        errors={}
        for model in expected("bh"):
            idx,p,flag=load_record("bh",f,model,meta,ledger)
            check(np.array_equal(te,idx),"Transfer mismatch")
            check(np.array_equal(flag,failed[idx]),"Transfer fallback mismatch")
            e=np.abs(meta["y"][te]-p[0])
            errors[model]=avg(e,g)
            models[model]=dict(row_mae=float(e.mean()),rmse=float(np.sqrt((e**2).mean())),
                component_mae=float(errors[model].mean()),cell_mae=float(avg(e,cells).mean()),
                fallback=0 if model=="median" else int(flag.sum()))
        for m in ("ridge","forest"):
            diff=errors["median"]-errors[m]
            models[m]["vs_median"]=band(*contrast(diff,np.arange(len(diff)),H))
        report.append(dict(source=name,groups=len(set(g)),training=len(tr),validation=len(va),rows=len(te),
                    removed=len(labels)-len(tr)-len(va)-len(te),measurements=dict(Counter(meta["yield_measurement_type"][te])),
                    models=models))
    return report


def exposure(meta):
    result={}
    for job in ("source","row"):
        detail=[]
        for f in range(5):
            tr,va,te=partition(job,f,meta)
            counts={}
            for k in h.RELATIONS+["component_id","cell_id"]:
                values=set(meta[k][tr])-{""}
                counts[k]=sum(i in values for i in meta[k][te])
            detail.append(dict(fold=f,test=len(te),training=len(tr),validation=len(va),shared=counts))
            if job=="source":
                check(not any(counts.values()),"Grouped leakage")
        result[job]=detail
    return result


def write_csv(rows,name):
    path=HERE/name
    with path.with_suffix(".tmp").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    path.with_suffix(".tmp").replace(path)


def report():
    reserve()
    verify()
    summary=json.loads((PREP/"audit.json").read_text())
    bridge=json.loads(Path("bridge.json").read_text())
    check(sha(HERE.parent/"s3/data.js")==bridge["s3"]["source_hash"] and
          bridge["script"]==sha(HERE/"bridge.py"),"S3 bridge stale")
    index=json.loads(Path("encoded/index.json").read_text())
    check(index["adapter"]==sha(HERE/"features.py") and index["frozen"]==sha("frozen.json"),"Stale inputs")
    check(all(sha(Path("encoded")/(k+".pkl"))==v for k,v in index["hashes"].items()),"Cache mismatch")
    bridge["families"]=cross_family(bridge["s3"]["rows"])
    bridge["example"]=example()
    meta=cache("hi")
    tab=panels(meta)
    ledger=[]
    results=grouped(meta,tab,ledger)
    bh=transfer(cache("bh"),ledger)
    check(len(ledger)==114,"Missing jobs")
    replay=json.loads(Path("replayed.json").read_text())
    check(sha(HERE/"replay.py")==replay["script"],"Stale replay")
    reference={(r["job"],r["fold"],s):(r["saved_predictions"],digest)
               for r in ledger if r["model"]=="mpnn"
               for s,digest in zip(r["seeds"],r["checkpoint_hashes"],strict=True)}
    for r in replay["records"]:
        key=r["job"],r["fold"],r["seed"]
        check(reference.pop(key)==(r["predictions"],r["checkpoint"]),"Replay uses different model")
        check(r["max_difference"]<.01 and r["validation_difference"]<.01,"Model replay drift")
    check(not reference,"Missing replays")
    check(sum(r["n_trials"] for r in ledger if r["model"]!="median")==808,"Missing trials")
    return dict(protocol=PLAN["version"],replay=replay,inputs=json.loads(Path("frozen.json").read_text()),
        audit=summary,encoding=json.loads(Path("encoded/index.json").read_text()),
        exposure=exposure(meta),panel_sizes=list(map(int,tab["size"])),
        panel=panel_example(meta,tab),groups_with_panels=len(set(tab["component"])),results=results,bh=bh,
        bridge=bridge,ledger=ledger,versions={p:version(p) for p in
        ("scikit-learn","torch","chemprop","numpy","scipy","rdkit","pandas","pyarrow")})


def publish(data):
    save("checked.json",data)
    write_csv(data["results"]["records"],"hiTea.csv")
    write_csv(data["results"]["primary"],"contrasts.csv")
    write_csv(data["ledger"],"runs.csv")
    write_csv(data["results"]["sensitivity"],"panels.csv")
    write_csv(data["bridge"]["families"],"families.csv")
    trials=[]
    for r in data["ledger"]:
        path=folder(r["job"],r["fold"],r["model"])
        for i,t in enumerate(map(json.loads,(path/"attempts.jsonl").read_text().splitlines())):
            trials.append(dict(job=r["job"],fold=r["fold"],model=r["model"],trial=i+1,
                          selected=t["config"]==r["config"],**t))
    write_csv(trials,"trials.csv")
    write_csv([dict(table=v["table"],rows=v["rows"],substrates=v["groups"],method=m,
                   **{f"pick{i+1}":x for i,x in enumerate(d["mean"])},gain=d["vs_random"]["mean"],
                   interval=d["vs_random"]["interval"]) for v in data["bridge"]["panels"]
               for m,d in v["curves"].items()],"minot.csv")
    write_csv([dict(source=t["source"],rows=t["rows"],groups=t["groups"],method=m,**s)
               for t in data["bh"] for m,s in t["models"].items()],"transfer.csv")
    temp=HERE/"snapshot.tmp"
    temp.write_text("window.S4 = "+json.dumps(data,separators=(",",":"),ensure_ascii=False,allow_nan=False)+";\n")
    temp.replace(HERE/"data.js")


if __name__=="__main__":
    data=report()
    if "--local" in sys.argv:
        save("checked.json",data)
    elif "--write" in sys.argv:
        publish(data)
    else:
        check(json.loads((HERE/"data.js").read_text()[12:-2])==data,"Different dashboard snapshot")
    print("PASS · checked all memberships, model trials, validation choices, saved predictions, uncertainty and source tests")
