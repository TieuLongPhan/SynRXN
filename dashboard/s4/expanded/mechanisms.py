"""Score all recorded pathways under replay screening and the fixed-fold center check."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np

from centers import HERE,plan,p,size_control
from paired import bootstrap,group_ids
from extend import read_js, NEW


def interval(keys,change,tag):
    ids,n=group_ids(keys)
    x=np.asarray(change,dtype=float)*100
    point,draws=bootstrap(ids,n,np.stack([x,np.ones_like(x)],axis=2),"s4-path/"+tag)
    return dict(gain=point.tolist(),interval=np.quantile(draws,[.025,.975],axis=0).T.tolist(),
                groups=n,draws=len(draws))


def check_ledger(path,expected,permitted):
    # Validate folds, IDs, distinct training records and the score assigned to each candidate.
    p.audit(path,expected)
    answers={}
    with path.open() as stream:
        for line in stream:
            r=json.loads(line)
            scores=[]
            for arm in r["methods"]:
                p.check(all(a["training_id"] in permitted[r["fold"]] for a in arm),"Forbidden template")
                first=arm[0] if arm else {}
                valid=next((a for a in arm if a["valid"]),{})
                scores.append([int(first.get("hit",0)),int(first.get("valid",0)),
                               int(valid.get("hit",0)),int(bool(valid)),int(any(a["hit"] for a in arm))])
            answers[r["id"]]=scores
    return np.array([answers[k] for k in expected],dtype=float)


def compare(n,source,work,proposal):
    rows,total,sha=p.dataset(n)
    groups,idx=p.folds(rows,n)
    ids=[r["sample_id"] for r in rows]
    expected={k:(g,int(i),r["verification_level"]) for k,r,g,i in zip(ids,rows,groups,idx,strict=True)}
    permitted=[{ids[i] for i in np.flatnonzero(idx!=f)} for f in range(5)]
    record=proposal["details"][0]
    p.check(sha==record["evidence"]["source_sha256"] and total==proposal["records"]
            and len(rows)==record["test"],"Wrong eligible records")
    archives={}
    for name in ("primary","repeat"):
        path=source/name/f"{n}.jsonl"
        h=p.digest(path)
        p.check(h==record["evidence"][name][path.name],"Wrong S3 path ledger")
        archives[name]=h
        values=check_ledger(path,expected,permitted)
        if name=="primary":
            old=values
        else:
            p.check(np.array_equal(old,values),"S3 repeat changed")
    p.check(np.allclose(100*old[:,:,0].mean(0),proposal["scores"][0]["paired"]["scores"],
                        rtol=0,atol=1e-10),"S3 base scores differ")
    def describe(x):
        totals=x.sum(axis=0).astype(int).T.tolist()
        return dict(zip(("top1","valid1","screened","any_valid","top5"),totals))
    result=dict(id=proposal["id"],number=n,dataset=proposal["dataset"],stage=proposal["stage"],
                test=len(rows),records=total,groups=len(set(groups)),counts=describe(old),
                screening=interval(groups,old[:,:,2]-old[:,:,0],str(n)+"-screen"),
                top5=interval(groups,old[:,:,4]-old[:,:,0],str(n)+"-top5"),
                reference_levels=dict(Counter(r["verification_level"] for r in rows)),
                hashes=dict(release=sha,**archives))
    if n!=10:
        return result
    base,centers,parts=plan(rows)
    p.check(base==groups,"Changed original folds")
    allowed=[{ids[i] for i in fit} for fit,_ in parts]
    runs={}
    for name in ("first","repeat"):
        path=work/name/"10.jsonl"
        runs[name]=p.digest(path)
        now=check_ledger(path,expected,allowed)
        if name=="first":
            new=now
        else:
            p.check(np.array_equal(new,now) and runs["first"]==runs["repeat"],"S4 repeat changed")
    counts=[]
    exposed=np.zeros(len(rows),dtype=bool)
    for f,(fit,test) in enumerate(parts):
        trained={centers[i] for i in np.flatnonzero(idx!=f)}
        exposed[test]=[centers[i] in trained for i in test]
        counts.append(dict(fold=f,test=len(test),original_train=len(permitted[f]),restricted_train=len(fit),
                           removed=len(permitted[f])-len(fit),test_with_related_training=int(exposed[test].sum())))
    strata=[]
    for flag in (True,False):
        mask=exposed==flag
        strata.append(dict(previously_related=flag,rows=int(mask.sum()),original=describe(old[mask]),
                           restricted=describe(new[mask])))
    result["restricted"]=dict(counts=describe(new),folds=counts,strata=strata,
        effect=interval(centers,new[:,:,0]-old[:,:,0],"10-restricted"),
        lost=((old[:,:,0]>new[:,:,0]).sum(0)).tolist(),
        gained=((old[:,:,0]<new[:,:,0]).sum(0)).tolist(),
        matched_test_ids=len(ids),repeat_equal=True,hashes=runs)
    controls=[]
    sampled=[]
    for seed in (17,29,43):
        split=size_control(rows,groups,parts,seed)
        train=[{ids[i] for i in fit} for fit,_ in split]
        path=work/f"random-{seed}"/"10.jsonl"
        random_scores=check_ledger(path,expected,train)
        related=0
        for f,(fit,test) in enumerate(split):
            p.check(len(train[f])==len(allowed[f]) and test==parts[f][1],"Wrong training size")
            seen={centers[i] for i in fit}
            related+=sum(centers[i] in seen for i in test)
        sampled.append(random_scores[:,:,0])
        controls.append(dict(seed=seed,counts=describe(random_scores),hash=p.digest(path),
            training_ids=p.sha256(p.canonical([sorted(g) for g in train]).encode()).hexdigest(),
            train_sizes=[len(fit) for fit,_ in split],related=related))
    mean=np.mean(sampled,axis=0)
    result["size_control"]=dict(runs=controls,mean=(mean.mean(0)*100).tolist(),
        restricted_minus_random=interval(centers,new[:,:,0]-mean,"10-size-matched"),
        random_minus_original=interval(centers,mean-old[:,:,0],"10-random-thinning"))
    return result


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--s3",type=Path,required=True,help="S3 mech2 output folder")
    cli.add_argument("--centers",type=Path,required=True,help="S4 first and repeat parent folder")
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    index={r["id"]:r for r in read_js(NEW,"S3Extra")["added"]}
    out=dict(methods=p.METHODS,rows=[compare(n,args.s3,args.centers,index[f"{n}-mechanistic_prediction"])
                                      for n in (10,30)],
             code={path.name:p.digest(path) for path in (Path(__file__),HERE/"centers.py",Path(p.__file__))})
    dest=HERE/"mechanisms.json"
    if args.write:
        dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    p.check(out==json.loads(dest.read_text()),"Changed pathway analysis")
    for r in out["rows"]:
        print(r["id"],r["test"],r["counts"])
    print("Fixed-fold change",out["rows"][0]["restricted"]["effect"])


if __name__=="__main__":
    main()
