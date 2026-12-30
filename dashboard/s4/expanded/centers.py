"""S4 SynEPD sensitivity. Hold S3 test folds fixed and remove connected centers from training."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import json
import random
import shutil
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"s3/extension/mech2"))
import paths as p


def components(rows, groups):
    # Connect the existing holdout units transitively via either source center ID.
    parent = {}
    def root(x):
        while parent.setdefault(x,x)!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for row,g in zip(rows,groups,strict=True):
        for col in ("rc_group","mc_group"):
            p.check(row[col],"Empty center ID")
            a,b=root(g),root(col+":"+row[col])
            parent[max(a,b)]=min(a,b)
    return [root(g) for g in groups]


def plan(rows):
    groups,idx=p.folds(rows,10)
    centers=components(rows,groups)
    by_fold=[]
    for i in range(5):
        test=np.flatnonzero(idx==i).tolist()
        before=np.flatnonzero(idx!=i).tolist()
        withheld={centers[k] for k in test}
        fit=[j for j in before if centers[j] not in withheld]
        for field in ("rc_group","mc_group","overall_reaction_group"):
            p.check(not {rows[k][field] for k in test}&{rows[k][field] for k in fit},"Cross-fold overlap")
        p.check(0<len(fit)<len(before),"Empty or unchanged fit")
        by_fold.append((fit,test))
    return groups,centers,by_fold


def size_control(rows,groups,by_fold,seed):
    """Sample whole S3 endpoint groups, matching the retained group-size histogram exactly."""
    result=[]
    for fold,(fit,test) in enumerate(by_fold):
        held=set(test)
        available=defaultdict(list)
        for i,g in enumerate(groups):
            if i not in held:
                available[g].append(i)
        desired=Counter(Counter(groups[i] for i in fit).values())
        rng=random.Random(f"synrxn-s4:{seed}:{fold}")
        sampled=[]
        for size,n in sorted(desired.items()):
            candidates=sorted(k for k,v in available.items() if len(v)==size)
            for key in rng.sample(candidates,n):
                sampled.extend(available[key])
        p.check(Counter(Counter(groups[i] for i in sampled).values())==desired and
                len(sampled)==len(fit) and not (set(sampled)&held),"Mismatched random control")
        result.append((sorted(sampled),test))
    return result


def run(folder,seed=None):
    folder.mkdir(parents=True,exist_ok=False)
    rows,_,_=p.dataset(10)
    groups,centers,by_fold=plan(rows)
    if seed is not None:
        by_fold=size_control(rows,groups,by_fold,seed)
    p.check(len({r["reaction_smiles"] for r in rows})==len(rows),"Recheck reference grouping")
    record,player,equiv=p._backend()
    replay=player(validation="strict",repair=False,verify_stereo="stepwise")
    meta=[p.features(r["reaction_smiles"]) for r in rows]
    edits=p.similarities([Counter(x[:4] for x in a.values() if x[3] or x[1]!=x[2]) for a in meta])
    ctx=p.similarities([Counter((x[0],x[1],x[4]) for x in a.values()) for a in meta])
    refs=[json.loads(r["mechanism_record_json"]) for r in rows]
    with (folder/"10.jsonl").open("x") as f:
        for fold,(fit,test) in enumerate(by_fold):
            p.check(shutil.disk_usage(folder).free>11*1024**3,"Preserve 10 GiB free")
            print(fold,"train",len(fit),"test",len(test),"center groups",len(set(centers)),flush=True)
            patterns={j:p.extract(refs[j],meta[j]) for j in fit}
            counts=Counter(x[0] for x in patterns.values())
            train=[(j,counts[patterns[j][0]],*patterns[j],meta[j],refs[j]) for j in fit]
            for i in test:
                r=rows[i]
                predictions=[list(p.predict(r["reaction_smiles"],meta[i],train,edits[i],ctx[i],mode))
                             for mode in range(3)]
                truth,policy=p._validated_references([refs[i]],record,replay,p.LEVELS,r["sample_id"])
                reference=[(obj,p.signatures(obj)) for obj in truth]
                cache={}
                results=[]
                for arm in predictions:
                    answers=[]
                    for j,candidate in arm:
                        p.check(groups[j]!=groups[i] and j in patterns,"Leaking endpoint")
                        if seed is None:
                            p.check(centers[j]!=centers[i],"Leaking center")
                        signature=p.canonical(candidate)
                        if signature not in cache:
                            cache[signature]=p.evaluate(candidate,reference,policy,replay,record,equiv)
                        answers.append(dict(training_id=rows[j]["sample_id"],steps=candidate["steps"],
                                            **cache[signature]))
                    results.append(answers)
                f.write(p.canonical(dict(id=r["sample_id"],group=groups[i],fold=fold,
                                         level=r["verification_level"],methods=results))+"\n")
            f.flush()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--random",type=int,choices=(17,29,43))
    args=parser.parse_args()
    run(args.folder,args.random)
