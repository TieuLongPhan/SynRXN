"""S3 ordered electron-path benchmark. Blind transfer, then strict replay on every eligible row."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import argparse
import csv
import gzip
import json
import random
import re
import shutil
import sys

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT),str(ROOT/'baseline/script/common/review'),str(ROOT/'baseline/script/common')]
from verify import RELEASE, registry, snapshot
from paired import paired
from synrxn.metrics.mechanism import _backend, _validated_references, _apply_policy, _record
from synkit.Mechanism.equivalence import _event_signature
RDLogger.DisableLog("rdApp.*")
METHODS = ["Edit template transfer", "Most frequent applicable template", "Local environment retrieval"]
LEVELS = ("EXACT","NORMALIZED")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",",":"), ensure_ascii=False)


def check(test, msg):
    if not test:
        raise ValueError(msg)


def dataset(n):
    entry, = registry()[0][snapshot()["tables"][n-1]["id"]]["files"]
    path = RELEASE / entry["path"]
    check(digest(path)==entry["sha256"],"Wrong source")
    if n==10:
        with gzip.open(path,"rt") as f:
            raw = list(csv.DictReader(f))
        rows = [r for r in raw if r["verification_level"] in LEVELS]
    else:
        raw = pq.read_table(path).to_pylist()
        rows = [r for r in raw if r["verification_level"]=="EXACT" and not r["development_exposed"]
                and not r["source_development_exposed"]
                and json.loads(r["source_context_json"])["proposal"]["mechanism_rating"]>=2]
    check((len(raw),len(rows))==((1926,1924) if n==10 else (278,78)),"Unexpected coverage")
    check(len(set(x["sample_id"] for x in rows))==len(rows),"Repeated record ID")
    return rows,len(raw),entry["sha256"]


def folds(rows,n):
    # Connected components keep every repeated endpoint pair and source entry in one fold.
    parent={}
    def find(k):
        while parent.setdefault(k,k)!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    roots=[]
    for row in rows:
        g=row["overall_reaction_group"] if n==10 else str(row["entry_id"])
        key=">>".join(Chem.CanonSmiles(re.sub(r":\d+(?=\])","",x))
                      for x in row["reaction_smiles"].split(">>"))
        parent[find("rx:"+key)]=find(g)
        roots.append(g)
    keys=[find(g) for g in roots]
    groups=sorted(set(keys))
    random.Random(42).shuffle(groups)
    ix={g:i%5 for i,g in enumerate(groups)}
    return keys,np.array([ix[g] for g in keys])


def features(smiles):
    opts=Chem.SmilesParserParams()
    opts.removeHs=False
    def read(s):
        m=Chem.MolFromSmiles(s,opts)
        atoms={a.GetAtomMapNum():(a.GetAtomicNum(),a.GetFormalCharge()) for a in m.GetAtoms()}
        bonds=defaultdict(dict)
        for b in m.GetBonds():
            i,j=b.GetBeginAtom().GetAtomMapNum(),b.GetEndAtom().GetAtomMapNum()
            bonds[i][j]=bonds[j][i]=b.GetBondTypeAsDouble()
        return atoms,bonds
    (a,left),(b,right)=map(read,smiles.split(">>"))
    def elem(k):
        return (a.get(k) or b[k])[0]
    atoms={}
    for i in sorted((a.keys()|b.keys())-{0}):
        changed=tuple(sorted((elem(j),left[i].get(j,0),right[i].get(j,0))
                             for j in left[i].keys()|right[i].keys()
                             if left[i].get(j)!=right[i].get(j)))
        neighbors=tuple(sorted((elem(j),v) for j,v in left[i].items()))
        atoms[i]=(elem(i),a.get(i,(0,0))[1],b.get(i,(0,0))[1],changed,neighbors)
    return atoms


def similarities(bags):
    # Sparse multiset intersection. The query features contain no reference arrows.
    vocab={};ids=[];indptr=[0]
    for bag in bags:
        for k,c in bag.items():
            ids.extend(vocab.setdefault((k,j),len(vocab)) for j in range(c))
        indptr.append(len(ids))
    x=csr_matrix((np.ones(len(ids),np.float32),ids,indptr),shape=(len(bags),len(vocab)))
    sizes=np.diff(indptr).astype(np.float32)
    return 2*(x@x.T).toarray()/np.maximum(1,sizes[:,None]+sizes[None,:])


def ends(steps):
    for step in steps:
        for group in step["groups"]:
            for move in group["moves"]:
                yield move["source"]
                yield move["target"]


def extract(ref,atoms):
    steps=ref["steps"]
    check(not ref.get("endpoint_stereo") and
          all(not s["stereo_effects"] and not s["stereo_motions"] for s in steps),"Stereo template unsupported")
    order=list(dict.fromkeys(i for e in ends(steps) for i in e["atom_maps"]))
    check(set(order)<=atoms.keys(),"Training atom ID missing")
    # Pool isomorphic action patterns by first use of each atom, with element constraints.
    anonymous={k:(atoms[k][0],j) for j,k in enumerate(order)}
    moves=tuple(tuple(tuple((m["arrow_type"],m["electron_count"],
                  tuple((loc["locus"],tuple(anonymous[i] for i in loc["atom_maps"]))
                        for loc in [m["source"],m["target"]])) for m in g["moves"])
                  for g in s["groups"]) for s in steps)
    return moves,sorted(order),Counter(atoms[k][0] for k in order)


def transfer(ids,atoms,query,reference):
    # Min-cost element-preserving assignment. All three arms use the same transfer rule.
    dest=sorted(query)
    def cost(u,v):
        return (100000*(u[0]!=v[0])+10*(u[1:3]!=v[1:3])+20*(u[3]!=v[3])+(u[4]!=v[4]))
    matrix=np.array([[cost(atoms[i],query[j]) for j in dest] for i in ids])
    ii,jj=linear_sum_assignment(matrix)
    check(len(ii)==len(ids) and np.max(matrix[ii,jj])<100000,"Incompatible template")
    mapping={ids[i]:dest[j] for i,j in zip(ii,jj)}
    steps=deepcopy(reference["steps"])
    for e in ends(steps):
        e["atom_maps"]=[mapping[k] for k in e["atom_maps"]]
    return steps


def predict(query,features,train,edits,context,mode):
    # A template applies if a one-to-one element assignment exists. Rank without test labels.
    ranked=sorted(train,key=lambda r: -(r[1] if mode==1 else
                  context[r[0]]+(4*edits[r[0]] if mode==0 else 0)))
    pool=Counter(a[0] for a in features.values())
    seen=set();tried=set()
    for j,_,pattern,ids,need,feat,ref in ranked:
        if pattern in tried or not need<=pool:
            continue
        tried.add(pattern)
        steps=transfer(ids,feat,features,ref)
        k=canonical(steps)
        if k in seen:
            continue
        seen.add(k)
        yield j,dict(schema_version=ref["schema_version"],mapped_reaction=query,
                     steps=steps,metadata={},endpoint_stereo={},provenance={})
        if len(seen)==5:
            break


def signatures(obj):
    # Necessary invariants for the equivalence test. A positive fast path needs the
    # identity correspondence, the same mapped endpoints and no explicit stereo registry.
    footprint=defaultdict(list)
    events=Counter()
    for step,s in enumerate(obj.steps):
        for group in s.groups:
            for m in group.moves:
                for j,loc in enumerate((m.source,m.target)):
                    for k in loc.atom_maps:
                        footprint[k].append((step,j,loc.kind,len(loc.atom_maps)))
                events[(m.source.kind,tuple(sorted(m.source.atom_maps)),m.target.kind,
                        tuple(sorted(m.target.atom_maps)),m.arrow_type,m.electron_count)]+=1
    direct=_event_signature(obj,{k:("atom",k) for k in footprint},trajectory=True)
    roles={k:("atom",tuple(sorted(f))) for k,f in footprint.items()}
    return direct,_event_signature(obj,roles,trajectory=True),events


def evaluate(pred,refs,policy,replay,rec_type,equiv):
    try:
        obj=_apply_policy(_record(pred,rec_type),policy)
        cert=replay.replay(obj).certificate
    except (ValueError,TypeError,IndexError,KeyError,RuntimeError) as err:
        return dict(valid=0,hit=0,f1=0.,why=type(err).__name__)
    if cert.status!="VALID" or cert.verification_level not in LEVELS:
        return dict(valid=0,hit=0,f1=0.,why="invalid replay")
    direct,roles,events=signatures(obj)
    best=0.
    for ref,(truth,inv,ev) in refs:
        check(obj.mapped_reaction==ref.mapped_reaction,"Different input")
        best=max(best,2*sum((events&ev).values())/max(1,sum(events.values())+sum(ev.values())))
        if direct==truth or (roles==inv and equiv(ref,obj,level="trajectory")):
            return dict(valid=1,hit=1,f1=1.,why="matched")
    return dict(valid=1,hit=0,f1=best,why="different trajectory")


def run(n,folder):
    rows,raw,source=dataset(n)
    keys,index=folds(rows,n)
    rec_type,player,equiv=_backend()
    replay=player(validation="strict",repair=False,verify_stereo="stepwise")
    meta=[features(x["reaction_smiles"]) for x in rows]
    edits=similarities([Counter(x[:4] for x in a.values() if x[3] or x[1]!=x[2]) for a in meta])
    context=similarities([Counter((x[0],x[1],x[4]) for x in a.values()) for a in meta])
    ref=[json.loads(x["mechanism_record_json"]) for x in rows]
    patterns=[extract(r,f) for r,f in zip(ref,meta)]
    alternative=defaultdict(list)
    for r,record in zip(rows,ref):
        alternative[(r["reaction_smiles"],r["verification_level"])].append(record)
    ledger=folder/f"{n}.jsonl"
    print(n,"start",len(rows),"records",len(set(keys)),"groups",flush=True)
    with ledger.open("x") as f:
        for fold in range(5):
            tr=np.flatnonzero(index!=fold).tolist()
            counts=Counter(patterns[j][0] for j in tr)
            train=[(j,counts[patterns[j][0]],*patterns[j],meta[j],ref[j]) for j in tr]
            for i in np.flatnonzero(index==fold):
                r=rows[i];sm=r["reaction_smiles"]
                predictions=[list(predict(sm,meta[i],train,edits[i],context[i],k)) for k in range(3)]
                # Test references first enter after candidate generation.
                check(all(index[j]!=fold and keys[j]!=keys[i] for arm in predictions for j,_ in arm),"Leak")
                level=r["verification_level"]
                truth,policy=_validated_references(alternative[(sm,level)],rec_type,replay,LEVELS,r["sample_id"])
                refs=[(obj,signatures(obj)) for obj in truth]
                cache={};answers=[]
                for arm in predictions:
                    out=[]
                    for j,p in arm:
                        text=canonical(p)
                        if text not in cache:
                            cache[text]=evaluate(p,refs,policy,replay,rec_type,equiv)
                        out.append(dict(training_id=rows[j]["sample_id"],steps=p["steps"],**cache[text]))
                    answers.append(out)
                item=dict(id=r["sample_id"],group=keys[i],fold=fold,level=level,methods=answers)
                f.write(canonical(item)+"\n")
            f.flush()
            print(n,"fold",fold,"done",flush=True)
    return raw,source


def audit(path,expected):
    """Parse the row ledger, including failures, once. Require complete, grouped holdouts."""
    seen=set()
    scores=[]
    groups=[]
    levels=[]
    with path.open() as f:
        for line in f:
            row=json.loads(line)
            k=row["id"]
            check(k in expected and k not in seen, "Unknown or repeated test ID")
            seen.add(k)
            check(expected[k]==(row["group"],row["fold"],row["level"]), "Changed holdout")
            check(len(row["methods"])==3,"Missing method")
            arms=[]
            for preds in row["methods"]:
                check(len(preds)<=5,"Too many guesses")
                for p in preds:
                    check(expected[p["training_id"]][1]!=row["fold"],"Template from evaluation fold")
                    check(p["hit"] in (0,1) and p["valid"] in (0,1)
                          and p["hit"]<=p["f1"]<=p["valid"],"Inconsistent replay verdict")
                first=preds[0] if preds else dict(hit=0,f1=0.,valid=0)
                arms.append([first["hit"],any(p["hit"] for p in preds),first["f1"],
                             first["valid"],bool(preds)])
            scores.append(arms)
            groups.append(row["group"])
            levels.append(row["level"])
    check(seen==expected.keys(),"Incomplete evaluation")
    return groups,np.array(levels),np.array(scores,dtype=float)


def breakdown(scores):
    labels=["top1_pct","top5_pct","event_f1_pct","strict_replay_pct","prediction_coverage_pct"]
    return dict(rows=len(scores), hits=scores[:,:,0].sum(0).astype(int).tolist(),
                **dict(zip(labels,(scores.mean(0)*100).T.tolist())))


def result(n,root):
    rows,raw,source=dataset(n)
    keys,idx=folds(rows,n)
    key=f"{n}-mechanistic_prediction"
    expected={r["sample_id"]:(g,int(i),r["verification_level"]) for r,g,i in zip(rows,keys,idx)}
    hashes=[]
    for folder in ("primary","repeat"):
        path=root/folder/f"{n}.jsonl"
        if folder=="primary":
            groups,levels,scores=audit(path,expected)
        else:
            _,_,other=audit(path,expected)
        hashes.append({path.name:digest(path)})
    label="Top-1 path recovery"
    paired_score=paired(key,label,groups,100*scores[:,:,0],"connected reaction or entry",True,
                        basis="First prediction on every eligible record. Invalid or missing paths score zero.")
    paired_score["evidence"]=hashes[0]
    model,control,alt=paired_score["scores"]
    repeat=dict(population="Same test IDs and folds",repeat=(100*other[:,:,0]).mean(0).tolist(),
                original_evidence=hashes[0],repeat_evidence=hashes[1],all_files_equal=hashes[0]==hashes[1])
    score=dict(label=label,model=model,control=control,alt=alt,unit="%",count=len(rows),
               paired=paired_score,replication=repeat)
    by_level={k:breakdown(scores[levels==k]) for k in LEVELS if (levels==k).any()}
    evidence=dict(source_sha256=source,split_sha256=sha256(canonical(expected).encode()).hexdigest(),
                  groups=len(set(keys)),fold_sizes=np.bincount(idx).tolist(),methods=METHODS,
                  totals=breakdown(scores),by_reference=by_level,primary=hashes[0],repeat=hashes[1])
    notes=[
        "Each record is tested once. Five folds keep matching endpoints and source groups together. "
        "All methods transfer an ordered set of electron moves from another fold, then replay it with SynKit.",
        "The primary method ranks by bond and charge changes plus local context. The control uses the most "
        "frequent compatible pattern. The alternative ranks by local atomic environments alone.",
        "Every mapped input has one distinct recorded path. Invalid or missing predictions count as misses. "
        "Partial event F1 uses the mapped atom IDs. "
        "A full symmetry-equivalent match receives full credit. Strict replay tests internal consistency."
    ]
    if n==10:
        notes.append("Two diagnostic references excluded. Results are separated by exact versus normalized reference annotations. "
                     "The split tests new endpoints. Related reaction centers can appear in training and test.")
    else:
        notes.append("Only 78 exact proposals across 71 entries have rating ≥2 and neither development flag. "
                     "Shared endpoints connect two entries, leaving 70 groups. Missing chemical details and "
                     "unrecorded alternative mechanisms still require expert review.")
    for level,d in by_level.items():
        notes.append(f"{level} · {d['rows']:,} rows. First-choice hits (primary, control, alternative) "
                     +", ".join(map(str,d["hits"]))+".")
    totals=evidence["totals"]
    for k,text in [("top5_pct","Top-five recovery"),("event_f1_pct","Event F1"),
                   ("strict_replay_pct","Strict replay validity"),("prediction_coverage_pct","Prediction coverage")]:
        notes.append(f"{text} (primary, control, alternative) " + ", ".join(f"{v:.2f}%" for v in totals[k])+".")
    return dict(id=key,method=METHODS[0],control=METHODS[1],alternative=METHODS[2],
                split="Five grouped folds, shuffle seed 42. Each record is held out once.",
                records=raw,train=[int((idx!=k).sum()) for k in range(5)],test=len(rows),
                excluded=raw-len(rows),notes=notes,scores=[score],evidence=evidence,
                versions={p:version(p) for p in ("synkit","rdkit","pyarrow","scipy","numpy","networkx")})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=["primary","repeat","summarize"])
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    args.root.mkdir(exist_ok=True,parents=True)
    if args.step=="summarize":
        items=[result(n,args.root) for n in (10,30)]
        tmp=args.root/"results.tmp"
        tmp.write_text(json.dumps(items,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
        tmp.replace(args.root/"results.json")
        for item in items:
            print(item["id"],item["test"],item["evidence"]["totals"]["hits"],item["scores"][0]["replication"]["all_files_equal"])
    else:
        folder=args.root/args.step
        folder.mkdir(exist_ok=False)
        for n in (30,10):
            check(shutil.disk_usage(folder).free>11*1024**3,"Preserve 10 GiB free")
            run(n,folder)
