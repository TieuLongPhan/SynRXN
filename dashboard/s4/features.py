"""Split-safe, field-specific molecular fingerprints and condition encoders."""
from collections import Counter, defaultdict
from functools import lru_cache
import pickle
from pathlib import Path
import csv
import gzip
import hashlib
import json
import numpy as np
from scipy import sparse
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from prepare import read, verify, check, sha, reserve, save, h, PREP, REPAIR, HERE, PLAN

RDLogger.DisableLog("rdApp.*")
GEN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
ENDPOINTS=("reactants","products")
JOBS=("flat","retained","source","row","corrected")
BH_NAMES=PLAN["secondary_scope"]["bh_main_source_targets"]
REPAIR_SHA="24cfde90e2b1bc1c1e2994af0d2b0ae9a539729591f800a8f52d28a6004700b4"


@lru_cache(None)
def molecule(text):
    if not text:
        return "",()
    try:
        m=Chem.MolFromSmiles(text)
        if m is None:
            return None,()
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        return Chem.MolToSmiles(m),tuple(GEN.GetFingerprint(m).GetOnBits())
    except (ValueError,RuntimeError,OverflowError):
        return None,()


def integers(values):
    items={}
    return np.array([items.setdefault(v,len(items)) for v in values],np.int32)


def unique(values):
    return np.array(sorted(set(values)),dtype=object)


def make(data,fields,molfields):
    # Only exact observed strings and predetermined fingerprints are cached.
    # A training vocabulary and numeric transforms are fitted separately for each fold.
    raw={}
    for k in fields:
        values=[r.get(k,"") for r in data]
        labels=np.array(list(dict.fromkeys(values)),dtype=object)
        idx={t:i for i,t in enumerate(labels)}
        ids=np.array([idx[t] for t in values],np.int32)
        if k in molfields:
            mapped=[molecule(v) for v in labels]
            names=np.array([a for a,_ in mapped],dtype=object)
            fp=np.zeros((len(labels),2048),np.uint8)
            for i,(_,bits) in enumerate(mapped):
                if bits:
                    fp[i,list(bits)]=1
            raw[k]=("mol",ids,labels,names,np.packbits(fp,axis=1))
        elif k in h.NUMERIC_CONTEXT:
            nums=[]
            for v in labels:
                try:
                    f=float(v)
                    nums.append(f if np.isfinite(f) else np.nan)
                except ValueError:
                    nums.append(np.nan)
            raw[k]=("number",ids,labels,np.array(nums))
        else:
            raw[k]=("text",ids,labels)
    return raw


def save_cache(name,obj):
    path=Path("encoded")/(name+".pkl")
    path.parent.mkdir(exist_ok=True)
    with path.with_suffix(".tmp").open("wb") as f:
        pickle.dump(obj,f,protocol=5)
    path.with_suffix(".tmp").replace(path)
    return sha(path)


def cache(name):
    path=Path("encoded")/(name+".pkl")
    manifest=json.loads(Path("encoded/index.json").read_text())
    check(sha(path)==manifest["hashes"][name],"Changed "+name)
    with path.open("rb") as f:
        return pickle.load(f)


def build():
    reserve()
    verify()
    rows=read("hitea")
    with gzip.open(PREP/"memberships.jsonl.gz","rt") as f:
        members=list(map(json.loads,f))
    sub=[rows[r["canonical_row"]] for r in members]
    check(all(r["sample_id"]==m["sample_id"] for r,m in zip(sub,members,strict=True)),"Row mismatch")
    check(sha(REPAIR)==REPAIR_SHA,"Wrong HiTEA correction")
    with gzip.open(REPAIR,"rt") as f:
        fixed=list(csv.DictReader(f))
    changed=Counter()
    for a,b in zip(rows,fixed,strict=True):
        changed.update(k for k in a if a[k]!=b[k])
    check(set(changed)<={"catalyst","conditions_json","duplicate_group"},"Repair changed other fields")
    hashes={}
    for n,r in (("flat",sub),("retained",sub),("corrected",[fixed[m["canonical_row"]] for m in members]),
                ("source",members)):
        if n=="flat":
            fields=h.FLAT_CONTEXT
            contexts=[h.context(i,fields) for i in r]
        elif n=="source":
            fields=h.RAW_CONTEXT
            contexts=[i["inputs"]["source_context"] for i in r]
        else:
            contexts=[json.loads(i["conditions_json"]) for i in r]
            fields=sorted(set().union(*(set(c) for c in contexts)))
            contexts=[h.context(c,fields) for c in contexts]
        blocks=make(contexts,fields,{k for k in fields if k.lower().endswith("_smiles")})
        hashes[n]=save_cache(n,blocks)
        print(n,[(k,len(v[2])) for k,v in blocks.items()])
    meta=dict(y=np.array([float(r["yield_pct"]) for r in sub]),reaction_class=np.array([r["reaction_class"] for r in sub]))
    for k in ("sample_id","outer_fold","row_diagnostic_fold","panel_id","component_id","cell_id","candidate_id","ranking_eligible"):
        meta[k]=np.array([r[k] for r in members])
    for k in h.RELATIONS:
        meta[k]=np.array([r[k] for r in sub])
    hashes["hi"]=save_cache("hi",meta)
    hashes["endpoints"]=save_cache("endpoints",make(sub,ENDPOINTS,ENDPOINTS))
    transforms=set(meta["chemical_split_group"])
    reactants=set(meta["reactants"])
    del rows,members,fixed,sub
    bh=[r for r in read("buchwald_hartwig_ood") if r["source"]!="HiTEA 2024" and
        r["chemical_split_group"] not in transforms and r["reactants"] not in reactants]
    check(len(bh)==24806,"BH exclusions")
    # Group repeated reactant and transformation identities even when only one of them is shared.
    components=h.component_ids(bh,["chemical_split_group","reactants"])
    meta={k:np.array([r[k] for r in bh]) for k in ("sample_id","source","chemical_split_group","reactants","yield_measurement_type")}
    meta.update(y=np.array([float(r["yield_pct"]) for r in bh]),component_id=np.array(components),
                cell_id=np.array([h.identity("bh",[r["source"],r["reactants"],r["products"],r["conditions_json"]]) for r in bh]))
    hashes["bh"]=save_cache("bh",meta)
    hashes["bh_endpoints"]=save_cache("bh_endpoints",make(bh,ENDPOINTS,ENDPOINTS))
    contexts=[json.loads(r["conditions_json"]) for r in bh]
    hashes["bh_context"]=save_cache("bh_context",make(contexts,sorted(contexts[0]),{"solvent","base","catalyst"}))
    save("encoded/index.json",dict(hashes=hashes,repair=REPAIR_SHA,changed=changed,frozen=sha("frozen.json"),
                                  adapter=sha(HERE/"features.py")))


def partition(job,f,meta):
    if job=="bh":
        test=meta["source"]==BH_NAMES[f]
        allowed=~np.isin(meta["component_id"],meta["component_id"][test])
        dev=meta["component_id"][allowed].tolist()
        valid=h.assign_folds(dev,5,2027)
        va=allowed & np.array([valid.get(i)==0 for i in meta["component_id"]])
        tr=allowed & ~va
    else:
        fold=meta["row_diagnostic_fold" if job=="row" else "outer_fold"]
        test=fold==f
        va=fold==(f+1)%5
        tr=~(test|va)
    ids=[np.flatnonzero(b) for b in (tr,va,test)]
    check(min(map(len,ids))>0 and len(set(np.concatenate(ids)))==sum(map(len,ids)),"Bad partitions")
    if job!="row":
        g=meta["component_id"]
        check(set(g[tr]).isdisjoint(g[test|va]) and set(g[va]).isdisjoint(g[test]),"Component overlap")
    return ids


def csr_block(ids,vec):
    return sparse.csr_matrix(vec.astype(np.float32))[ids]


def encode(blocks,tr,n,endpoint=False):
    parts=[]
    invalid=np.zeros(n,bool)
    settings={}
    for field,(kind,ids,labels,*extra) in blocks.items():
        train_ids=np.unique(ids[tr])
        missing=(labels=="")
        if kind=="mol":
            names,packed=extra
            bad=np.array([t is None for t in names])
            invalid |= bad[ids]
            parts.append(csr_block(ids,np.unpackbits(packed,axis=1)))
            if endpoint:
                invalid |= missing[ids]
                continue
            parts.append(csr_block(ids,np.column_stack([bad,missing])))
        if kind=="number":
            v=extra[0]
            ok=np.isfinite(v)
            avail=v[ids[tr]]
            med=float(np.median(avail[np.isfinite(avail)])) if ok[train_ids].any() else 0.
            filled=np.where(ok,v,med)
            center=filled[ids[tr]].mean()
            scale=filled[ids[tr]].std() or 1.
            parts.append(csr_block(ids,np.column_stack([(filled-center)/scale,missing,~ok & ~missing])))
            settings[field]=[med,center,scale]
        else:
            # Atom-map numbers may never form categorical identities.
            tokens=[h.identity("masked",molecule(v)[0]) if kind=="mol" and ":" in v and
                    __import__("re").search(r":\d+\]",v) else v for v in labels]
            vocab=sorted(set(tokens[i] for i in train_ids if tokens[i]))
            by_value={v:i+2 for i,v in enumerate(vocab)}
            indices=np.array([by_value.get(t,1) if t else 0 for t in tokens],np.int32)
            parts.append(sparse.csr_matrix((np.ones(n,np.float32),(np.arange(n),indices[ids])),shape=(n,2+len(vocab))))
            settings[field]=vocab
    return sparse.hstack(parts,format="csr"),invalid,settings


def features(job,f):
    verify()
    meta=cache("bh" if job=="bh" else "hi")
    tr,va,te=partition(job,f,meta)
    ep=cache("bh_endpoints" if job=="bh" else "endpoints")
    context=cache("bh_context" if job=="bh" else "source" if job=="row" else job)
    n=len(meta["y"])
    x,bad,_=encode(ep,tr,n,True)
    z,failed,params=encode(context,tr,n)
    bad |= failed
    fit_ids=tr[~bad[tr]]
    def weights(idx):
        _,inverse,counts=np.unique(meta["cell_id"][idx],return_inverse=True,return_counts=True)
        raw=1./counts[inverse]
        return raw/raw.mean()
    y=meta["y"]
    w=weights(tr)
    order=np.argsort(y[tr])
    median=float(y[tr][order[np.searchsorted(np.cumsum(w[order]),w.sum()/2)]])
    info=dict(job=job,fold=f,median=median,training=len(tr),validation=len(va),test=len(te),
              failed_train=int(bad[tr].sum()),failed_valid=int(bad[va].sum()),failed_test=int(bad[te].sum()),
              adapter_sha256=h.identity("adapter",params),members=[h.identity("ids",meta["sample_id"][i].tolist()) for i in (tr,va,te)])
    return dict(meta=meta,x=x,z=z,bad=bad,tr=fit_ids,va=va,te=te,w=weights(fit_ids),info=info,y=y,
                component=integers(meta["component_id"]),cell=integers(meta["cell_id"]),ep=ep)


if __name__=="__main__":
    build()
    for job in (*JOBS,"bh"):
        d=features(job,0)
        print(job,d["x"].shape,d["z"].shape,{k:v for k,v in d["info"].items() if k not in ("members","adapter_sha256")})
