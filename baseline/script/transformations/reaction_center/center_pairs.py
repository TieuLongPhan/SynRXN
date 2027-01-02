"""Train two atom-pair classifiers without any mapped identifiers as features."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import ast
import gzip
import csv
import json
import numpy as np
from rdkit import Chem
from sklearn.tree import DecisionTreeClassifier

from engine import OUT, save, predictions, require, ids_digest
from synthesis_source import pinned
from templates import split, CPUS

# Element family, degree, hydrogen count, charge and aromatic flag.
ELEMENTS = {z:i for i,z in enumerate([6,7,8,9,14,15,16,17,35,53,5,12,30,50])}
WIDTH = 15*5*4*3*2


def atom_code(a):
    k = ELEMENTS.get(a.GetAtomicNum(),14)
    k = k*5 + min(4,a.GetDegree())
    k = k*4 + min(3,a.GetTotalNumHs())
    k = k*3 + min(2,max(0,a.GetFormalCharge()+1))
    return k*2 + int(a.GetIsAromatic())


@lru_cache(256)
def pairs(n):
    return np.triu_indices(n, k=1)


def features(left):
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(left, params)
    require(mol is not None,"Unreadable reactants")
    ids = np.array([a.GetAtomMapNum() for a in mol.GetAtoms()],dtype=np.int32)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    code = np.array([atom_code(a) for a in mol.GetAtoms()],dtype=np.int32)
    i,j = pairs(len(code))
    relation = np.zeros((len(code),len(code)),np.int32)
    # Distinguish non-bonds in one molecule from pairs in different molecules.
    for component in Chem.GetMolFrags(mol):
        relation[np.ix_(component,component)] = 1
    for b in mol.GetBonds():
        a,c = sorted([b.GetBeginAtomIdx(),b.GetEndAtomIdx()])
        relation[a,c] = {1.:2,1.5:3,2.:4,3.:5}.get(b.GetBondTypeAsDouble(),6)
    signature = (np.minimum(code[i],code[j])*WIDTH + np.maximum(code[i],code[j]))*7 + relation[i,j]
    return signature,ids


def encode(row):
    k, left, rc = row
    x,ids = features(left)
    index = {int(key):i for i,key in enumerate(ids)}
    n = len(ids)
    targets = set()
    for u,v in ast.literal_eval(rc):
        i,j = sorted([index[u],index[v]])
        targets.add(i*(2*n-i-1)//2+j-i-1)
    y = np.zeros(len(x),dtype=bool)
    y[list(targets)] = True
    return k,x,y,ids


def batches(assigned,part):
    with gzip.open(pinned(95),"rt") as stream, ProcessPoolExecutor(max_workers=CPUS) as pool:
        data = ((r["r_id"],r["aam"].split(">>")[0],r["rc"]) for r in csv.DictReader(stream)
                if assigned[r["r_id"]]==part)
        yield from pool.map(encode,data,chunksize=96)


def unpack(idx):
    out = [idx%7]
    x = idx//7
    for k in (x//WIDTH,x%WIDTH):
        for base in (2,3,4,5):
            out.append(k%base)
            k = k//base
        out.append(k)
    return np.column_stack(out)


def f1(counts):
    hit,pred,true = counts
    return 200*hit/max(1,pred+true)


def run():
    assigned = split(95)
    total = np.zeros(WIDTH*WIDTH*7,np.int32)
    positive = np.zeros_like(total)
    train = []
    for k,x,y,ids in batches(assigned,"train"):
        np.add.at(total,x,1)
        np.add.at(positive,x[y],1)
        train.append(k)
    unique = np.flatnonzero(total)
    print(len(train),total.sum(),positive.sum(),len(unique))
    x = unpack(unique)
    tree = DecisionTreeClassifier(max_depth=14,min_weight_fraction_leaf=1e-6,random_state=42)
    tree.fit(np.vstack([x,x]),np.repeat([1,0],len(x)),
             sample_weight=np.r_[positive[unique],total[unique]-positive[unique]])
    lookup = {}
    def scores(x):
        keys, idx = np.unique(x,return_inverse=True)
        missing = [k for k in keys if k not in lookup]
        if missing:
            lookup.update(zip(missing,tree.predict_proba(unpack(np.array(missing)))[:,1]))
        return np.array([[lookup[k] for k in keys],positive[keys]/(total[keys]+2.)])[:,idx]
    thresholds = np.array([.02,.05,.10,.25])
    c = np.zeros((2,len(thresholds),3),np.int64)
    valid = []
    for k,x,y,_ in batches(assigned,"valid"):
        mask = scores(x)[:,None,:] >= thresholds[None,:,None]
        c[:,:,0] += (mask & y).sum(-1)
        c[:,:,1] += mask.sum(-1)
        c[:,:,2] += y.sum()
        valid.append(k)
    validation = [[f1(v) for v in method] for method in c]
    chosen = thresholds[np.argmax(validation,axis=1)]
    print("Validation",validation,chosen)
    totals, test = [], []
    key = "95-reaction_center"
    with gzip.open(OUT/f"{key}.jsonl.gz","wt") as out:
        for k,x,y,ids in batches(assigned,"test"):
            mask = scores(x) >= chosen[:,None]
            i,j = pairs(len(ids))
            record = [[sorted([int(a),int(b)]) for a,b in zip(ids[i[m]],ids[j[m]])] for m in mask]
            out.write(json.dumps([k,*record])+"\n")
            totals.append([len(x),y.sum(),*(mask&y).sum(-1),*mask.sum(-1)])
            test.append(k)
    values = np.array(totals)
    proof = predictions(key,test,**dict(zip(("pairs","reference","hits","local_hits","predicted","local_predicted"),values.T)))
    candidates,ref,h1,h2,p1,p2 = values.sum(0)
    save(key,dict(method="Atom-pair decision tree",control="Empty pair set",
         scores=dict(model=f1((h1,p1,ref)),control=0.,empirical=f1((h2,p2,ref))),
         validation=validation,grid=thresholds,chosen=chosen,train=len(train),validation_rows=len(valid),
         training_pairs=int(total.sum()),test_pairs=candidates,train_sha256=ids_digest(train),
         validation_sha256=ids_digest(valid),split_counts=__import__("collections").Counter(assigned.values()),
         caveat="All unordered reactant pairs including non-bonds. Observed map IDs are used for labels only.",**proof))


if __name__=="__main__":
    run()
