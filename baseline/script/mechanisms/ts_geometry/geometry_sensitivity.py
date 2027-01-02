"""Endpoint connectivity sensitivity only. It cannot certify chemical equivalence."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import csv
import itertools
import json
from pathlib import Path

import networkx as nx
import numpy as np
from rdkit import Chem

from engine import partition, require, sources, sha
from numeric import align
from report import run_paths

LIMIT = 65536


def permutations(z, a, b):
    """Keep atomic number and adjacency under two thresholds at both endpoints."""
    pt = Chem.GetPeriodicTable()
    radius = np.array([pt.GetRcovalent(i) for i in z])
    distances = [np.linalg.norm(v[:,None]-v[None,:],axis=2) for v in (a,b)]
    graph = nx.Graph()
    graph.add_nodes_from((i,dict(element=atom)) for i,atom in enumerate(z))
    for i,j in itertools.combinations(range(len(z)),2):
        labels = tuple(d[i,j] < scale*(radius[i]+radius[j])
                       for d in distances for scale in (1.15,1.30))
        if any(labels):
            graph.add_edge(i,j,labels=labels)
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        graph,graph,node_match=lambda x,y:x==y,edge_match=lambda x,y:x==y)
    orders = []
    for match in matcher.isomorphisms_iter():
        if len(orders)>=LIMIT:
            return np.arange(len(z))[None,:],True
        orders.append([match[i] for i in range(len(z))])
    require(len(orders)>0,"Identity lost")
    return np.array(orders),False


def best(x, t):
    cov = x.T @ t
    u,_,vt = np.linalg.svd(cov)
    u[:,:,-1] *= np.sign(np.linalg.det(u@vt))[:,None]
    return np.sqrt(np.sum((x@(u@vt)-t)**2,axis=2).mean(1)).min()


def audit(n):
    name = f"{n}-ts_geometry"
    p = run_paths(Path("."))[name]
    run = json.loads(p.read_text())
    csv_path = p.with_suffix(".csv")
    require(sha(csv_path)==run["predictions_sha256"],"Changed geometry file")
    labels = ("model","control","fitted")
    with csv_path.open() as f:
        truth = {r["record_id"]:[float(r[k]) for k in labels] for r in csv.DictReader(f)}
    original, relaxed = [],[]
    counts = dict(alternatives=0,capped=0)
    folder = Path("geometry")
    folder.mkdir(exist_ok=True)
    with sources(n)[0].open() as stream,(folder/(name+".csv")).open("w",newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(["record_id","permutations","capped",*labels])
        for r in csv.DictReader(stream):
            if (r.get("native_split") or partition(r["endpoint_group"]))!="test":
                continue
            key = r["source_record_id"]
            z = (json.loads(r["atomic_numbers"]) if n==33 else
                 [Chem.GetPeriodicTable().GetAtomicNumber(x) for x in json.loads(r["elements"])])
            a,b,t = (np.asarray(json.loads(r[v+"_positions_A"])) for v in ("reactant","product","ts"))
            a,b,t = (v-v.mean(0) for v in (a,b,t))
            order,capped = permutations(z,a,b)
            counts["alternatives"] += int(len(order)>1)
            counts["capped"] += int(capped)
            delta = align(b,a)-a
            shifts = (.5,0,run["fitted_weight"])
            ordered = [best(a+c*delta,t[None,:]) for c in shifts]
            require(np.allclose(ordered,truth.pop(key),atol=1e-8),"Ordered RMSD mismatch")
            scores = [best(a+c*delta,t[order]) for c in shifts]
            require(np.all(np.array(scores)<=np.array(ordered)+1e-8),"Ordered match missing")
            original.append(ordered)
            relaxed.append(scores)
            writer.writerow([key,len(order),int(capped),*scores])
    require(not truth and len(original)==run["test"],"Incomplete geometry coverage")
    return dict(id=name,methods=labels,rows=len(original),**counts,ordered=np.mean(original,axis=0).tolist(),
                sensitivity=np.mean(relaxed,axis=0).tolist(),changed=(np.array(original)-relaxed>1e-7).sum(0).tolist(),
                reference=sha(p), evidence=sha(folder/(name+".csv")))


if __name__=="__main__":
    data = [audit(n) for n in (32,33)]
    print(data)
    Path("geometry-sensitivity.json").write_text(json.dumps(data,indent=2)+"\n")
