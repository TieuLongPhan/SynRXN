"""Train-only template retrieval for corrected one-step synthesis tasks."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import gzip
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdChemReactions, rdFingerprintGenerator
from rdchiral import template_extractor
from engine import WORK, OUT, require, save, predictions, ids_digest
from synthesis_source import pinned, rows, path, sha

CPUS = int(os.getenv("SLURM_CPUS_PER_TASK", 4))
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
K = 32


def split(n, retro=False):
    meta = json.loads((WORK/f"synthesis-{n}-audit.json").read_text())
    require(sha(path(n)) == meta["file_sha256"], "Changed source view")
    # Avoid forcing zero performance on the neighbor control by deliberately
    # removing its possible outputs. Purge only the query side plus patents.
    held = {s: (set(),set()) for s in ("test","valid")}
    dev = {}
    for k, part, left, right, patents, ok in rows(n):
        require(k not in dev and part in ("train","valid","test") and ok,"Invalid source row")
        query = right if retro else left
        if part in held:
            held[part][0].add(query)
            held[part][1].update(patents)
        if part == "test":
            dev[k] = "test"
        elif len(patents) == 1:
            dev[k] = (part,query,patents[0])
        else:
            dev[k] = "unresolved"
    for k,v in dev.items():
        if isinstance(v, tuple):
            part, query, patent = v
            dev[k] = "overlap" if any(query in qs or patent in docs
                for p,(qs,docs) in held.items() if p == "test" or part == "train") else part
    return dev


def extract(item):
    n, key, text = item
    left, right = text.split(">>")
    if n == 95:
        # Very large disconnected spectators can exhaust the stereochemistry
        # matcher. Keep the example in the index, with no generated rule.
        maps = lambda x: set(re.findall(r":(\d+)\]", x))
        absent = maps(left) - maps(right)
        if len(absent) > 36:
            return key, None, "over 36 disappearing atoms"
    # RDChiral internally shuffles equivalent matches. Seed each training row independently.
    np.random.seed(int(key.rsplit("_",1)[-1]))
    template_extractor.USE_STEREOCHEMISTRY = n != 94
    try:
        result = template_extractor.extract_from_reaction(
            {"_id":key, "reactants":left, "products":right})
        return key, result.get("reaction_smarts"), None
    except Exception as exc:
        return key, None, type(exc).__name__


def train(n):
    assigned = split(n)
    reverse = split(n, True)
    with gzip.open(pinned(n),"rt") as stream, ProcessPoolExecutor(max_workers=CPUS) as pool, \
            gzip.open(WORK/f"templates-{n}.gz", "wt", compresslevel=1) as dest:
        learn = ((n,r["r_id"],r["aam"]) for r in csv.DictReader(stream)
                 if "train" in (assigned[r["r_id"]],reverse[r["r_id"]]))
        counts = Counter()
        for i, entry in enumerate(pool.map(extract, learn, chunksize=64), 1):
            counts["extracted" if entry[1] else entry[2] or "no template"] += 1
            dest.write(json.dumps(entry)+"\n")
            if i%10000==0:
                print(n, i, counts)
    print("Training templates", n, counts)


def fp(text):
    mol = Chem.MolFromSmiles(text)
    require(mol is not None, "Unreadable canonical input")
    return np.packbits(GEN.GetFingerprintAsNumPy(mol))


@lru_cache(512)
def rule(smarts):
    left, right = smarts.split(">>")
    return rdChemReactions.ReactionFromSmarts(f"({left})>>{right}")


def apply(item):
    n, text, shortlist = item
    m = Chem.MolFromSmiles(text)
    result = []
    failures = Counter()
    for pattern in shortlist:
        try:
            rxn = rule(pattern)
            candidates = rxn.RunReactants((m,), maxProducts=64)
        except (ValueError, RuntimeError, OverflowError) as exc:
            failures[type(exc).__name__] += 1
            continue
        valid = set()
        for candidate in candidates:
            try:
                parts = []
                for v in candidate:
                    Chem.SanitizeMol(v)
                    for a in v.GetAtoms():
                        a.SetAtomMapNum(0)
                    if n == 94:
                        Chem.RemoveStereochemistry(v)
                    parts.extend(Chem.MolToSmiles(v,isomericSmiles=n!=94).split("."))
                pred = ".".join(sorted(parts))
                if pred and pred != text:
                    valid.add(pred)
            except (RuntimeError, ValueError, OverflowError):
                failures["invalid product"] += 1
        if valid:
            result.append((pattern, sorted(valid)[0]))
    return result, failures


def neighbors(n, task, train, queries):
    folder = WORK/f"{n}-{task}-neighbors"
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=CPUS) as pool:
        for name, values in (("train",train),("test",queries)):
            with (folder/name).open("wb") as f:
                for bits in pool.map(fp, values, chunksize=256):
                    f.write(bits.tobytes())
    exe = folder/"search"
    subprocess.run([os.getenv("CXX","c++"),"-O3","-std=c++17","-pthread",
                    str(Path(__file__).with_name("search.cpp")), "-o", str(exe)], check=True)
    subprocess.run([str(exe.resolve()), str(CPUS), str(K)], cwd=folder, check=True)
    idx = np.fromfile(folder/"indices", np.int32).reshape(len(queries),K)
    a = np.fromfile(folder/"train", np.uint8).reshape(-1,128)
    b = np.fromfile(folder/"test", np.uint8).reshape(-1,128)
    require(len(a)==len(train) and len(b)==len(queries), "Mismatched indices")
    for i in range(min(5,len(b))):
        sims = np.bitwise_count(a & b[i]).sum(1)/np.maximum(1,np.bitwise_count(a | b[i]).sum(1))
        require(np.array_equal(idx[i],np.argsort(-sims,kind="stable")[:K]),"Neighbor mismatch")
    return idx


def evaluate(n, retro):
    assigned = split(n, retro)
    task = "retrosynthesis" if retro else "forward_prediction"
    key = f"{n}-{task}"
    with gzip.open(WORK/f"templates-{n}.gz","rt") as f:
        library = {k:t for k,t,_ in map(json.loads,f) if assigned[k]=="train"}
    require(set(library)=={k for k,v in assigned.items() if v=="train"}, "Invalid library")
    freq = Counter(library.values())
    blanks = freq.pop(None,0)
    training, targets, documents = [], defaultdict(set), defaultdict(set)
    for k,s,left,right,docs,ok in rows(n):
        query, answer = (right,left) if retro else (left,right)
        if assigned[k]=="train":
            training.append((query,answer,library[k]))
        elif assigned[k]=="test":
            targets[query].add(answer)
            documents[query].update(docs)
    require(set(q for q,_,_ in training).isdisjoint(targets), "Query overlap")
    queries = list(targets)
    idx = neighbors(n, task, [q for q,_,_ in training], queries)
    print("Retrieved", key, len(queries))
    def inputs():
        for q, ids in zip(queries,idx):
            patterns = list(dict.fromkeys(training[i][2] for i in ids if training[i][2]))
            yield n,q,patterns if retro else [">>".join(t.split(">>")[::-1]) for t in patterns]
    scores = defaultdict(list)
    covered = 0
    failures = Counter()
    with ProcessPoolExecutor(max_workers=CPUS) as pool, gzip.open(OUT/f"{key}.jsonl.gz","wt") as stream:
        for i,(valid, errors) in enumerate(pool.map(apply, inputs(), chunksize=16)):
            q = queries[i]
            true = targets[q]
            failures.update(errors)
            best = valid[0][1] if valid else None
            covered += int(bool(valid))
            direct = training[idx[i,0]][1]
            scores["model"].append(float(best in true))
            if retro:
                scores["control"].append(sum(p in true for _,p in valid)/max(1,len(valid)))
                scores["direct"].append(float(direct in true))
            else:
                scores["control"].append(float(direct in true))
                by_freq = max(valid, key=lambda pair:freq[">>".join(pair[0].split(">>")[::-1])])[1] if valid else None
                scores["frequency"].append(float(by_freq in true))
            stream.write(json.dumps([q,sorted(true),best,direct,[p for _,p in valid]])+"\n")
    proof = predictions(key,queries,**scores)
    save(key,dict(method="Product template retrieval" if retro else "Reactant template retrieval",
         control="Uniform applicable training template" if retro else "Nearest reactant product",
         scores={m:100*np.mean(v) for m,v in scores.items()}, training=len(training),
         no_template=blanks, distinct_templates=len(freq), covered=covered, failures=failures,
         split_counts=Counter(assigned.values()), train_sha256=ids_digest(library),
         ambiguous_patent_queries=sum(len(documents[q])!=1 for q in queries),
         caveat="Top 32 training neighbors, 64 applications per template. Empty lists count as misses.",
         **proof))


if __name__ == "__main__":
    for table in map(int,sys.argv[2:]):
        if sys.argv[1]=='train':
            train(table)
        else:
            evaluate(table,False)
            evaluate(table,True)
