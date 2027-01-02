"""Independent character-based comparator scored on the exact same test IDs."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import os
import sys

from rdkit import Chem
from engine import OUT, ids_digest, require, save
from retrieval import records, distance, shared_procedures


def canonical(pair):
    try:
        sides = []
        for text in pair:
            mol = Chem.MolFromSmiles(text)
            if mol is None:
                return None
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            sides.append(Chem.MolToSmiles(mol))
        return ">>".join(sides)
    except (RuntimeError, ValueError):
        return None


def grams(s):
    return {s[i:i+5] for i in range(max(1, len(s)-4))}


def run(n):
    key = f"{n}-" + ("procedure_generation" if n == 8 else "condition_recovery")
    raw, splits = {}, {}
    excluded = shared_procedures() if n==8 else set()
    for k, fold, pair, target in records(n):
        if k in excluded or not all(pair) or not target:
            continue
        raw[k] = (fold, pair, target)
        splits[pair] = None
    with ProcessPoolExecutor(max_workers=int(os.getenv("SLURM_CPUS_PER_TASK", 4))) as pool:
        for pair, result in zip(splits, pool.map(canonical, splits, chunksize=512), strict=True):
            splits[pair] = result
    held = {splits[pair] for part, pair, _ in raw.values() if part != "train"}
    train = sorted((splits[pair], k) for k, (part, pair, _) in raw.items()
                   if part == "train" and splits[pair] and splits[pair] not in held)
    print(n, "eligible training", len(train))
    reverse = sorted((s[::-1], k) for s, k in train)
    guesses = {}
    total = Counter()
    rows = []
    for k, (part, pair, y) in raw.items():
        text = splits[pair]
        if part != "test" or not text:
            continue
        if text not in guesses:
            options = set()
            for table, query in [(train, text), (reverse, text[::-1])]:
                i = bisect_left(table, (query, ""))
                options.update(v for _, v in table[max(i-8,0):i+8])
            ref = grams(text)
            def score(v):
                cand = grams(splits[raw[v][1]])
                return (len(cand & ref) / (len(cand) + len(ref)), v)
            guesses[text] = max(options, key=score)
        other = guesses[text]
        rows.append((k, other))
        pred = raw[other][-1]
        if n == 8:
            total["distance"] += distance(pred, y)
        else:
            roles = {role for role, _ in y}
            observed = Counter(p for p in pred if p[0] in roles)
            total.update(dict(hit=sum((observed & Counter(y)).values()),
                              pred=sum(observed.values()), ref=len(y)))
    name = key + "-comparison"
    with (OUT / (name+".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["record_id", "neighbor"])
        w.writerows(rows)
    score = (total["distance"]/len(rows) if n == 8 else 200*total["hit"]/(total["pred"]+total["ref"]))
    save(name, dict(method="Character Dice retrieval", task_id=key, scores={"text":score},
         test_sha256=ids_digest([r[0] for r in rows]), test=len(rows), train=len(train)))


if __name__ == "__main__":
    for table in map(int, sys.argv[1:]):
        run(table)
