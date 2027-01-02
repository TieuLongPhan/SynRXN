"""Exact nearest-training-reaction retrieval. Keep repeated answers and observed roles."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pyarrow as pa
from rdkit import Chem, RDLogger
from engine import OUT, WORK, require, save, sources, ids_digest
from yield_benchmarks import fingerprint

RDLogger.DisableLog("rdApp.*")
csv.field_size_limit(1 << 26)


def compile_search():
    lib = WORK / "nearest.so"
    source = Path(__file__).with_name("nearest.cpp")
    subprocess.run([os.getenv("CXX","c++"), "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread",
                    str(source), "-o", str(lib)], check=True)
    return ctypes.CDLL(str(lib)).nearest


def nearest(tr, te, fn=None):
    if fn is None:
        fn = compile_search()
    threads = max(1,int(os.getenv("SLURM_CPUS_PER_TASK", "2")))
    fn.restype = None
    ptr = np.ctypeslib.ndpointer
    fn.argtypes = [ptr(np.uint8, 2, flags="C_CONTIGUOUS"), ctypes.c_int,
                   ptr(np.uint8, 2, flags="C_CONTIGUOUS"), ctypes.c_int, ptr(np.int32, 1), ctypes.c_int]
    require(tr.shape[1] == te.shape[1] == 256 and min(len(tr), len(te)), "Bad matrix")
    index = np.zeros(len(te), dtype=np.int32)
    fn(tr, len(tr), te, len(te), index, threads)
    for j, q in enumerate(te[:4]):
        hit = np.bitwise_count(tr & q).sum(axis=1)
        union = np.bitwise_count(tr | q).sum(axis=1)
        require(index[j] == (hit / np.maximum(union, 1)).argmax(), "Nearest check failed")
    return index


def encode(pair):
    try:
        sides = []
        for side in pair:
            mol = Chem.MolFromSmiles(side)
            if mol is None:
                return None
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            sides.append(Chem.MolToSmiles(mol))
        return tuple(sides), np.packbits(fingerprint(sides[0], "", sides[1]))
    except (AssertionError, ValueError, RuntimeError):
        return None


def actions(row):
    lookup = {}
    for obj in (json.loads(row["source_metadata_json"]), json.loads(row["conditions_json"] or "{}")):
        for key, values in obj.items():
            if key.startswith("extracted_") and isinstance(values, dict):
                lookup.update({str(v): str(k) for k, v in values.items()})
    text = re.sub(r"\$-?\d+\$|@\d+@|#\d+#", lambda m: lookup.get(m[0], m[0]), row["action_sequence"])
    return tuple(" ".join(a.split()) for a in text.strip().rstrip(".").split(";") if a.strip())


def distance(a, b):
    last = list(range(len(b)+1))
    for i, v in enumerate(a, 1):
        now = [i]
        for j, w in enumerate(b, 1):
            now.append(min(now[-1]+1, last[j]+1, last[j-1]+(v != w)))
        last = now
    return last[-1] / max(1, len(a), len(b))


def shared_procedures():
    # Only for splitting. The model sees reactants and products, never the procedure.
    held = set()
    training = {}
    for path in sources(8):
        with io.TextIOWrapper(pa.input_stream(str(path)),encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                text = " ".join(row["procedure_details"].lower().split())
                if not text:
                    continue
                group = sha256(text.encode()).digest()
                if (row["upstream_split"] or row["synrxn_split"])=="train":
                    training[row["sample_id"]] = group
                else:
                    held.add(group)
    return {i for i,g in training.items() if g in held}


def records(n):
    for p in sources(n):
        with io.TextIOWrapper(pa.input_stream(str(p)), encoding="utf-8-sig") as stream:
            for r in csv.DictReader(stream):
                if n == 93:
                    yield r["r_id"], r["split"], tuple(r["rxn"].split(">>")), tuple(
                        ("reagent", s) for s in r["reagent"].split(".") if s)
                    continue
                if n == 8:
                    target = actions(r)
                else:
                    roles = ["agents", "solvents"] if n == 7 else [
                        "catalysts", "ligands", "bases", "additives", "reagents", "solvents"]
                    target = tuple((role, s) for role in roles for s in r[role].split(".") if s and not (
                        role == "ligands" and r["source_dataset_id"] == "ord_dataset-d26118acda314269becc35db5c22dc59"
                        and s == "CC(C)(C)c1ccc(-c2ccc(C(C)(C)C)cc2)cc1"))
                yield r["sample_id"], r["upstream_split"] or r["synrxn_split"], (r["reactants"], r["products"]), target


def run(n):
    search = compile_search()
    grouped = defaultdict(list)
    skipped = Counter()
    total = 0
    excluded = shared_procedures() if n==8 else set()
    for key, fold, pair, target in records(n):
        total += 1
        if key in excluded:
            require(fold=="train","Unexpected test exclusion")
            skipped["shared procedure text"] += 1
        elif all(pair) and target:
            grouped[pair].append((key, fold, target))
        else:
            skipped["missing input or label"] += 1
    print(n, total, len(grouped))
    joined, bits = defaultdict(list), {}
    with ProcessPoolExecutor(max_workers=int(os.getenv("SLURM_CPUS_PER_TASK", 4))) as pool:
        for pair, out in zip(grouped, pool.map(encode, grouped, chunksize=256), strict=True):
            if out is None:
                skipped["parser"] += len(grouped[pair])
                continue
            canonical, vector = out
            joined[canonical].extend(grouped[pair])
            bits[canonical] = vector
    del grouped
    train, test = [], []
    for pair, rows in joined.items():
        splits = {r[1] for r in rows}
        if "test" in splits:
            test.extend((pair, k, y) for k, part, y in rows if part == "test")
            skipped["purged overlap"] += sum(part != "test" for _, part, _ in rows)
        elif splits == {"train"}:
            train.extend((pair, k, y) for k, part, y in rows)
        else:
            skipped["reserved or overlapping validation"] += len(rows)
    print(n, "sizes", len(train), len(test), skipped)
    require(total == len(train) + len(test) + sum(skipped.values()), "Denominator")
    require(set(r[0] for r in train).isdisjoint(r[0] for r in test), "Duplicate pair")
    unique = list(dict.fromkeys(r[0] for r in test))
    lookup = nearest(np.stack([bits[r[0]] for r in train]), np.stack([bits[k] for k in unique]), search)
    answers = dict(zip(unique, lookup))
    rng = np.random.default_rng(42)
    random = {k: rng.integers(len(train)) for k in unique}
    task = f"{n}-" + ("procedure_generation" if n == 8 else "condition_recovery")
    stats = {"control": np.zeros(3), "model": np.zeros(3)}
    with (OUT / f"{task}.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["record_id", "training_neighbor", "random_training_row"])
        for pair, k, y in test:
            w.writerow([k, train[answers[pair]][1], train[random[pair]][1]])
            for m, pos in (("model", answers[pair]), ("control", random[pair])):
                pred = train[pos][2]
                if n == 8:
                    stats[m][0] += distance(pred, y)
                else:
                    roles = {role for role, _ in y}
                    guess = Counter(p for p in pred if p[0] in roles)
                    stats[m] += [sum((guess & Counter(y)).values()), sum(guess.values()), len(y)]
    save(task, dict(method="SynRFP exact Tanimoto retrieval", control="Random training row",
         scores={k: (a/len(test) if n == 8 else 200*a/(b+c)) for k, (a,b,c) in stats.items()},
         test=len(test), train=len(train), test_sha256=ids_digest([r[1] for r in test]),
         skipped=dict(skipped), queries=len(unique), counts=stats, population=total,
         split=("Release split, exclude shared procedure text and canonical pairs from training."
                if n==8 else "Release split, canonical pair purge. Score every labeled test row.")))


if __name__ == "__main__":
    for table in map(int, sys.argv[1:]):
        run(table)
