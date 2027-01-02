"""Check corrected synthesis views and create disjoint development and test populations."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
import gzip
import json
import os
from pathlib import Path
import sys

from rdkit import Chem, RDLogger
from engine import WORK, require, sha, sources
from repairs import patents, synthesis

RDLogger.DisableLog("rdApp.*")
ROOT = Path(os.getenv("S3_REPAIR_ROOT", Path(__file__).resolve().parents[4] /
                      ".cache/harness-pilot/outputs"))
CASES = {94: "case-42-uspto50k-20261203", 95: "case-43-usptomit-20261203"}
HASHES = {94:"190495b5e8d44bcc1414dc5966e4425802b22b19abcbf35304456b789a60fcd5",
          95:"9f1a3eb6f59d788fba5f09145473baaef0c0162ec9e68ec3ffbf860e2b607902",
          **patents.CANDIDATES}


def pinned(n, kind=None):
    portable = ROOT / synthesis.filename(n)
    if kind is None and portable.exists():
        return synthesis.validate(n, portable)
    filename = f"lowe-{kind}-candidates.jsonl.gz" if kind else "corrected.csv.gz"
    path = ROOT/CASES[n]/filename
    require(sha(path) == HASHES[kind or n], "Unverified repair artifact "+filename)
    return path


def read(n):
    with ExitStack() as stack:
        def stream(path):
            return stack.enter_context(gzip.open(path, "rt", newline=""))
        original = csv.DictReader(stream(sources(n)[0]))
        corrected_path = pinned(n)
        corrected = csv.DictReader(stream(corrected_path))
        grouped = n == 95 and corrected_path == ROOT / synthesis.filename(n)
        cross = []
        if grouped:
            cross = [stream(patents.verified())]
        elif n == 95:
            cross = [stream(pinned(n,k)) for k in patents.CANDIDATES]
        for i, (old, new, *matches) in enumerate(zip(original, corrected, *cross, strict=True)):
            key = old["r_id"]
            require(key == new["r_id"] and old["aam"] == new["original_aam"] and
                    old["split"] == new["split"], "Row mismatch "+key)
            if n == 94:
                require(old["source"] == new["source"], "Patent mismatch")
                docs = list(filter(None, [patents.patent(new["source"])]))
            elif grouped:
                # Only membership and cardinality enter the split calculation.
                docs = json.loads(matches[0])
            else:
                docs = patents.matches(i, matches)
            yield n, key, old["split"], new["aam"], new.get("rc"), docs


def raw_bonds(s):
    m = Chem.MolFromSmiles(s, sanitize=False)
    require(m is not None, "Unparseable mapped endpoint")
    ids = [atom.GetAtomMapNum() for atom in m.GetAtoms()]
    require(len(ids)==len(set(ids)) and min(ids)>0, "Invalid or repeated atom ID")
    return set(ids), {tuple(sorted((ids[b.GetBeginAtomIdx()],ids[b.GetEndAtomIdx()]))):
                      b.GetBondTypeAsDouble() for b in m.GetBonds()}


def verify_center(left, right, rc):
    a, ab = raw_bonds(left)
    b, bb = raw_bonds(right)
    require(b <= a, "Product atom absent from reactants")
    pairs = {tuple(sorted(pair)) for pair in ast.literal_eval(rc)}
    require(all(u != v and {u,v} <= a for u,v in pairs), "Center ID outside input")
    return pairs == {p for p in ab.keys() | bb.keys() if (set(p) & b) and ab.get(p)!=bb.get(p)}


def normalized(s, stereo):
    m = Chem.MolFromSmiles(s)
    require(m is not None, "Unparseable endpoint")
    for atom in m.GetAtoms():
        atom.SetAtomMapNum(0)
    if not stereo:
        Chem.RemoveStereochemistry(m)
    return ".".join(sorted(Chem.MolToSmiles(m, isomericSmiles=stereo).split(".")))


def convert(row):
    n, key, split, text, rc, docs = row
    left, right = text.split(">>")
    ok = n==94 or verify_center(left, right, rc)
    return (key, split, normalized(left, n==95), normalized(right, n==95), docs, ok)


def path(n):
    return WORK/f"synthesis-{n}.jsonl.gz"


def rows(n):
    with gzip.open(path(n),"rt") as stream:
        for line in stream:
            yield json.loads(line)


def audit(n):
    counts, conflicts = Counter(), []
    temp = path(n).with_suffix(".partial")
    with ProcessPoolExecutor(max_workers=int(os.getenv("SLURM_CPUS_PER_TASK",4))) as pool, gzip.open(
            temp, "wt", compresslevel=1) as out:
        for i, row in enumerate(pool.map(convert, read(n), chunksize=256), 1):
            k, split, left, right, docs, ok = row
            counts[split] += 1
            if split=="test" and len(docs)!=1:
                counts["test_ambiguous_or_missing_patent"] += 1
            counts["patents_"+("one" if len(docs)==1 else "many" if docs else "unknown")] += 1
            if not ok:
                conflicts.append(k)
            out.write(json.dumps(row, separators=(",",":"))+"\n")
            if i%50000==0:
                print(n, i, len(conflicts))
    require(i == {94:50016,95:479035}[n], "Wrong source denominator")
    print(n, counts, len(conflicts), conflicts[:5])
    require(not conflicts, f"Center disagreement in {len(conflicts)} rows")
    temp.replace(path(n))
    # Save only the checked source view. Each prediction direction has its own query split.
    portable = ROOT / synthesis.filename(n)
    info = dict(counts=counts, source=sha(portable) if portable.exists() else HASHES[n],
                file_sha256=sha(path(n)))
    if n == 95 and portable.exists():
        info["patent_groups_sha256"] = patents.GROUP_SHA
    (WORK/f"synthesis-{n}-audit.json").write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    for n in map(int,sys.argv[1:]):
        audit(n)
