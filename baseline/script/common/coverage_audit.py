"""Additional evidence for source-group limitations. No assignments are changed."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, rdBase

from engine import sources, sha, require, ids_digest
from report import run_paths

csv.field_size_limit(1<<26)
FILES = run_paths(Path("."))


def meta(key):
    return json.loads(FILES[key].read_text())


def stream_objects(stream):
    decoder = json.JSONDecoder()
    buf = ""
    start = 0
    while True:
        chunk = stream.read(1<<20)
        buf = buf[start:]+chunk
        start = 0
        while start<len(buf):
            while start<len(buf) and buf[start] in "[, \t\n\r":
                start += 1
            if start==len(buf) or buf[start]=="]":
                break
            try:
                record,start = decoder.raw_decode(buf,start)
            except json.JSONDecodeError:
                if not chunk:
                    raise
                break
            yield record
        if not chunk:
            require(buf[start:].strip()=="]","Unexpected end of OpenExp")
            return


def openexp(path):
    archive = sha(path)
    require(archive=="00eee069440638130d8341175a2ce65e284b8d1cb43261e1e7e543ff94f3fe1c",
            "Unverified OpenExp version")
    fields = Counter()
    records = {}
    with tarfile.open(path) as t, io.TextIOWrapper(t.extractfile("OpenExp.json")) as f:
        for r in stream_objects(f):
            fields.update(r.keys())
            idx = str(r["index"])
            require(idx not in records,"Repeated source index")
            records[idx] = sha256(json.dumps([r["source"],r["actions"]]).encode()).digest()
    n = len(records)
    groups = {}
    train = set()
    with io.TextIOWrapper(pa.input_stream(str(sources(8)[0])),encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            digest = sha256(json.dumps([row["procedure_details"],row["action_sequence"]]).encode()).digest()
            require(digest==records.pop(row["source_record_id"]),"Procedure or action text changed")
            code = sha256(" ".join(row["procedure_details"].lower().split()).encode()).digest()
            groups[row["sample_id"]] = code
            if (row["upstream_split"] or row["synrxn_split"])=="train":
                train.add(code)
    require(not records and len(groups)==n,"Missing OpenExp row")
    key = "8-procedure_generation"
    with FILES[key].with_suffix(".csv").open() as f:
        queries = list(csv.DictReader(f))
    with FILES[key+"-comparison"].with_suffix(".csv").open() as f:
        char = {r["record_id"]:r["neighbor"] for r in csv.DictReader(f)}
    ids = [r["record_id"] for r in queries]
    require(ids_digest(ids)==meta(key)["test_sha256"] and set(ids)==char.keys(),"Different queries")
    evidence = dict(archive_sha256=archive,all_rows=n,field_counts=fields,test=len(ids),
                    test_text_in_original_train=sum(groups[k] in train for k in ids),
                    identical_prose={})
    for method in ("training_neighbor","random_training_row","character"):
        evidence["identical_prose"][method] = sum(groups[r["record_id"]]==groups[
            char[r["record_id"]] if method=="character" else r[method]] for r in queries)
    return evidence


def external():
    from selectivity import read
    all_rows = list(read(61))
    panels = {n:list(read(n)) for n in (63,64,65)}
    tests = [r for r in all_rows if r[1]=="test"]
    external_rows = sum(panels.values(),[])
    hold = {r[2] for r in tests+external_rows}
    publications = {r[3] for r in external_rows if r[3]}
    dev = [r for r in all_rows if r[1]!="test" and r[2] not in hold and r[3] not in publications]
    valid = [r for r in dev if r[1]=="validation"]
    pairs = {r[2] for r in valid}
    train = [r for r in dev if r[1]=="train" and r[2] not in pairs]
    result = {}
    for n,rows in panels.items():
        key = f"{n}-enantioselectivity"
        for part,subset in (("train",train),("validation",valid),("test",rows)):
            require(ids_digest(r[0] for r in subset)==meta(key)[part+"_sha256"],"Different external split")
        dev_pairs = {r[2] for r in train+valid}
        dev_pubs = {r[3] for r in train+valid if r[3]}
        result[n] = dict(rows=len(rows),distinct_pairs=len({r[2] for r in rows}),
                         shared_pairs=sum(r[2] in dev_pairs for r in rows),
                         shared_known_publications=sum(r[3] in dev_pubs for r in rows),
                         missing_publication=sum(not r[3] for r in rows))
    return result


def masking():
    @lru_cache(None)
    def canonical(text):
        m = Chem.MolFromSmiles(text)
        if m is None:
            return None
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        return Chem.MolToSmiles(m)
    counts = Counter()
    with rdBase.BlockLogs():
        for r in pq.read_table(sources(25)[0],columns=["inputs_json","targets_json"]).to_pylist():
            fields = json.loads(r["inputs_json"])
            target = canonical(json.loads(r["targets_json"])["catalyst_smiles"] or "")
            counts["rows"]+=1
            if not target:
                counts["missing_or_unreadable"]+=1
                continue
            for col in ("reactants","products","reagents"):
                value = fields[col] or ""
                found = value and (canonical(value)==target or
                           any(canonical(s)==target for s in value.split(".")))
                counts[col]+=int(bool(found))
    return counts


if __name__=="__main__":
    evidence = dict(openexp=openexp(Path(sys.argv[1])),external=external(),masking=masking())
    print(evidence)
    Path("coverage-audit.json").write_text(json.dumps(evidence,indent=2)+"\n")
