"""Rebuild the pinned HiTEA study population using the project's own cohort builder."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys

from synrxn.reconstruction.families.outcomes.yield_conversion import _hitea as h

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PROTOCOL=ROOT/"Data/metadata/reconstruction/case_studies/hitea_protocol.json"
PLAN=json.loads(PROTOCOL.read_text())
RELEASE=ROOT/"Data/releases/1.5.0"
RAW=Path(os.environ.get("HITEA_SOURCE",ROOT/".cache/harness-pilot/outputs/hitea-repair-20261202/8_SEPT_APPROVED_full_dataset.csv"))
PREP=Path("cohort")
REPAIR=Path(os.environ.get("HITEA_CORRECTED",RAW.with_name("hitea.corrected.csv.gz")))


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(p,data):
    p=Path(p)
    tmp=p.with_suffix(".part")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False)+"\n")
    tmp.replace(p)


def reserve():
    check(shutil.disk_usage(".").free>10_000_000_000,"10 GB storage reserve")


def table(name):
    filename="tables/main/canonical/yield/"+name+"/data.csv.gz"
    item,=[f for t in json.loads((RELEASE/"tables.json").read_text())["tables"] for f in t["files"] if f["path"]==filename]
    path=RELEASE/filename
    check(sha(path)==item["sha256"],"Release changed "+name)
    return path


def read(name):
    csv.field_size_limit(16*1024*1024)
    with gzip.open(table(name),"rt") as stream:
        return list(csv.DictReader(stream))


def prepare():
    reserve()
    check(sha(RAW)==h.RAW_SHA256==PLAN["population"]["upstream_sha256"],"Wrong upstream source")
    location=Path("inputs/yield")
    location.mkdir(exist_ok=True,parents=True)
    for name in ("hitea","buchwald_hartwig_ood"):
        link=location/(name+".csv.gz")
        if not link.exists():
            link.symlink_to(table(name))
        check(link.resolve()==table(name),"Wrong release link")
    # The release moved kdd/prepare_cohort.py. Record the actual implementation hash.
    h.__source_file__=h.__file__
    d=h.prepare(location.parent.resolve(),RAW.resolve(),PREP.resolve())
    p=PLAN["population"]
    for a,b in (("eligible_rows","eligible_rows"),("canonical_rows","canonical_rows"),
                ("canonical_sha256","canonical_sha256")):
        check(d["source"][a]==p[b],a)
    for a,b in (("observed_screens","eligible_screens"),("components_with_all_relations","dependence_components"),
                ("panels","all_panels"),("recorded_input_cells","recorded_input_cells"),
                ("ranking_panels_at_least_5_candidates","ranking_panels")):
        check(d[a]==p[b],a)
    check(len(d["source_context_fields"])==21 and not any(d["grouped_fold_relation_overlaps"].values()),"Leakage")
    check(d["bh_replication"]["rows_after_union_of_exclusions"]==PLAN["secondary_scope"]["bh_remaining_rows"],"BH filter")
    save("frozen.json",dict(protocol=sha(PROTOCOL),plan=sha(HERE/"design.json"),
        builder=sha(h.__file__),membership=sha(PREP/"memberships.jsonl.gz"),audit=sha(PREP/"audit.json"),
        source=sha(RAW),exclusions=sha(PREP/"exclusions.json")))
    print("Verified",d["source"]["eligible_rows"],d["outer_fold_rows"],d["ranking_panels_by_fold"])


def verify():
    d=json.loads(Path("frozen.json").read_text())
    for key,path in (("protocol",PROTOCOL),("plan",HERE/"design.json"),("builder",h.__file__),
                     ("membership",PREP/"memberships.jsonl.gz"),("audit",PREP/"audit.json"),
                     ("exclusions",PREP/"exclusions.json")):
        check(d[key]==sha(path),"Changed input "+key)


if __name__=="__main__":
    if "--fetch" in sys.argv and not RAW.exists():
        import urllib.request
        reserve()
        RAW.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(h.RAW_URL,timeout=90) as f:
            source=f.read()
        check(hashlib.sha256(source).hexdigest()==h.RAW_SHA256,"Unexpected source")
        RAW.write_bytes(source)
    prepare()
