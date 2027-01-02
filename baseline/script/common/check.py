"""Validate the matrix and the linked runs. Run with --complete for the full S3 inventory."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import argparse
import csv
from hashlib import sha256
import json
import math
from collections import Counter
from pathlib import Path

from supplement import attach, inspect, flat
from report import RESULT, build, export, load, planned, read_records


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare_runs(a, b):
    for key in ("test_sha256", "predictions_sha256", "scores"):
        check(a[key] == b[key], f"{a['id']} replay mismatch in {key}")


def check_fits(r):
    history = r.get("fits")
    if not history:
        return
    for v in history.values() if isinstance(history, dict) else history:
        losses = v["validation_mse"]
        check(0 < len(losses) <= 200 and all(map(math.isfinite, losses)), "Invalid loss history")
        check(v["chosen"] == losses.index(min(losses))+1, "Did not select validation minimum")
        check(len(losses) == min(200, v["chosen"]+15), "Stopping rule changed")
        check(min(v[k] for k in ("train","validation","test"))>0, "Empty split")


def check_paired(row, score):
    name = row["id"]
    e = score["paired"]
    check((name,score["label"])==(e["id"],e["label"]), "Wrong endpoint "+name)
    check(0<e["groups"]<=e["items"] and e["grouping"] and e["basis"],"Missing grouping "+name)
    n = e["replicates"]
    check(n==0 or (1900<=n<=2000 and e["groups"]>=10), "Unsupported interval "+name)
    check(n or e["groups"]<10 or name=="13-reaction_success","Missing interval "+name)
    check(len(e["scores"])==3 and e["evidence"], "Missing paired method "+name)
    for i,method in enumerate(("model","control","alt")):
        check(math.isclose(score[method],e["scores"][i],rel_tol=1e-7,abs_tol=1e-8),"Score mismatch "+name)
        if i:
            delta = e["control" if i==1 else "alternative"]
            gain = (e["scores"][0]-e["scores"][i])*(1 if row["better"]=="Higher" else -1)
            check(math.isclose(delta["gain"],gain,abs_tol=1e-10),"Incorrect comparison direction "+name)
            bounds = delta["interval"]
            check((not n and bounds is None) or (n and bounds and len(bounds)==2 and
                  all(map(math.isfinite,bounds)) and bounds[0]<=bounds[1]), "Bad bounds "+name)


def validate(root, complete=False, publication=False, rows=None):
    if rows is None:
        rows = read_records(planned().keys())
    verified = set()
    for r in rows:
        for s in r["scores"]:
            if publication or "paired" in s:
                check("paired" in s, "Missing paired result for "+r["id"])
                check_paired(r,s)
                inspect(r,s)
                key = (r["id"],s["label"])
                check(key not in verified, "Duplicate endpoint")
                verified.add(key)
    if publication:
        complete = True
        check(len(verified)==76 and len({k for k,_ in verified})==63, "Incomplete score inventory")
        check(Counter(r["stage"] for r in rows)=={"Compared":47,"Limited":5,"Check first":11},
              "Changed qualification boundary")
        print("PASS · 76 paired results on 63 tasks, group counts, gains and interval checks")
    index = {r["id"]: r for r in rows}
    check(len(rows) == len(index) == 63 and index.keys() == planned().keys(), "Incorrect scope")
    check(all(r["pilot"]["decision"] == "Keep" for r in rows), "Non-green assignment")
    check(sum(r["status"]=="Check first" for r in rows) == 11, "Missing checks")
    for r in rows:
        check((r["stage"]=="Check first") == (r["status"]=="Check first"), "Promoted provisional result")
        if publication and r["id"]=="8-procedure_generation":
            d = r["details"][0]
            check(d["skip_reasons"].get("shared procedure text",0)>0 and d["test"]==27118
                  and d["train"]+d["test"]+d["skipped"]==274439,"Unfiltered OpenExp attempt")
        if r["stage"] == "Compared":
            check(r["scores"] and all(s["alt"] is not None for s in r["scores"]), "Incomplete comparison")
        if complete and r["status"] != "Check first":
            check(r["stage"] in ("Compared", "Limited") and r["scores"], r["id"])
            check(all(s["alt"] is not None for s in r["scores"]), "No second method on "+r["id"])
    print("PASS · dashboard inventory and decision boundaries")
    if not root:
        return
    runs = load(root)
    for r in runs.values():
        check_fits(r)
        if "queries" in r and "population" in r:
            check(r["test"]+r["train"]+sum(r["skipped"].values())==r["population"],
                  "Missing retrieval records")
        if r["id"].endswith("-comparison"):
            continue
        if "seeds" in r:
            check(r["seeds"] == list(range(42,62)), "Policy replay seeds")
            trials = r["trials"]
            for panel in trials.values() if isinstance(trials, dict) else [trials]:
                check(len(panel)==20, "Missing trials")
                for trial in panel:
                    for item in trial.values():
                        check(item["picks"][:r["start"]] == trial["control"]["picks"][:r["start"]],
                              "Unpaired acquisition")
                        check(len(set(item["picks"])) == r["budget"], "Repeated selection")
    for n, count in ((13,2453),(15,26403),(53,574),(58,19956)):
        key = f"{n}-yield_conversion"
        if key not in runs and not complete:
            continue
        check(runs[key]["test"] == count and runs[key]["coverage"] == 1, "Yield coverage")
        check(runs[key]["predictions_sha256"] == runs[key+"-comparison"]["verified"],
              "Missing independent score check")
    print("PASS · ID hashes, predictions, validation choices, paired budgets and four yield checks")
    for panel in (63,64,65):
        key = f"{panel}-enantioselectivity"
        if key not in runs and not complete:
            continue
        source = runs["61-enantioselectivity"]
        for field in ("train_sha256", "validation_sha256", "fits"):
            check(source[field] == runs[key][field], f"Unfrozen external {field}")
    print("PASS · frozen aldol training and validation sets, shared checkpoints")
    for path in sorted((root/"replay").glob("*/*.json")):
        r = json.loads(path.read_text())
        check(sha256(path.with_suffix(".csv").read_bytes()).hexdigest() == r["predictions_sha256"],
              "Replay file changed")
        compare_runs(runs[r["id"]], r)
        print("PASS · identical replay", r["id"])
    for path in sorted((root/"cross_node").glob("*/*.json")):
        replay = json.loads(path.read_text())
        original = runs[replay["id"]]
        check(original["test_sha256"] == replay["test_sha256"], "Cross-node test IDs changed")
        def values(p, meta):
            check(sha256(p.read_bytes()).hexdigest()==meta["predictions_sha256"], "Bad file hash")
            with p.open() as stream:
                return {v["record_id"]:float(v["prediction"]) for v in csv.DictReader(stream)}
        a = values(root/"results"/original["job"]/f"{original['id']}.csv", original)
        b = values(path.with_suffix(".csv"), replay)
        check(a.keys()==b.keys() and len(a)==original["test"], "Mismatched predictions")
        print("Cross-node maximum absolute prediction difference in fractions",
              max(abs(a[k]-b[k]) for k in a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--publication", action="store_true")
    parser.add_argument("--export", action="store_true", help="Update the saved records after successful checks")
    parser.add_argument("--paper", action="store_true", help="Also require complete repeats, geometry and training seeds")
    args = parser.parse_args()
    if args.export and not args.runs:
        parser.error("--export requires --runs")
    matrix = build(args.runs) if args.runs else None
    if matrix is not None:
        attach(args.runs,matrix)
    elif args.paper:
        matrix = read_records(planned().keys())
    validate(args.runs, args.complete, args.publication or args.export or args.paper, matrix)
    if args.paper:
        check({r["id"].split("-")[0] for r in matrix if "audit" in r}=={"8","25","63","64","65"},
              "Missing source group evidence")
        if args.runs and not args.export:
            current = read_records(planned().keys())
            check(current==matrix,"Private evidence differs from dashboard")
        for tag,count in (("geometry",2),("seeds",49),("replication",76)):
            check(sum(tag in s for r in matrix for s in r["scores"])==count, "Missing "+tag)
        if not args.export:
            expected = [{k:"" if v is None else str(v) for k,v in d.items()} for d in flat(matrix)]
            table = [{k:r[k] for k in expected[0]} for f in sorted(RESULT.glob("*/*/results.csv"))
                     for r in csv.DictReader(f.open(newline="")) if r["batch"]=="Original 63"]
            table.sort(key=lambda r:(int(r["task"].split("-")[0]),r["task"]))
            check(table==expected,"Flat table differs from the saved records")
        print("PASS · full repeat, geometry and training-seed inventory")
    if args.export:
        export(matrix)
