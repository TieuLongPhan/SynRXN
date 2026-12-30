"""Publish the expanded S3 dashboard while keeping the exact 63-task S4 input intact."""
import argparse
import csv
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import shutil
import time

from check import check, check_paired, validate
from report import HERE, embedded, planned
from supplement import inspect, order, flat

EXTRA = HERE/"extension"
FAMILIES = {
    "atom_mapping": ("mapping9","RXNMapper","Different model",
        "Use RXNMapper on unmapped endpoints. Compare its atom pairs with an element-order control and a neighborhood-based assignment."),
    "reaction_balancing": ("balance3","SynRBL","Different model",
        "Apply SynRBL on incomplete equations. Compare with the unchanged input and edits learned from the training split."),
    "mechanistic_prediction": ("mech2","Edit template transfer","Related approach",
        "Rank compatible training templates before replay. Report exact and normalized mechanisms separately."),
    "reaction_classification": ("class16","SynRFP + MLP","Different model",
        "Train a neural classifier on SynRFP reaction fingerprints. Compare with the majority class and the nearest class centroid."),
    "reaction_clustering": ("class16","SynRFP + k-means","Different features",
        "Cluster SynRFP reaction fingerprints with a fixed cluster count. Compare with random clusters and text-based reaction features.")
}
FIELDS = ("id","number","dataset","name","task","family","status","inputs","targets",
          "protocol","baseline","metric","rule","better","unit")
NEW = HERE/"extension.js"
COMBINED = HERE/"all-results.csv"
PILOT = json.loads((EXTRA/"pilot.json").read_text())
GUIDE = {t["id"]:t for t in embedded("tasks")}
PROTOCOLS = embedded("protocols")
SOURCES = {r["number"]:r for r in json.loads((HERE/"all-sources.json").read_text())["tables"]}
CORE = planned()
STAGES = ("Compared","Limited","Check first","Pending")
INDEPENDENT_LEVELS = {"72-reaction_classification","75-reaction_classification"}


def read_js(path, name):
    text = path.read_text()
    prefix = "window."+name+" = "
    check(text.startswith(prefix) and text.endswith(";\n"),"Invalid snapshot "+path.name)
    return json.loads(text[len(prefix):-2])


def write(path, text):
    if path.exists() and path.read_text()==text:
        return
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(text)
    temp.replace(path)


def decisions():
    path = HERE.parent/"task-decisions.html"
    text = path.read_text()
    prefix = '<script id="data" type="application/json">'
    before,payload = text.split(prefix,1)
    data,after = payload.split("</script>",1)
    return path,before+prefix,json.loads(data),"</script>"+after


def check_scope():
    keep = CORE.keys() | PILOT.keys()
    check(len(CORE)==63 and len(PILOT)==30 and len(keep)==93,"Changed pilot inventory")
    check(keep<=GUIDE.keys() and len(SOURCES)==62, "Missing plan or sources")
    check({k for t in SOURCES.values() for k in t["evaluations"]}==keep,"Source inventory mismatch")
    for k in keep:
        check(set(GUIDE[k]["tables"])=={n for n,t in SOURCES.items() if k in t["evaluations"]},k)
    check(Counter(GUIDE[k]["status"] for k in keep)=={"Proposed":74,"External":3,"Check first":16},
          "Qualification boundary changed")
    check(Counter(FAMILIES[GUIDE[k]["task"]][0] for k in PILOT)==
          {"mapping9":9,"class16":16,"balance3":3,"mech2":2},"Changed addition scope")
    rows = decisions()[2]["items"]
    check(len(rows)==len({r["id"] for r in rows})==125 and
          Counter(r["suggested"] for r in rows)=={"Keep":93,"Remove":32},
          "Expected 125 decisions, 93 kept and 32 removed")
    check(keep=={r["id"] for r in rows if r["suggested"]=="Keep"},"Dashboard has stale scope")


def obsolete(item):
    # Two early implementations fail the final method checks. Never publish their scores.
    if item["id"] in INDEPENDENT_LEVELS and not item["evidence"].get("independent_levels"):
        return "Requires separate classifiers per level"
    if item["id"].endswith("-atom_mapping"):
        evidence = item["evidence"]
        if (evidence.get("stereo_verified") is not True or
            evidence.get("stereo_audit",{}).get("code_sha256")!=sha256((EXTRA/"mapping9/stereo.py").read_bytes()).hexdigest()):
            return "Requires the current stereo check on aligned endpoints"
    return None


def results(root):
    out = {}
    for batch in sorted({v[0] for v in FAMILIES.values()}):
        path = root/batch/"results.json"
        if not path.exists():
            continue
        for item in json.loads(path.read_text()):
            key = item["id"]
            check(key in PILOT and key not in out and FAMILIES[GUIDE[key]["task"]][0]==batch,
                  "Unapproved, misfiled or repeated evaluation "+key)
            if obsolete(item):
                print(obsolete(item),key)
                continue
            out[key] = item
    return out


def snapshot(key, raw):
    t = GUIDE[key]
    batch,method,gap,change = FAMILIES[t["task"]]
    row = {k:t[k] for k in FIELDS}
    row.update(plan=PROTOCOLS[t["task"]],pilot=PILOT[key],gap=[gap,change],
               records=t["records"],batch=batch)
    if raw is None:
        row.update(method=method,stage="Pending",outcome="Pending",scores=[],details=[],
                   notes=["No complete, checked S3 comparison and repeat have been published yet."])
        return row
    item = deepcopy(raw)
    scores = item.pop("scores")
    notes = item.pop("notes")
    stage = "Check first" if t["status"]=="Check first" else "Limited" if item.get("limited") else "Compared"
    for s in scores:
        s.setdefault("count",item["test"])
        s.setdefault("other",item["alternative"])
        s.setdefault("unit",t["unit"])
        values = [s[m] for m in ("model","control","alt")]
        rep = s["replication"]
        for name in ("original_evidence","repeat_evidence"):
            if name in item:
                rep.setdefault(name,item[name])
        rep.setdefault("id",key)
        rep.setdefault("label",s["label"])
        rep.setdefault("original",values)
        rep.setdefault("equal_scores",values==rep["repeat"])
        rep.setdefault("changed_order",[m for i,m in enumerate(("control","alt"),1)
            if order(values[0]-values[i])!=order(rep["repeat"][0]-rep["repeat"][i])])
        s["paired"].setdefault("evidence",rep["original_evidence"])
    row.update(method=item["method"],stage=stage,scores=scores,outcome=outcome(scores),
               notes=notes,details=[item])
    return row


def outcome(scores):
    signs = {order(s["model"]-s["control"]) for s in scores}
    return "Ahead" if signs=={1} else "Behind" if signs=={-1} else "Mixed or tied"


def verify_added(row, partial=False):
    k = row["id"]
    t = GUIDE[k]
    expected = snapshot(k,None)
    check(all(row[f]==expected[f] for f in (*FIELDS,"plan","pilot","gap","records","batch")),
          "Wrong proposal or pilot "+k)
    if row["stage"]=="Pending":
        check(partial and row==expected,"Unfinished evaluation "+k)
        return
    check(row["status"] in ("Proposed","Check first") and row["stage"] in STAGES[:3]
          and (row["status"]=="Check first")== (row["stage"]=="Check first"),"Incorrect qualification "+k)
    check(row["notes"] and len(row["details"])==1,"Missing run information "+k)
    run, = row["details"]
    check(not obsolete(run),"Obsolete run "+k)
    check(run["id"]==k and run["records"]==t["records"] and 0<run["test"]<=t["records"]
          and 0<=run["excluded"]<t["records"] and run["versions"] and run["split"] and run["evidence"],
          "Missing coverage, split or versions "+k)
    check(row["method"]==run["method"] and len({run[m] for m in ("method","control","alternative")})==3,
          "Wrong methods "+k)
    check((row["stage"]=="Limited")==bool(run.get("limited")) or row["stage"]=="Check first",
          "Missing evidence limit "+k)
    if k=="71-atom_mapping":
        check(row["stage"]=="Limited","Missing disclosure of mapper-dependent reference selection")
    source = SOURCES[t["tables"][0]]["files"]
    supplied = run["evidence"].get("source_sha256")
    check(supplied in {f["sha256"] for f in source},"Different source "+k)
    e = run["evidence"]
    if row["batch"] in ("class16","balance3"):
        check(e["test_sha256"]==e["repeat_test_sha256"],"Changed test IDs "+k)
    if row["batch"]=="class16":
        check(e["trial_seeds"]=={"primary":42,"repeat":42,"17":17,"29":29,"43":43},
              "Missing seed fits "+k)
        if k in INDEPENDENT_LEVELS:
            check(run["evidence"]["independent_levels"] is True,"Shared weights across levels "+k)
        check(run["train"]+run.get("valid",0)+run["test"]+run["excluded"]==run["records"],"Unassigned rows "+k)
    elif row["batch"]=="mech2":
        sizes = e["fold_sizes"]
        check(len(sizes)==5 and min(sizes)>0 and run["train"]==[run["test"]-n for n in sizes]
              and sum(sizes)==run["test"]==run["records"]-run["excluded"],
              "Incomplete folds "+k)
        strata = e["by_reference"]
        expected = {"EXACT":1913,"NORMALIZED":11} if k.startswith("10-") else {"EXACT":78}
        check({level:d["rows"] for level,d in strata.items()}==expected
              and e["totals"]["rows"]==run["test"],"Changed reference levels "+k)
        for j,method in enumerate(("model","control","alt")):
            hits = sum(group["hits"][j] for group in strata.values())
            check(hits==e["totals"]["hits"][j] and
                  math.isclose(100*hits/run["test"],row["scores"][0][method]),"Wrong path count "+k)
        for d in [e["totals"],*strata.values()]:
            for j in range(3):
                check(math.isclose(d["top1_pct"][j],100*d["hits"][j]/d["rows"])
                      and 0<=d["top1_pct"][j]<=d["top5_pct"][j]<=100
                      and d["top1_pct"][j]<=d["strict_replay_pct"][j]<=d["prediction_coverage_pct"][j]<=100,
                      "Inconsistent replay score "+k)
    elif row["batch"]=="balance3":
        check(run["evidence"]["train_rows"]+run["evidence"]["test_rows"]==run["records"],
              "Incomplete balancing population "+k)
        for phase,tag in (("metrics","original"),("repeat_metrics","repeat")):
            for j,m in enumerate(("model","control","alt")):
                stats = e[phase][m]
                check(0<=stats["exact"]<=stats["conserved"]<=stats["returned"]<=run["test"]
                      and math.isclose(100*stats["exact"]/run["test"],
                                       row["scores"][0]["replication"][tag][j]),
                      "Wrong balanced-equation count "+k)
    elif row["batch"]=="mapping9":
        audit = e["stereo_audit"]
        check(audit["counts"]["rows"]==run["records"] and audit["counts"]["inputs"]==e["distinct_inputs"]
              and audit["source_sha256"]==supplied and
              audit["checked_ledger_sha256"]==[e[m]["ledger"] for m in ("original","repeat")],
              "Missing or mislinked stereo verification "+k)
        rec = e["reconciliation"]
        pop = rec["populations"]
        check(rec["pilot_inputs"]==PILOT[k]["test"]==pop["initial"]["inputs"]==
              pop["common"]["inputs"]+pop["removed"]["inputs"]
              and run["test"]==pop["final"]["inputs"]==pop["common"]["inputs"]+pop["recovered"]["inputs"]
              and len(rec["recovered_rows"])>=pop["recovered"]["inputs"],
              "Unexplained mapping denominator "+k)
        check(pop["final"]["hits"]==[e["diagnostics"][0][m]["matched"] for m in ("model","control","alt")]
              and pop["final"]["hits"]==[a+b for a,b in zip(pop["common"]["hits"],pop["recovered"]["hits"],strict=True)],
              "Wrong common or newly verified hit counts "+k)
        check(len(e["diagnostics"])==2 and e["comparable_inputs"]==run["test"]<=e["distinct_inputs"]<=run["records"]
              and e["original"]["test_ids"]==e["repeat"]["test_ids"]
              and e["original"]["query_ids"]==e["repeat"]["query_ids"],
              "Unmatched input or reference set "+k)
        for i,run_scores in enumerate(e["diagnostics"]):
            for j,m in enumerate(("model","control","alt")):
                d = run_scores[m]
                check(0<=d["matched"]<=d["valid_comparable"]<=d["valid_inputs"]<=e["distinct_inputs"]
                      and d["valid_comparable"]<=run["test"] and d["valid_rows"]<=run["records"],
                      "Mapping denominator mismatch "+k)
                check(math.isclose(100*d["valid_inputs"]/e["distinct_inputs"],d["coverage_inputs"])
                      and math.isclose(100*d["valid_rows"]/run["records"],d["coverage_rows"])
                      and math.isclose(100*d["matched"]/d["valid_comparable"],d["agreement_if_valid"]),
                      "Wrong valid-only agreement or coverage "+k)
                values = row["scores"][0]["replication"]["repeat" if i else "original"]
                check(math.isclose(100*d["matched"]/run["test"],values[j]),"Wrong matched agreement "+k)
    check(row["outcome"]==outcome(row["scores"]) and t["better"]=="Higher","Wrong direction "+k)
    count = 3 if t["tables"][0] in (72,75) else 1
    check(len(row["scores"])==len({s["label"] for s in row["scores"]})==count,"Missing level "+k)
    for s in row["scores"]:
        if row["batch"]=="class16":
            check("seeds" in s and "controls" in s["seeds"],"Missing seed-specific scores "+k)
            level = s["label"].split()[0]
            for phase,tag in (("primary","original"),("repeat","repeat")):
                check([d["score"] for d in e["metrics"][level][phase]]==s["replication"][tag],
                      "Different classification or clustering scores "+k)
            check(s["sensitivity"]["seeds"]==[42,17,29,43] and
                  s["sensitivity"]["scores"]==[s["replication"]["original"]]+
                    [[s["seeds"][m][seed] for m in ("models","controls","alternatives")]
                     for seed in ("17","29","43")],"Different seed scores "+k)
        check(s["paired"]["items"]==s["count"],"Unpaired population "+k)
        check(s["other"]==run["alternative"] and s["count"]==run["test"]
              and s["unit"]==t["unit"],"Wrong denominator, unit or comparison "+k)
        check_paired(row,s)
        inspect(row,s)
        rep = s["replication"]
        a,b = rep["original_evidence"],rep["repeat_evidence"]
        check(a and b and a.keys()==b.keys() and rep["population"] and
              all(re.fullmatch("[a-f0-9]{64}",h) for h in (*a.values(),*b.values())),
              "Missing evidence fingerprints "+k)
        check(set(a.values()) & set(s["paired"]["evidence"].values()),"Unlinked repeat "+k)
        for x in (*rep["original"],*rep["repeat"]):
            lo,hi = {"%":(0,100),"0–1":(0,1),"index":(-1,1)}[s["unit"]]
            check(lo<=x<=hi,"Out-of-range score "+k)


def combine(core,extra,partial=False):
    check(len(extra)==len(PILOT) and {r["id"] for r in extra}==PILOT.keys(),"Missing added evaluation")
    for row in extra:
        verify_added(row,partial)
    rows = sorted(core+extra,key=lambda r:(int(r["id"].split("-")[0]),r["id"]))
    scored = [r for r in rows if r["scores"]]
    endpoints = [s for row in scored for s in row["scores"]]
    check(len({r["task"] for r in rows})==24 and len({r["family"] for r in rows})==9,
          "Task or family mismatch")
    check(len(rows)==len({r["id"] for r in rows})==93 and all("replication" in s for s in endpoints),
          "Missing comparison or repeat")
    if not partial:
        check(len(scored)==93 and len(endpoints)==114,"Incomplete score set")
        check(sum("seeds" in s for s in endpoints)==73,"Incomplete training-seed evidence")
        check(sum("geometry" in s for s in endpoints)==2,"Missing geometry comparison")
    print(f"{len(scored)}/93 evaluations · {len(endpoints)} paired results and repeats · "
          f"{sum(s['replication']['equal_scores'] for s in endpoints)} identical score triples")
    print(dict(Counter(r["stage"] for r in rows)))
    return rows


def csv_text(rows):
    stream = io.StringIO(newline="")
    items = []
    for r in rows:
        for result in flat([r]):
            run = r["details"][0]
            score, = [s for s in r["scores"] if s["label"]==result["endpoint"]]
            for seed in ("17","29","43"):
                result["control_seed_"+seed] = (score["seeds"].get("controls",{}).get(seed,score["control"])
                                                if "seeds" in score else None)
            result.update(batch="Added 30" if r["id"] in PILOT else "Original 63",
                          task_type=r["task"],family=r["family"],proposal_method=r["baseline"],
                          planned_protocol=r["protocol"],scoring_rule=r["rule"],
                          source_records=GUIDE[r["id"]]["records"],
                          split=run.get("split",""),pilot_method=r["pilot"]["model"],
                          pilot_scores=json.dumps(r["pilot"]["scores"],ensure_ascii=False))
            for name in ("model","control","alt"):
                for measure in ("coverage_rows","coverage_inputs","valid_comparable","matched","agreement_if_valid"):
                    result["mapping_"+name+"_"+measure] = (run["evidence"]["diagnostics"][0][name][measure]
                                                          if r.get("batch")=="mapping9" else None)
            items.append(result)
    writer = csv.DictWriter(stream,fieldnames=list(items[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    return stream.getvalue()


def sync(rows, publish):
    """Update S3 status only. Preserve review choices, local overrides and archived pilot."""
    path,before,data,after = decisions()
    index = {r["id"]:r for r in rows}
    for t in data["items"]:
        k = t["id"]
        if k not in index:
            continue
        r = index[k]
        if k in PILOT and publish:
            t["stage"] = r["stage"]
            if r["scores"]:
                t["limit"] = " ".join(r["notes"])
            else:
                t["limit"] = "The full S3 comparison and repeat are pending. The historical pilot is separate."
        check(t["stage"]==r["stage"],"Decision page out of date "+k)
    if publish:
        payload = json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("</","<\\/")
        write(path,before+payload+after)


def refresh(args, core):
    check_scope()
    package = read_js(NEW,"S3Extra") if NEW.exists() else {}
    current = package.get("added") if isinstance(package,dict) else package
    counts = {k:GUIDE[k]["records"] for k in CORE}
    if args.runs:
        raw = results(args.runs)
        extra = [snapshot(k,raw.get(k)) for k in PILOT]
    else:
        check(current,"No dashboard snapshot")
        extra = current
    rows = combine(core,extra,args.partial)
    csv_data = csv_text(rows)
    if args.export:
        check(shutil.disk_usage(HERE).free>10*1024**3,"Preserve 10 GiB free")
        if current:
            check({r["id"] for r in current if r["scores"] and not obsolete(r["details"][0])} <= raw.keys(),
                  "Refusing to replace a completed run with an empty entry")
        write(NEW,"window.S3Extra = "+json.dumps(dict(originalRecords=counts,added=extra),ensure_ascii=False,
              allow_nan=False,separators=(",",":"))+";\n")
        write(COMBINED,csv_data)
    else:
        check(package["originalRecords"]==counts,"Source counts changed")
        check(current==extra,"Expanded dashboard disagrees with supplied runs")
        check(COMBINED.read_text()==csv_data,"Expanded CSV disagrees with scores")
    sync(rows,args.export)
    return all(r["scores"] for r in rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,help="Directory containing the four new run folders")
    cli.add_argument("--partial",action="store_true",help="Show unfinished evaluations with no scores")
    cli.add_argument("--export",action="store_true",help="Publish the validated result and status pages")
    cli.add_argument("--watch",action="store_true",help="Refresh when a run file changes until all 30 pass")
    args = cli.parse_args()
    if args.export and not args.runs:
        cli.error("--export requires --runs")
    if args.watch and not (args.partial and args.export):
        cli.error("--watch requires --partial and --export")
    core = read_js(HERE/"data.js","S3")
    validate(None,publication=True,rows=core)
    state = None
    while True:
        if args.watch:
            changed = {p:p.stat().st_mtime_ns for p in args.runs.glob("*/results.json")}
            if state==changed:
                time.sleep(20)
                continue
            state = changed
        done = refresh(args,core)
        if done and args.partial:
            args.partial = args.export = False
            refresh(args,core)
        if done or not args.watch:
            break


if __name__=="__main__":
    main()
