"""Maintainer export from the original review workspace. Read-only on audit inputs."""
import argparse
import re
from pathlib import Path
import json

from evidence import check_log, load, read, require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUTS = ROOT / ".cache/harness-pilot/outputs"
TRACKER = OUTPUTS / "source-clone-audit-20261202"
TABLES = OUTPUTS / "table-classification"


def first_log(table):
    v = table["sourceVerification"]
    log = v["comparisonArtifact"]
    path = Path(log["path"])
    retention = Path(str(path) + ".retention.json")
    expected = log["sha256"]
    if retention.is_file():
        saved = load(retention)
        require(saved["tableId"] == table["id"] and saved["originalSha256"] == expected
                and saved["originalRows"] == table["rows"] and saved["retention"] == "failures_only",
                f"Wrong retention record for {table['id']}")
        expected = saved["retainedSha256"]
    observed = check_log(path, table["rows"], expected, retention.is_file())
    require(observed["discrepancy"] == table["discrepant"], table["id"])
    return observed


def followup(case):
    if not case or not case.get("repair"):
        return None
    report = case["repair"]
    folder = (TRACKER / report["report"]).resolve().parent
    if not (folder / "retention-receipt.json").exists() and report.get("validationReceipt"):
        folder = (TRACKER / report["validationReceipt"]).resolve().parent
    rows = case["record"]["expectedRows"]
    if case["number"] in (3, 4):
        validation = load(folder / "harness-validation.json")
        require(validation["tableId"] == case["id"] and validation["status"] == "passed",
                case["id"])
        log = folder / "comparison.jsonl"
        digest = sha(log)
        data = next(folder.glob("*.corrected.csv.gz"))
        data_hash = validation["correctedSha256"]
    else:
        receipt = load(folder / "retention-receipt.json")
        files = {item["role"]: item for item in receipt["retainedArtifacts"]}
        log = Path(files["comparison"]["path"])
        digest = files["comparison"]["sha256"]
        data = Path(files["corrected_or_reviewed_data"]["path"])
        data_hash = files["corrected_or_reviewed_data"]["sha256"]
    require(sha(data) == data_hash, case["id"] + " reviewed file changed")
    return dict(log=check_log(log, rows, digest), dataSha256=data_hash)


def scan():
    cases = {c["id"]: c for c in load(TRACKER / "resolution-cases.json")["cases"]}
    results = {}
    for table in load(TABLES / "classification.json")["tables"]:
        key = table["id"]
        print(table["number"], key, flush=True)
        results[key] = dict(initial=first_log(table), followup=followup(cases.get(key)))
    return results


def clean(value):
    """Keep public citations and findings. Do not publish workstation paths."""
    text = str(value or "")
    text = re.sub(r"\[([^\]]+)\]\((?:file:|/)[^)]*\)", r"\1", text)
    text = re.sub(r"(?:file://)?/(?:Users|home|private|tmp|Volumes|mnt|opt)/[^\s\])]+",
                  lambda m: Path(m.group()).name, text)
    text = re.sub(r"\b[Cc]orpus\b", "collection", text)
    return " ".join(text.split())


def citations(records):
    return [dict(source=clean(e["source"]), locator=clean(e["locator"]),
                 finding=clean(e["finding"])) for e in records if e.get("source")]


def task_record(task, inventory_task):
    bench = task["authorBenchmark"]
    return {
        "id": task["id"], "family": task["reviewedFamily"],
        "decision": task["decision"], "question": clean(task["question"]),
        "target": clean(task["targetAndUnits"]), "support": clean(task["recordSupport"]),
        "rationale": clean(task["familyRationale"]),
        "catalogMetrics": inventory_task["metrics"],
        "benchmark": {
            "status": bench["status"],
            "methods": list(map(clean, bench["methods"])),
            "metrics": list(map(clean, bench["metrics"])),
            "population": clean(bench.get("population")),
            "protocol": clean(bench.get("reportedProtocol")),
            "relevance": clean(bench.get("relevance")),
            "search": clean(bench.get("searchSummary")),
            "citations": citations(bench.get("evidence", [])),
        },
    }


def assemble(scans):
    inventory = load(OUTPUTS.parent / "table-review-state/inventory.json")["inventory"]
    by_id = {r["id"]: r for r in inventory["tables"]}
    tracking = load(TABLES / "current-group-status.json")
    status = {r["id"]: r for r in tracking["tables"]}
    cases = {c["id"]: c for c in load(TRACKER / "resolution-cases.json")["cases"]}
    progress = load(TRACKER / "resolution-progress.json")["cases"]
    removals = {
        66: load(OUTPUTS / "case-24-removal-flag-20261213/disposition.json"),
        67: load(OUTPUTS / "table-67-removal-flag-20261214/disposition.json"),
    }
    michael = load(OUTPUTS / "case-24-orgaicat-entry-review-20261213/case-24-review.json")
    notes = {int(num): note for num, note in re.findall(
        r"^\| (\d+) \| [^|\n]+ \| ([^|\n]+) \|$",
        read(HERE.parent / "source-review-1.5.0.md"), re.M)}
    results = []
    for table in load(TABLES / "classification.json")["tables"]:
        num, key = table["number"], table["id"]
        inv = by_id[key]
        latest = status[key]
        state = latest["status"]
        source = table["source"]
        v = table["sourceVerification"]
        case = cases.get(key, {})
        repair = case.get("repair", {})
        require(v["preparedFile"]["sha256"] == inv["sha256"], key)
        require(case.get("number") == latest["case"] and latest["group"] == table["group"], key)
        if case and state != "excluded":
            require(progress[key]["status"] == state, key)
        outcome = clean(repair.get("summary") or source["recordVerification"])
        concerns = []
        if state == "flagged_for_removal":
            proposal = removals[num]
            require(proposal["tableId"] == key and proposal["scope"] == "entire_table", key)
            outcome = proposal["decision"] + " " + proposal["reason"]
            concerns = michael["openRows"] if num == 66 else proposal["workbookRows"]
        elif state == "excluded":
            outcome = "FlowER was excluded from the repair review. The first comparison is preserved below."
        elif state == "incomplete":
            outcome = clean(source["discrepancies"])
        elif num == 25:
            outcome = "All 49,876 retained rows agree with the CatDRX release for the documented inverse design task."
        elif num == 75:
            outcome = "All 43,441 reactions and three label columns agree with the SynCat export."
        if outcome.startswith("Consistent source-clone finalization"):
            outcome = f"All {table['rows']:,} records reviewed. Source review closed with documented limitations."
        tasks = {t["id"]: t for t in inv["tasks"]}
        require(all(t["id"] == t["reviewedTaskId"] and t["assignedFamily"] == t["reviewedFamily"]
                    for t in table["tasks"]), key)
        record = {
            "number": num, "id": key, "title": table["title"], "group": table["group"],
            "case": latest["case"], "status": state, "rows": table["rows"],
            "outcome": outcome, "note": notes[latest["case"]] if state == "documented_limitation" else "",
            "workbookQuestions": concerns,
            "checked": table["checked"], "matched": table["matched"], "flagged": table["discrepant"],
            "idsExpected": v["sourceIdsExpected"], "idsChecked": v["sourceIdsChecked"],
            "sourceCheck": clean(source["recordVerification"]),
            "historicalFindings": clean(source["discrepancies"]),
            "usability": clean(source["benchmarkUsability"]),
            "releaseUrl": inv["dataUrl"], "releaseSha256": inv["sha256"],
            "sources": [{"name": Path(s["path"]).name, "url": "" if re.search(r"[?&](rlkey|shared_name)=", s["url"]) else s["url"],
                         "sha256": s["sha256"]}
                        for s in v["originalSources"]],
            "historicalCodeSha256": v["comparisonCode"]["sha256"],
            "originalLogSha256": v["comparisonArtifact"]["sha256"],
            "logs": scans[key],
            "tasks": [task_record(t, tasks[t["id"]]) for t in table["tasks"]],
        }
        require(record["outcome"] and record["logs"]["initial"]["discrepancy"] == record["flagged"], key)
        results.append(record)
    return {"version": inventory["release"], "revision": inventory["commit"],
            "asOf": tracking["asOf"], "tables": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "data.js")
    args = parser.parse_args()
    payload = json.dumps(assemble(scan()), indent=2, ensure_ascii=False, allow_nan=False)
    require(not re.search(r"/Users/|/home/|file://|\.cache/|(?:token|signature|api_key)=", payload, re.I),
            "Review local paths or private URLs before exporting")
    args.output.write_text("window.SOURCE_REVIEW = " + payload + ";\n", encoding="utf-8")

