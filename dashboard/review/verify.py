"""Offline checks of the review snapshot and the versioned release, Python 3.11+."""
import argparse
import csv
import gzip
import io
import json
import re
from collections import Counter
from pathlib import Path

from evidence import check_log, load, read, require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = ROOT / "Data/releases/1.5.0"
EXPECTED = dict(clean=47, resolved=23, documented_limitation=19, incomplete=2,
                flagged_for_removal=2, excluded=2)


def snapshot():
    text = read(HERE / "data.js")
    prefix = "window.SOURCE_REVIEW = "
    require(text.startswith(prefix) and text.endswith(";\n"), "Invalid review data wrapper")
    return json.loads(text[len(prefix):-2])


def registry():
    families = ROOT / "Data/families"
    tasks = {}
    primary = set()
    for path in families.glob("*/*/task.json"):
        task = load(path)["task"]
        require(task["id"] not in tasks, f"Repeated task in {path}")
        tasks[task["id"]] = task
    for path in families.glob("**/table.json"):
        entry = load(path)
        if entry["role"] == "primary":
            primary.add(entry["namespace"] + ":" + entry["key"])
    tables = {t["namespace"] + ":" + t["key"]: t for t in load(RELEASE / "tables.json")["tables"]}
    return {key: tables[key] for key in primary & tables.keys()}, tasks


def count_rows(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if path.suffix == ".parquet":
        return sum(batch.num_rows for batch in pq.ParquetFile(path).iter_batches())
    if path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rb") as f:
            return sum(1 for line in f if line.strip())
    if path.suffix == ".zst":
        stream = pa.input_stream(str(path), compression="zstd")
    else:
        stream = gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")
    csv.field_size_limit(256 * 1024 * 1024)
    with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        return sum(1 for row in reader if row)


def validate(data, tables, tasks):
    records = data["tables"]
    require(data["version"] == "1.5.0", "Wrong release")
    require(len(records) == len(tables) == 95 and {r["id"] for r in records} == tables.keys(),
            "Missing or duplicate primary table")
    require([r["number"] for r in records] == list(range(1, 96)), "Table order changed")
    require(sorted(r["case"] for r in records if r["case"]) == list(range(1, 44)), "Case IDs")
    require(Counter(r["status"] for r in records) == EXPECTED, "Unexpected decision totals")
    require(Counter(r["group"] for r in records) == dict(A=18, B=9, C=2, D=20, E=43, F=3),
            "Unexpected groups")
    for status, numbers in {"flagged_for_removal": [66, 67], "excluded": [4, 5],
                            "incomplete": [87, 89]}.items():
        require([r["number"] for r in records if r["status"] == status] == numbers, status)
    families, benchmarks = set(), Counter()
    for row in records:
        key = row["id"]
        item = tables[key]
        require(row["outcome"].strip() and row["sourceCheck"].strip(), key + " missing reason")
        require(bool(row["note"]) == (row["status"] == "documented_limitation"), key + " note")
        require(len(row["workbookQuestions"]) == {66: 42, 67: 11}.get(row["number"], 0), key)
        require(row["rows"] == item["rows"] == row["checked"] == row["matched"] + row["flagged"], key)
        require(row["releaseSha256"] == item["source_file"]["sha256"], key + " input hash")
        require(row["sources"] and all((not s["url"] or s["url"].startswith("https://")) and
                re.fullmatch("[a-f0-9]{64}", s["sha256"]) for s in row["sources"]), key + " sources")
        initial = row["logs"]["initial"]
        require(initial["discrepancy"] == row["flagged"], key + " original comparison totals")
        require(bool(row["logs"]["followup"]) == bool(row["case"] and row["case"] > 2), key + " follow-up")
        for log in [initial] + ([row["logs"]["followup"]["log"]] if row["logs"]["followup"] else []):
            require(log["scope"] in ("complete", "exceptions"), key + " log scope")
            expected = row["rows"] if log["scope"] == "complete" else row["flagged"]
            require(log["rows"] == expected == log["matched"] + log["discrepancy"], key + " log size")
        require(Counter(a["id"] for a in row["tasks"]) == Counter(item["task_ids"]), key + " tasks")
        for task in row["tasks"]:
            ref = tasks[task["id"]]
            require(ref["family_id"] == task["family"] and ref["metrics"] == task["catalogMetrics"],
                    key + " task family or catalog metrics")
            families.add(task["family"])
            bench = task["benchmark"]
            benchmarks[bench["status"]] += 1
            require(task["rationale"] and task["target"] and bench["citations"], key + " task evidence")
            if bench["status"] == "reported":
                require(bench["metrics"] and bench["methods"], key + " author benchmark")
    require(benchmarks == dict(reported=57, not_reported=74, pending=2) and len(families) == 12,
            "Unexpected benchmark or family totals")
    require(sum(r["rows"] for r in records) == 5_474_352, "Unexpected total rows")


def verify_files(records, registry_tables, recount):
    checked = 0
    for table in records:
        total = 0
        for item in registry_tables[table["id"]]["files"]:
            path = RELEASE / item["path"]
            require(path.stat().st_size == item["bytes"] and sha(path) == item["sha256"],
                    f"Release file changed: {item['path']}")
            checked += 1
            if recount:
                total += count_rows(path)
        if recount:
            require(total == table["rows"], f"{table['id']}: counted {total}, expected {table['rows']}")
            print(f"{table['number']:02}  {total:>8,}  {table['id']}", flush=True)
    print(f"Verified {checked} release files against tables.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", action="store_true", help="Read every release row. Requires PyArrow.")
    parser.add_argument("--log", nargs=3, metavar=("TABLE", "PHASE", "FILE"),
                        help="Check a retained JSONL or JSONL.GZ file, phase initial or followup")
    parser.add_argument("--source", nargs=3, metavar=("TABLE", "INDEX", "FILE"),
                        help="Check an original file against its saved hash, numbered from 1")
    args = parser.parse_args()
    data = snapshot()
    tables, tasks = registry()
    validate(data, tables, tasks)
    print("Checked 95 primary tables, 133 assignments, 12 families and all decision totals.")
    verify_files(data["tables"], tables, args.rows)
    if args.source:
        number, index, path = args.source
        require(1 <= int(number) <= 95, "Unknown table")
        files = data["tables"][int(number)-1]["sources"]
        require(1 <= int(index) <= len(files), "Unknown source file number")
        source = files[int(index)-1]
        require(sha(path) == source["sha256"], "Original file hash mismatch")
        print("File matches the saved source:", source["name"])
    if args.log:
        number, phase, path = args.log
        require(phase in ("initial", "followup") and 1 <= int(number) <= 95, "Invalid log selection")
        row = data["tables"][int(number)-1]
        log = row["logs"][phase]
        require(log is not None, "No such comparison")
        if phase == "followup":
            log = log["log"]
        actual = check_log(Path(path), row["rows"], log["sha256"], log["scope"] == "exceptions")
        require(actual == log, "Log counts differ")
        print("Retained comparison verified", actual)
    print("Scope: release integrity and recorded decisions. Run compare_sources.py for original files.")


if __name__ == "__main__":
    main()

