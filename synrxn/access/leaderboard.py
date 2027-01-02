"""Build the leaderboards that the explorer shows.

The reference results live in ``leaderboard/baselines.json``. Contributed results
are one JSON file each in ``leaderboard/submissions``. The commands below use only
the standard library, so the workflow in ``.github/workflows/leaderboard.yml`` can
run them without installing SynRXN::

    python synrxn/access/leaderboard.py baselines baseline/result
    python synrxn/access/leaderboard.py validate
    python synrxn/access/leaderboard.py build
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ROOT / "leaderboard" / "baselines.json"
SUBMISSIONS = ROOT / "leaderboard" / "submissions"
OUTPUT = Path(__file__).resolve().parent / "static" / "leaderboard.json"
ROLES = (("primary", "score", "Proposed method"), ("other", "other_score", "Alternative method"),
         ("control", "control_score", "Control"))
REQUIRED = ("evaluation", "method", "score", "submitter", "code")
OPTIONAL = ("paper", "affiliation", "date", "notes")
LINKS = ("code", "paper")


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def rank(entries, better):
    """Order entries by score and number them, giving equal scores one rank.

    :param entries: Entries with a numeric ``score``.
    :param better: ``"Higher"`` or ``"Lower"``, the direction of the metric.
    :return: The entries, best first, each with a ``rank``.
    """
    entries = sorted(entries, key=lambda entry: entry["score"], reverse=better == "Higher")
    position = 0
    for index, entry in enumerate(entries):
        if index == 0 or entry["score"] != entries[index - 1]["score"]:
            position = index + 1
        entry["rank"] = position
    return entries


def ranked(row):
    """Rank the method, its alternative and the control of one results row."""
    entries = [{"method": row[name], "role": role, "score": _number(row[score]), "status": "reference"}
               for name, score, role in ROLES if row.get(name) and _number(row[score]) is not None]
    return rank(entries, row["better"])


def baselines(path):
    """Convert the results table into reference leaderboards.

    :param path: The result folder, or one CSV file with one row per scored evaluation. A folder can
        also hold a ``leaderboard.json`` in a task folder, for results without a table row.
    :return: A dictionary with one record per evaluation.
    """
    path = Path(path)
    files = sorted(path.glob("*/*/results.csv")) if path.is_dir() else [path]
    rows = []
    for name in files:
        with open(name, newline="", encoding="utf-8") as handle:
            rows += list(csv.DictReader(handle))
    rows.sort(key=lambda row: (int(row["task"].split("-")[0]), row["task"]))
    evaluations = []
    for row in rows:
        evaluations.append({
            "id": f"{row['task']}/{row['endpoint']}",
            "task": row["task_type"], "family": row["family"], "dataset": row["dataset"],
            "endpoint": row["endpoint"], "metric": row["metric"], "unit": row["unit"],
            "better": row["better"], "stage": row["stage"], "items": _number(row["items"]),
            "groups": _number(row["groups"]), "group_unit": row["group_unit"],
            "population": row["test_or_pool"], "split": row["split"], "evidence": row["evidence"],
            "notes": row["notes"], "entries": ranked(row),
            "gain": {"value": _number(row["gain_vs_control"]), "lower": _number(row["lower_vs_control"]),
                     "upper": _number(row["upper_vs_control"]), "draws": _number(row["draws"])},
        })
    if path.is_dir():
        for name in sorted(path.glob("*/*/leaderboard.json")):
            evaluations += json.loads(name.read_text(encoding="utf-8"))
        names = path / "shared" / "method-names.json"
        short = json.loads(names.read_text(encoding="utf-8")) if names.exists() else {}
        for item in evaluations:
            for entry in item["entries"]:
                entry["method"] = short.get(entry["method"], entry["method"])
    keys = [item["id"] for item in evaluations]
    if len(keys) != len(set(keys)):
        raise ValueError("Evaluation identifiers are not unique")
    return {"source": "baseline/result", "evaluations": evaluations}


def check(record, known):
    """List the problems of one submission.

    :param record: The decoded submission file.
    :param known: Mapping from evaluation identifiers to their leaderboards.
    :return: A list of messages, empty when the submission is valid.
    """
    if not isinstance(record, dict):
        return ["The file must contain one JSON object."]
    problems = [f"Missing field: {name}" for name in REQUIRED if record.get(name) in (None, "")]
    problems += [f"Unknown field: {name}" for name in record if name not in REQUIRED + OPTIONAL]
    evaluation = known.get(record.get("evaluation"))
    if record.get("evaluation") and evaluation is None:
        problems.append(f"Unknown evaluation: {record['evaluation']}")
    score = record.get("score")
    if score is not None and (isinstance(score, bool) or _number(score) is None):
        problems.append("score must be a finite number")
    for name in LINKS:
        if record.get(name) and not re.fullmatch(r"https://\S+", str(record[name])):
            problems.append(f"{name} must be an https link")
    if record.get("date") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(record["date"])):
        problems.append("date must look like 2027-01-31")
    method = str(record.get("method", "")).strip()
    if evaluation and method and method.casefold() in {entry["method"].casefold() for entry in evaluation["entries"]}:
        problems.append(f"{method!r} is already listed for this evaluation. Use a different method name.")
    return problems


def _submissions():
    for path in sorted(SUBMISSIONS.glob("*.json")):
        try:
            yield path, json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            yield path, error


def validate(annotate=False):
    """Check every submission and return the number of problems found."""
    known = {item["id"]: item for item in json.loads(BASELINES.read_text(encoding="utf-8"))["evaluations"]}
    count, seen = 0, set()
    for path, record in _submissions():
        problems = [f"Invalid JSON: {record}"] if isinstance(record, ValueError) else check(record, known)
        if not problems and (record["evaluation"], record["method"].casefold()) in seen:
            problems = ["Another submission lists the same method for this evaluation."]
        if not problems:
            seen.add((record["evaluation"], record["method"].casefold()))
        for problem in problems:
            count += 1
            name = path.relative_to(ROOT)
            print(f"::error file={name}::{problem}" if annotate else f"{name}: {problem}")
    return count


def build(today=None):
    """Merge the submissions into the reference leaderboards.

    :param today: Date recorded for submissions that carry none.
    :return: The leaderboard data, with every evaluation ranked.
    """
    data = json.loads(BASELINES.read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in data["evaluations"]}
    for path, record in _submissions():
        if isinstance(record, ValueError) or check(record, {key: by_id[key] for key in by_id}):
            continue
        item = by_id[record["evaluation"]]
        item["entries"].append({
            "method": record["method"].strip(), "role": "Submitted", "score": float(record["score"]),
            "status": "submitted", "submitter": record["submitter"], "code": record["code"],
            "paper": record.get("paper", ""), "date": record.get("date", str(today or date.today())),
        })
    for item in data["evaluations"]:
        item["entries"] = rank(item["entries"], item["better"])
    return data


def main(argv):
    command = argv[1] if len(argv) > 1 else "build"
    if command == "baselines":
        data = baselines(argv[2] if len(argv) > 2 else "baseline/result")
        BASELINES.parent.mkdir(exist_ok=True)
        BASELINES.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{len(data['evaluations'])} reference evaluations written to {BASELINES}")
    elif command == "validate":
        problems = validate(annotate="--github" in argv)
        print(f"{problems} problem(s) in {len(list(SUBMISSIONS.glob('*.json')))} submission(s)")
        return 1 if problems else 0
    elif command == "build":
        data = build()
        OUTPUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"{len(data['evaluations'])} leaderboards written to {OUTPUT}")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
