"""Check the shared benchmark results offline, without installing model packages."""
import csv
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
CHECKS = (
    ("s3/check.py", "--paper"),
    ("s3/lineage.py", "--expanded", "--files"),
    ("s3/extension/overlap.py",),
    ("s3/extend.py",),
    ("s3/test_extension.py",),
    ("s3/test_repairs.py",),
    ("s4/check_snapshot.py",),
    ("s4/test_expanded.py",),
    ("s4/paper.py",),
)


def scores(filename, task_column, score_column):
    """Key each result by evaluation and endpoint, since one task can have several scores."""
    result = {}
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row[task_column], row["endpoint"]
            if key in result:
                raise ValueError(f"Duplicate result in {filename} for {key}")
            result[key] = {field: row[field] for field in (
                "family", "stage", "batch", "unit", "better", "primary", "control", "other",
                "control_score", "other_score", "groups", "group_unit", "draws", "population_check",
            )}
            result[key]["primary_score"] = row[score_column]
    return result


def compare_exports():
    s3 = scores("s3/all-results.csv", "task", "score")
    s4 = scores("s4/expanded/comparisons.csv", "id", "primary_score")
    if s3.keys() != s4.keys():
        raise ValueError(f"Results present in only one export: {sorted(s3.keys() ^ s4.keys())}")
    for key, values in s3.items():
        for field, value in values.items():
            if value != s4[key][field]:
                raise ValueError(f"Different {field} for {key}: S3 {value!r}, S4 {s4[key][field]!r}")
    count = len({task for task, _ in s3})
    if (count, len(s3)) != (93, 114):
        raise ValueError(f"Unexpected coverage of {count} evaluations and {len(s3)} scores")
    print(f"PASS · {count} evaluations and {len(s3)} scores agree across S3 and S4")


if __name__ == "__main__":
    for script, *args in CHECKS:
        print("Checking", script, *args, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-S", "-E", "-X", "utf8", str(HERE / script), *args],
            cwd=HERE.parent, check=True,
        )
    compare_exports()
