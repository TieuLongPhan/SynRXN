"""Verify EnzymeMap input overlap. Use --write to refresh the checked-in counts."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[3] / "Data/releases/1.5.0"
RESULT = HERE.parents[2] / "result"
OUTPUT = RESULT / "shared/overlap.json"
TABLES = (3, 1, 2, 72)


def reaction_key(value):
    left, right = value.split(">>")
    if not left or not right:
        raise ValueError("Incomplete reaction")
    return tuple(tuple(sorted(side.split("."))) for side in (left, right))


def audit():
    scope = json.loads((RESULT / "shared/sources.json").read_text())
    sources = {row["number"]: row for row in scope["tables"]}
    registered = json.loads((RELEASE / "tables.json").read_text())
    registry = {r["namespace"] + ":" + r["key"]: r for r in registered["tables"]}
    if scope["release"] != "1.5.0":
        raise ValueError("Wrong S3 release")
    details, comparisons = [], []
    anchor = Counter()
    shared = set()
    for n in TABLES:
        src = sources[n]
        entry = registry[src["table"]]
        file, = entry["files"]
        path = RELEASE / file["path"]
        if src["files"] != entry["files"] or sha256(path.read_bytes()).hexdigest() != file["sha256"]:
            raise ValueError(f"Changed source file for table {n}")
        matches = Counter()
        count = 0
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = reaction_key(row["rxn"])
                count += 1
                if n == 3:
                    anchor[key] += 1
                elif key in anchor:
                    matches[key] += 1
        if count != entry["rows"]:
            raise ValueError(f"Wrong row count for table {n}")
        details.append(dict(table=n, name=src["name"], rows=count, sha256=file["sha256"]))
        if n != 3:
            shared.update(matches)
            comparisons.append(dict(other_table=n, shared_reactions=len(matches),
                                    rows_in_3=sum(anchor[k] for k in matches),
                                    rows_in_other=sum(matches.values())))
    return dict(
        release=scope["release"], anchor_table=3, sources=details,
        match="Sort the dot-separated molecules on each side of rxn. Preserve direction, "
              "multiplicity and the exact SMILES text of each molecule.",
        meaning="A shared reaction is a distinct matching pair of input sides. Counts include all "
                "splits. Equal inputs do not prove that assays, labels or source records are identical. "
                "Different SMILES for the same structure can be missed.",
        comparisons=comparisons,
        union=dict(shared_reactions=len(shared), rows_in_3=sum(anchor[k] for k in shared)),
        counting="Count each matching row once per table. A table 3 row can match multiple tables. "
                 "The union counts that row once."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate overlap.json after verifying inputs")
    args = parser.parse_args()
    result = audit()
    if args.write:
        OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if json.loads(OUTPUT.read_text()) != result:
        raise SystemExit("Stored overlap counts or definitions differ from the release audit")
    print("Verified", sum(s["rows"] for s in result["sources"]), "rows across four tables.")
    for comparison in result["comparisons"]:
        print(comparison)
    print("Union", result["union"])
