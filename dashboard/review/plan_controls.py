"""Small statistical controls for selected 2.0.0 proposal entries. No model training."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from statistics import mean, median

import pyarrow.parquet as pq
from verify import RELEASE, ROOT, registry, snapshot

YIELDS = {13: "bh-yield", 15: "uspto-yield", 53: "Minot-borylation", 58: "cernak-yield"}
TABLES = sorted([*YIELDS, 16, 17, 18, 21, 28, 73])
SEEDS = (42, 43, 44, 45, 46)


def release_file(number):
    key = snapshot()["tables"][number - 1]["id"]
    (file,) = registry()[0][key]["files"]
    return RELEASE / file["path"]


def check_split(groups, splits):
    assigned = {}
    for group, split in zip(groups, splits, strict=True):
        if (
            not group
            or split not in {"train", "test", "validation"}
            or assigned.setdefault(group, split) != split
        ):
            raise ValueError(f"Invalid or overlapping split for {group!r}")


def numeric(number, check):
    if number in YIELDS:
        path = (
            ROOT
            / ".cache/synrxn/benchmark-types/yield-synrfp"
            / (YIELDS[number] + "-clean.parquet")
        )
        split, target, group = (
            ("random_split", "conversion_fraction", "substrate_group")
            if number == 53
            else ("split", "target_fraction", "group_id")
        )
        columns = [split, target, group] + ([] if number == 53 else ["cohort"])
        scale = 100
    else:
        path = release_file(number)
        split, target, group = (
            "derived_split",
            "target_log10_brenda_record",
            "native_cluster_40",
        )
        columns = [split, target, group]
        scale = 1
    data = pq.read_table(path, columns=columns)
    check_split(data[group].to_pylist(), data[split].to_pylist())
    by_cohort = defaultdict(lambda: defaultdict(list))
    for row in data.to_pylist():
        by_cohort[row.get("cohort", "all")][row[split]].append(
            float(row[target]) * scale
        )
    result = {}
    for name, part in by_cohort.items():
        train, test = part["train"], part["test"]
        if not train or not test:
            raise ValueError(f"No training or test rows in {name}")
        report = {
            "training": len(train),
            "test": len(test),
            "unit": "percentage points" if scale == 100 else "log10 units",
        }
        if not check:
            prediction = median(train)
            report["training_median"] = prediction
            report["MAE"] = mean(abs(y - prediction) for y in test)
        result[name] = report
    return result


def residues(check):
    data = pq.read_table(
        release_file(21),
        columns=[
            "derived_split",
            "split_component",
            "residue_labels_json",
            "enzyme_sequence",
        ],
    )
    check_split(data["split_component"].to_pylist(), data["derived_split"].to_pylist())
    labels = []
    for row in data.to_pylist():
        if row["derived_split"] != "test":
            continue
        y = json.loads(row["residue_labels_json"])
        if len(y) != len(row["enzyme_sequence"]) or not set(y) <= {0, 1}:
            raise ValueError("Residue labels and sequence do not agree")
        labels.append(y)
    result = {"test": len(labels), "without_positives": sum(not any(y) for y in labels)}
    if not check:
        from sklearn.metrics import average_precision_score

        result["protein_macro_AP_uniform"] = mean(
            average_precision_score(y, [0.5] * len(y)) for y in labels if any(y)
        )
    return result


def retrieval(check):
    gallery = sorted(
        {
            x.removeprefix("PMID:")
            for x in pq.read_table(release_file(27), columns=["parent_group"])[
                "parent_group"
            ].to_pylist()
        }
    )
    test = pq.read_table(
        release_file(28),
        columns=["sample_id", "targets_json"],
        filters=[("split", "=", "test")],
    ).to_pylist()
    positives = [
        set(json.loads(r["targets_json"])["relevant_document_ids"]) for r in test
    ]
    if not all(p and p.issubset(gallery) for p in positives):
        raise ValueError("Missing query positives in the collection")
    result = {"test": len(test), "gallery": len(gallery)}
    if not check:
        from random import Random

        scores = []
        for seed in SEEDS:
            rng = Random(seed)
            scores.append(
                mean(
                    len(p.intersection(rng.sample(gallery, 10))) / len(p)
                    for p in positives
                )
            )
        result.update(seeds=SEEDS, recall_at_10=scores, mean_recall_at_10=mean(scores))
    return result


def clustering(check):
    with gzip.open(release_file(73), "rt", encoding="utf-8") as source:
        test = [r["label"] for r in csv.DictReader(source) if r["split"] == "test"]
    result = {"test": len(test), "declared_k": 50}
    if not check:
        from random import Random

        from sklearn.metrics import adjusted_rand_score

        scores = []
        for seed in SEEDS:
            rng = Random(seed)
            scores.append(adjusted_rand_score(test, [rng.randrange(50) for _ in test]))
        result.update(seeds=SEEDS, ARI=scores, mean_ARI=mean(scores))
    return result


def evaluate(number, check):
    report = {21: residues, 28: retrieval, 73: clustering}.get(number)
    return report(check) if report else numeric(number, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table",
        type=int,
        choices=TABLES,
        help="Use 53 for the merged Minot conversion task. Omit for all controls.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify data and split sizes without scoring.",
    )
    args = parser.parse_args()
    reports = {
        n: evaluate(n, args.check) for n in ([args.table] if args.table else TABLES)
    }
    print(
        json.dumps(
            {"check_only": args.check, "tables": reports}, indent=2, allow_nan=False
        )
    )
