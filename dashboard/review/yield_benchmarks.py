"""Prepare and score the product-aware SynRXN 1.5.0 yield benchmarks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import median
from tempfile import NamedTemporaryFile

from evidence import require, sha
from verify import RELEASE, ROOT, registry, snapshot


OUT = ROOT / ".cache/synrxn/benchmark-types/yield-synrfp"
TABLE_NUMBERS = {"bh": 13, "uspto": 15, "cernak": 58}
ELIGIBLE_ROWS = {"bh": 27438, "uspto": 526449, "cernak": 50668}
SIDES = ("reactants", "agents", "product")
CSV_FIELDS = ["sample_id", "reactants", "reagents", "products", "yield_pct", "source",
              "chemical_split_group", "duplicate_group", "upstream_split"]


def source_file(name):
    number = TABLE_NUMBERS[name]
    row = snapshot()["tables"][number - 1]
    record = registry()[0][row["id"]]
    item, = record["files"]
    path = RELEASE / item["path"]
    require(sha(path) == item["sha256"], f"Wrong release file for table {number}")
    return path, item, row["rows"]


def parse_failures(batch):
    from rdkit import Chem, rdBase

    with rdBase.BlockLogs():
        return [smiles for smiles in batch if Chem.MolFromSmiles(smiles) is None]


def bh_split(frame):
    """Keep transformations together while randomizing within each source cohort."""
    rng = Random(42)
    membership = {}
    for _, cohort in frame.groupby("cohort", sort=True):
        groups = sorted(cohort["group_id"].unique())
        require(len(groups) >= 3, "BH cohort has too few transformations")
        rng.shuffle(groups)
        held_out = max(1, round(0.1 * len(groups)))
        for i, group in enumerate(groups):
            require(group not in membership, "BH transformation spans source cohorts")
            membership[group] = "test" if i < held_out else "validation" if i < 2 * held_out else "train"
    return frame["group_id"].map(membership)


def patent_or_bh(path, name, jobs):
    import pandas as pd

    frame = pd.read_csv(path, usecols=CSV_FIELDS, keep_default_na=False).rename(columns={
        "sample_id": "record_id", "reagents": "agents", "products": "product", "source": "cohort",
        "chemical_split_group": "group_id", "duplicate_group": "replicate_group", "upstream_split": "split",
    })
    require(frame["yield_pct"].between(0, 100).all(), "Unexpected yield outside 0–100 percent")
    require(frame[["reactants", "product"]].ne("").all().all(), "Missing reactant or product")
    distinct = sorted(set().union(*(frame[key].unique() for key in SIDES)) - {""})
    batches = (distinct[i:i + 256] for i in range(0, len(distinct), 256))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rejected = {value for result in pool.map(parse_failures, batches, chunksize=4) for value in result}
    bad = frame[list(SIDES)].isin(rejected)
    failures = frame.loc[bad.any(axis=1), ["record_id", "yield_pct"]].copy()
    failures["reason"] = "structure_parse_failure"
    failures["fields"] = bad.loc[failures.index].apply(
        lambda row: ",".join(key for key in SIDES if row[key]), axis=1
    ) if len(failures) else ""
    frame = frame.loc[~bad.any(axis=1)].copy()
    if name == "bh":
        frame["split"] = bh_split(frame)
    frame["target_fraction"] = frame.pop("yield_pct") / 100
    return frame, failures, len(distinct), len(rejected)


def cernak(path):
    import pandas as pd
    import pyarrow.parquet as pq

    columns = ["record_id", "split", "parent_id", "inputs_json", "targets_json"]
    source = pq.read_table(path, columns=columns).to_pylist()
    train_sizes = {}
    for row in source:
        if row["split"] == "train":
            group = row["parent_id"]
            train_sizes[group] = train_sizes.get(group, 0) + 1
    require(len(train_sizes) == 2, "Unexpected Cernak training panel count")
    validation = min(train_sizes, key=train_sizes.get)
    rows, failures, distinct_components = [], [], set()
    for row in source:
        inputs = json.loads(row["inputs_json"])
        target = float(json.loads(row["targets_json"])["assay_yield_pct"])
        require(math.isfinite(target) and target >= 0, "Invalid Cernak assay value")
        require(inputs["reactants"] and len(inputs["desired_products"]) == 1, "Missing Cernak reaction sides")
        agents = sorted(identifier["value"] for component in inputs["components"]
                        if component["reaction_role"] not in {"REACTANT", "PRODUCT"}
                        for identifier in component["identifiers"] if identifier["type"] == "SMILES")
        distinct_components.update(inputs["reactants"] + inputs["desired_products"] + agents)
        if target > 100:
            failures.append(dict(record_id=row["record_id"], yield_pct=target,
                                 reason="assay_yield_above_100", fields="yield_pct"))
            continue
        group = row["parent_id"]
        replicate = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        rows.append(dict(record_id=row["record_id"], reactants=".".join(inputs["reactants"]),
                         agents=".".join(agents), product=inputs["desired_products"][0],
                         group_id=group, replicate_group=replicate, cohort="Cernak desired-product assay",
                         split="validation" if group == validation else row["split"],
                         target_fraction=target / 100))
    failed_structures = parse_failures(distinct_components)
    require(not failed_structures, "Cernak contains an unparseable component")
    return pd.DataFrame(rows), pd.DataFrame(failures), len(distinct_components), len(failed_structures)


def prepare(name, output_dir, jobs):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path, source, total = source_file(name)
    frame, failures, distinct, invalid = cernak(path) if name == "cernak" else patent_or_bh(path, name, jobs)
    require(len(frame) == ELIGIBLE_ROWS[name] and len(frame) + len(failures) == total, "Unexpected row counts")
    require(frame["record_id"].is_unique and set(frame["split"]) == {"train", "validation", "test"},
            "Invalid IDs or split names")
    require(frame.groupby("group_id")["split"].nunique().max() == 1, "Chemical group crosses splits")
    require(frame.groupby("replicate_group")["split"].nunique().max() == 1, "Replicate group crosses splits")
    summary = dict(benchmark=name, source_table=TABLE_NUMBERS[name], source=source,
                   eligible_rows=len(frame), excluded_rows=len(failures), distinct_smiles=distinct,
                   invalid_smiles=invalid,
                   split_counts={split: int(count) for split, count in frame["split"].value_counts().items()})
    output_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(
        {"benchmark": json.dumps(summary, sort_keys=True)})
    filename = output_dir / f"{name}-yield-clean.parquet"
    with NamedTemporaryFile(dir=output_dir, suffix=".parquet", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        pq.write_table(table, temporary, compression="zstd")
        require(pq.read_table(temporary).equals(table, check_metadata=True), "Parquet round-trip failed")
        os.replace(temporary, filename)
    finally:
        temporary.unlink(missing_ok=True)
    failures.to_csv(output_dir / f"{name}-excluded.csv", index=False)
    print(json.dumps(summary, indent=2))


@lru_cache(maxsize=16384)
def side_tokens(smiles):
    from collections import Counter

    from synkit.IO.chem_converter import smiles_to_graph
    from synrfp.graph.molecule import Molecule
    from synrfp.tokenizers.wl import WLTokenizer

    if not smiles:
        return Counter()
    graph = smiles_to_graph(smiles)
    require(graph is not None, f"Could not build role graph: {smiles}")
    return WLTokenizer().tokens_graph(Molecule.from_nx_graph(graph), 2)


def fingerprint(reactants, agents, product):
    """Encode explicit role graphs, including SMILES with dative bond arrows."""
    from synrfp.encode.core import fingerprint_from_tokens

    context = side_tokens(agents)
    return fingerprint_from_tokens(side_tokens(reactants) + context, side_tokens(product) + context,
                                   preset="regression")


def score(dataset, predictions):
    import pyarrow.parquet as pq
    from synrxn.metrics import evaluate_task

    table = pq.read_table(dataset, columns=["record_id", "cohort", "split", "target_fraction"])
    metadata = json.loads((table.schema.metadata or {}).get(b"benchmark", "{}"))
    name = metadata.get("benchmark")
    require(name in ELIGIBLE_ROWS and len(table) == ELIGIBLE_ROWS[name], "Unknown yield benchmark dataset")
    rows = table.to_pylist()
    require(len({row["record_id"] for row in rows}) == len(rows), "Repeated benchmark record IDs")
    test = {row["record_id"]: row for row in rows if row["split"] == "test"}
    require(len(test) == metadata["split_counts"]["test"], "Unexpected test split count")
    values = {}
    with predictions.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(sorted(reader.fieldnames or []) == ["prediction", "record_id"],
                "The prediction CSV needs record_id and prediction columns")
        for row in reader:
            record_id = row["record_id"]
            require(record_id in test and record_id not in values, f"Unexpected or repeated ID: {record_id}")
            value = float(row["prediction"])
            require(math.isfinite(value), f"Invalid prediction for {record_id}")
            values[record_id] = value
    require(values.keys() == test.keys(), f"Missing predictions for {len(test.keys() - values.keys())} test rows")
    summary = {}
    for cohort in sorted({row["cohort"] for row in test.values()}):
        held_out = [row for row in test.values() if row["cohort"] == cohort]
        reference = [100 * row["target_fraction"] for row in held_out]
        predicted = [100 * values[row["record_id"]] for row in held_out]
        training = [100 * row["target_fraction"] for row in rows
                    if row["split"] == "train" and row["cohort"] == cohort]
        options = {"unit": "percentage points", "cohort_id": cohort}
        summary[cohort] = {
            "model": evaluate_task("yield_conversion", reference, predicted, **options)["metrics"],
            "training_median": evaluate_task(
                "yield_conversion", reference, [median(training)] * len(reference), **options
            )["metrics"],
        }
    print(json.dumps(summary, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("name", choices=TABLE_NUMBERS)
    build.add_argument("--output-dir", type=Path, default=OUT)
    build.add_argument("--jobs", type=int, default=8)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("dataset", type=Path)
    evaluate.add_argument("predictions", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.name, args.output_dir, args.jobs)
    else:
        score(args.dataset, args.predictions)


if __name__ == "__main__":
    main()
