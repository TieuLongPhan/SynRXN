"""Prepare and score the combined SynRXN 1.5.0 Minot conversion benchmark."""

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from random import Random
from statistics import median
from tempfile import NamedTemporaryFile

from evidence import require, sha
from verify import RELEASE, ROOT, registry, snapshot


CAMPAIGNS = (
    (56, "pre-AL", "train"),
    (53, "AL1", "train"),
    (54, "AL2", "validation"),
    (55, "AL3", "test"),
)
BLOCKS = ("reactant_smiles", "reagent_smiles", "catalyst_system_smiles", "solvent_smiles")
OUTPUT = ROOT / ".cache/synrxn/benchmark-types/yield-synrfp/Minot-borylation-clean.parquet"
SPLITS = ("random_split", "chronological_split")
EXPECTED = {
    "random_split": {"train": 4880, "validation": 514, "test": 574},
    "chronological_split": {"train": 4054, "validation": 954, "test": 960},
}


def random_split(rows):
    """Assign whole canonical substrates to splits within each campaign."""
    groups = defaultdict(set)
    for row in rows:
        groups[row["campaign"]].add(row["substrate_group"])
    rng = Random(42)
    membership = {}
    for _, campaign, _ in CAMPAIGNS:
        substrates = sorted(groups[campaign])
        rng.shuffle(substrates)
        held_out = round(len(substrates) * 0.1)
        for split, subset in (
            ("test", substrates[:held_out]),
            ("validation", substrates[held_out:2 * held_out]),
            ("train", substrates[2 * held_out:]),
        ):
            for substrate in subset:
                require(substrate not in membership, "Substrate appears in multiple campaigns")
                membership[substrate] = split
    require(len(membership) == 93, "Unexpected number of substrate groups")
    return membership


def screening_rows():
    import pyarrow.parquet as pq
    from rdkit import Chem

    @lru_cache(maxsize=None)
    def canonical_substrate(smiles):
        mol = Chem.MolFromSmiles(smiles)
        require(mol is not None, f"Invalid substrate SMILES: {smiles}")
        return Chem.MolToSmiles(mol, isomericSmiles=True)

    tables, _ = registry()
    review = {row["number"]: row for row in snapshot()["tables"]}
    sources, rows = {}, []
    literature_count = 0
    for number, campaign, chronological_split in CAMPAIGNS:
        key = review[number]["id"]
        record = tables[key]
        require(record["task_ids"].count("yield_conversion") == 1, f"Missing conversion task for {key}")
        source, = record["files"]
        path = RELEASE / source["path"]
        require(sha(path) == source["sha256"], f"Wrong source file for {key}")
        sources[number] = {"id": key, **source}
        columns = ["record_id", "inputs_json", "targets_json", "native_json"]
        source_rows = pq.read_table(path, columns=columns).to_pylist()
        require(len(source_rows) == record["rows"], f"Wrong source row count for {key}")
        for row in source_rows:
            native = json.loads(row["native_json"])
            if native["source_type"] == "literature":
                literature_count += 1
                continue
            require(native["source_type"] == "screening" and native["conversion_determination"] == "lcms",
                    f"Unexpected measurement for {row['record_id']}")
            inputs = json.loads(row["inputs_json"])
            target = json.loads(row["targets_json"])["sum_mono_bo_conv"]
            require(type(target) in (float, int) and 0 <= target <= 1,
                    f"Invalid conversion for {row['record_id']}")
            reactant = inputs["startingmat_1_smiles"]
            reagents = [value for name, value in sorted(inputs.items())
                        if name.endswith("_smiles") and name.startswith(("reagent_", "additive_")) and value]
            catalyst_system = [value for name, value in sorted(inputs.items())
                               if name.endswith("_smiles") and name.startswith(("catalyst_", "ligand_")) and value]
            solvents = [value for name, value in sorted(inputs.items())
                        if name.startswith("solvent_") and name.endswith("_smiles") and value]
            require(reactant and reagents and catalyst_system and solvents,
                    f"Missing required ingredient block for {row['record_id']}")
            rows.append(dict(
                record_id=row["record_id"], experiment_id=native["rxn_id"], source_table=number,
                campaign=campaign, chronological_split=chronological_split,
                substrate_group=canonical_substrate(reactant), reactant_smiles=reactant,
                reagent_smiles=".".join(reagents), catalyst_system_smiles=".".join(catalyst_system),
                solvent_smiles=".".join(solvents), conversion_fraction=float(target),
            ))
    require(literature_count == 873 and len(rows) == 5992, "Unexpected screening or literature row count")
    require(all(len({r[key] for r in rows}) == len(rows) for key in ("record_id", "experiment_id")),
            "Repeated experiment identifiers")
    return rows, sources, literature_count


def prepare(output):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from synkit.IO.chem_converter import smiles_to_graph
    from synrfp.encode.core import fingerprint_from_tokens
    from synrfp.graph.molecule import Molecule
    from synrfp.tokenizers.wl import WLTokenizer

    @lru_cache(maxsize=None)
    def wl_block(smiles):
        graph = smiles_to_graph(smiles)
        if graph is None:
            return None
        tokens = WLTokenizer().tokens_graph(Molecule.from_nx_graph(graph), 2)
        bits = fingerprint_from_tokens(tokens, {}, bits=512, mode="union", seed=1)
        return np.packbits(bits, bitorder="big").tobytes()

    rows, sources, literature = screening_rows()
    membership = random_split(rows)
    clean, excluded = [], {}
    for row in rows:
        blocks = {name: wl_block(row[name]) for name in BLOCKS}
        missing = [name for name, value in blocks.items() if value is None]
        if missing:
            excluded[row["record_id"]] = missing
            continue
        clean.append({**row, "random_split": membership[row["substrate_group"]],
                      "wl_bits": b"".join(blocks.values())})
    require(len(clean) == 5968 and len(excluded) == 24, "Unexpected number of encodable experiments")
    for name in SPLITS:
        require(Counter(row[name] for row in clean) == EXPECTED[name], f"Wrong split sizes for {name}")
        require(len({(row["substrate_group"], row[name]) for row in clean}) == 93,
                f"Substrate group crosses {name}")
    table = pa.Table.from_pylist(clean)
    index = table.schema.get_field_index("wl_bits")
    table = table.set_column(index, "wl_bits", table["wl_bits"].cast(pa.binary(256)))
    metadata = dict(
        benchmark="minot_borylation_conversion", task="yield_conversion", release="1.5.0",
        source_files=json.dumps(sources, sort_keys=True), excluded_literature_rows=str(literature),
        excluded_parser_rows=json.dumps(excluded, sort_keys=True),
        fingerprint="WL radius 2, pooled token support, parity seed 1, 512 bits per block, big bit order",
        blocks=json.dumps(BLOCKS), package_versions=json.dumps(
            {name: version(name) for name in ("numpy", "pyarrow", "rdkit", "synkit", "synrfp")}),
    )
    table = table.replace_schema_metadata(metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".parquet", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        pq.write_table(table, temporary, compression="zstd")
        require(pq.read_table(temporary).equals(table, check_metadata=True), "Parquet round-trip failed")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(output)


def score(dataset, predictions, split):
    import pyarrow.parquet as pq
    from synrxn.metrics import evaluate_task

    columns = ["record_id", split, "substrate_group", "conversion_fraction"]
    rows = pq.read_table(dataset, columns=columns).to_pylist()
    require(Counter(row[split] for row in rows) == EXPECTED[split], "Unexpected benchmark split counts")
    require(len({row["record_id"] for row in rows}) == len(rows), "Repeated benchmark record IDs")
    require(len({(row["substrate_group"], row[split]) for row in rows}) == 93,
            "Substrate group crosses evaluation partitions")
    train = [row["conversion_fraction"] for row in rows if row[split] == "train"]
    test = {row["record_id"]: row for row in rows if row[split] == "test"}
    values = {}
    with predictions.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and set(reader.fieldnames) == {"record_id", "prediction"},
                "The prediction CSV needs record_id and prediction columns")
        for row in reader:
            record_id = row["record_id"]
            require(record_id in test and record_id not in values, f"Unexpected or repeated ID: {record_id}")
            value = float(row["prediction"])
            require(math.isfinite(value), f"Invalid prediction for {record_id}")
            values[record_id] = value
    require(values.keys() == test.keys(), f"Missing predictions for {len(test.keys() - values.keys())} test rows")
    reference = [100 * row["conversion_fraction"] for row in test.values()]
    predicted = [100 * values[record_id] for record_id in test]
    control = [100 * median(train)] * len(test)
    groups = [row["substrate_group"] for row in test.values()]
    results = {}
    for name, outputs in (("model", predicted), ("training_median", control)):
        per_substrate = defaultdict(list)
        for group, target, estimate in zip(groups, reference, outputs, strict=True):
            per_substrate[group].append(abs(target - estimate))
        metrics = evaluate_task("yield_conversion", reference, outputs, unit="percentage points")["metrics"]
        metrics["substrate_macro_mae"] = sum(sum(v) / len(v) for v in per_substrate.values()) / len(per_substrate)
        results[name] = metrics
    print(json.dumps({"split": split, "test_substrates": len(set(groups)), **results},
                     indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--output", type=Path, default=OUTPUT)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("--dataset", type=Path, default=OUTPUT)
    evaluate.add_argument("--split", choices=SPLITS, default="random_split")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output)
    else:
        score(args.dataset, args.predictions, args.split)


if __name__ == "__main__":
    main()
