"""Compare each retained row to a pinned author file. No network access or writes."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from evidence import require, sha
from verify import RELEASE, registry, snapshot


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def validate_equal(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(validate_equal(v, right[k]) for k, v in left.items())
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, abs_tol=1e-12, rel_tol=0)
    return left == right


def compare_rows(expected, actual, count):
    """Fail on missing, added, reordered or modified records. Ignore only numeric roundoff."""
    checked = 0
    for checked, (want, got) in enumerate(zip(expected, actual, strict=True), 1):
        if not validate_equal(want, got):
            fields = [k for k in want.keys() | got.keys()
                      if k not in got or k not in want or not validate_equal(want[k], got[k])]
            raise ValueError(f"Data row {checked}: differences in {sorted(fields)}")
    require(checked == count, f"Expected {count} rows, checked {checked}")
    return checked


def parquet_rows(path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
        for row in batch.to_pylist():
            yield {k: json.loads(val) if k.endswith("_json") else val for k, val in row.items()}


def orgaicat(path, name):
    from openpyxl import load_workbook
    book = load_workbook(path, read_only=True, data_only=False)
    try:
        rows = iter(book["Sheet1"].values)
        header = next(rows)
        require(len(header) == len(set(header)), "Duplicate workbook header")
        for i, values in enumerate(rows):
            raw = {k: None if v == '' else v for k, v in zip(header, values, strict=True)}
            doi = raw.get("doi")
            parent = "paper:" + doi if doi else "campaign:" + name
            group = "C16:" + digest(parent)[:24]
            bucket = int(digest("2027:" + group)[:16], 16) % 10000
            inputs = {k: v for k, v in raw.items()
                      if re.search("smiles|temperature", k, re.I)
                      and str(v).lower().strip() not in {"", "nan", "blank_cell", "none"}}
            targets = {k: raw[k] for k in ("abs_ee", "p1_ee", "experimental_deltaG")
                       if k in raw and raw[k] is not None}
            yield dict(record_id=f"C16:{name}:{i}", source_id="C16", source_record_id=str(i),
                       parent_id=parent, group_id=group, evidence="reported_measurement",
                       split="train" if bucket < 8000 else "validation" if bucket < 9000 else "test",
                       inputs_json=inputs, targets_json=targets, native_json=raw,
                       context_json=dict(doi=doi, campaign=name, orientation="source-defined",
                                         deltaG_evidence="ratio-derived, not a measured barrier"))
    finally:
        book.close()


def syntemp(path):
    with gzip.open(path, "rt", newline="") as src:
        for i, row in enumerate(csv.DictReader(src)):
            yield dict(orig_index=str(i), r_id="syntemp_" + row["R_ID"], rxn=row["RSMI"],
                       label_0=row["New_R0"], label_1=row["New_R1"], label_2=row["New_R2"])


def catdrx(path, source):
    """Apply the release's component masking and split rules in source order."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.warning")

    @lru_cache(maxsize=65536)
    def canonical(text):
        mol = Chem.MolFromSmiles(text)
        require(mol is not None, "Invalid CatDRX source component")
        return Chem.MolToSmiles(mol, isomericSmiles=True)

    with path.open(newline="", encoding="utf-8") as src:
        for i, raw in enumerate(csv.DictReader(src)):
            response = float(raw["Yield"])
            if response > 100:
                continue
            require(0 <= response <= 100, f"Unexpected yield at index {i}")
            catalyst = canonical(raw["Catalyst_SMILES_new"])
            mask = set(catalyst.split("."))
            inputs = {}
            for role in ("Reactant", "Product", "Reagent"):
                text = canonical(raw[role + "_SMILES_new"])
                inputs[role.lower() + "s"] = ".".join(p for p in text.split(".") if p not in mask)
            if not inputs["reactants"]:
                require(i == 44129, f"Unexpected empty reactants at {i}")
                continue
            lower = min(int(response // 10) * 10, 90)
            inputs["desired_response_pct_interval"] = [lower, lower + 10]
            time = float(raw["Time_h"] or "nan")
            if math.isfinite(time):
                inputs["time_h"] = time
            group = "CATALYST:" + catalyst
            bucket = int(digest(encode([2027, group]))[:8], 16) % 100
            yield dict(
                sample_id="CatDRX_ORD2025:inverse_components:" + digest(encode(str(i))),
                source_id="CatDRX_ORD2025", source_record_id=str(i),
                parent_group=group, native_split=None,
                split="train" if bucket < 80 else "validation" if bucket < 90 else "test",
                inputs_json=inputs,
                targets_json=dict(catalyst_smiles=catalyst, observed_response_pct=response),
                context_json=dict(oracle_scope="measured source candidates only; unmeasured designs have no outcome label",
                                  native_dataset="ORD derivative in CatDRX", source_row=i),
                provenance_json=dict(ord_reaction_id=raw["index"], source_sha256=source["sha256"],
                                     source_url=source["url"], source_locator=f"dataset/ord.csv:row:{i}"))


def compare(number, path):
    row = snapshot()["tables"][number - 1]
    source = row["sources"][0]
    item = registry()[0][row["id"]]["files"][0]
    prepared = RELEASE / item["path"]
    require(sha(path) == source["sha256"], "Wrong source version. Check the source link and SHA-256.")
    require(sha(prepared) == item["sha256"] == row["releaseSha256"], "Prepared file hash mismatch")
    if number == 75:
        with gzip.open(prepared, "rt", newline="") as stream:
            return compare_rows(syntemp(path), csv.DictReader(stream), row["rows"])
    expected = catdrx(path, source) if number == 25 else orgaicat(path, row["id"].split("/")[-1])
    return compare_rows(expected, parquet_rows(prepared), row["rows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, choices=[25, 66, 67, 75])
    parser.add_argument("file", type=Path, help="Local copy of the first source in the table detail")
    args = parser.parse_args()
    print(f"Table {args.number}: {compare(args.number, args.file):,} direct source rows matched.")

