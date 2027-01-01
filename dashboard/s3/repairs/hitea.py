"""Reconstruct S3 table 14 conditions without modifying the released reactions or responses."""
import csv
import gzip
import hashlib
import json
from pathlib import Path


URL = ("https://raw.githubusercontent.com/emmaking-smith/HiTEA/"
       "ccc8cce274e70429498be829dd3bc57754f62265/data/8_SEPT_APPROVED_full_dataset.csv")
SHA256 = "9d3b35b8606538df7fc8dd9104b6dd43188ddc8dc43e3d9d3972e10a621ef889"
RELEASE_SHA256 = "f0e0d0db9f37643bcebb5c9b6a29a9a6a950f7e92c05fc4541a07d9ca3d1d0e9"
# Hash the original sorted JSON payload so gzip timestamps and library versions can vary.
CONDITIONS_SHA256 = "d9eb51d5e569885f8424e2a909c7a4fc7a918cdd82afeabbb820a260fbfef64e"
ROWS = 39_546
CATALYSTS = {
    "catalyst_1_smiles": "catalyst_1_ID_1_SMILES",
    "catalyst_1_id_2_smiles": "catalyst_1_ID_2_SMILES",
    "catalyst_2_smiles": "catalyst_2_ID_1_SMILES",
    "catalyst_2_id_2_smiles": "catalyst_2_ID_2_SMILES",
}
EQUIVALENTS = (
    "Catalyst_1_eq", "Catalyst_2_eq", "Reagent_1_eq", "Reagent_2_eq",
    "Reactant_1_eq", "Reactant_2_eq", "Reactant_3_eq",
)


def _clean(value: str) -> str:
    text = value.strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def _check_payload(payload: bytes) -> None:
    if hashlib.sha256(payload).hexdigest() != CONDITIONS_SHA256:
        raise ValueError("HiTEA conditions differ from the verified S3 inputs")


def validate(path: Path) -> dict:
    """Accept either the historical archive or a rebuild containing exactly the same JSON."""
    with gzip.open(path, "rb") as stream:
        payload = stream.read(13_169_534 + 1)
    _check_payload(payload)
    return json.loads(payload)


def build(release: Path, original: Path, output: Path) -> None:
    """Join the pinned source and release in order, retaining the release sample IDs."""
    for path, expected in ((release, RELEASE_SHA256), (original, SHA256)):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected HiTEA input file {path}")

    conditions = {}
    with gzip.open(release, "rt", encoding="utf-8", newline="") as records, \
            original.open(encoding="utf-8-sig", newline="") as source:
        pairs = zip(csv.DictReader(records), csv.DictReader(source), strict=True)
        for row, raw in pairs:
            key = row["sample_id"]
            if key in conditions or row["source_record_id"] != raw["REACTION_ID"].strip():
                raise ValueError(f"HiTEA sample or source ID mismatch at {key}")
            values = json.loads(row["conditions_json"])
            for name, column in CATALYSTS.items():
                values[name] = _clean(raw[column])
            for column in EQUIVALENTS:
                amount = _clean(raw[column])
                if amount:
                    values[column.lower()] = str(float(amount))
            conditions[key] = {name: value for name, value in values.items() if value}

    if len(conditions) != ROWS:
        raise ValueError(f"Expected {ROWS} HiTEA samples, found {len(conditions)}")
    payload = json.dumps(conditions, sort_keys=True, separators=(",", ":")).encode()
    _check_payload(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(gzip.compress(payload, compresslevel=9, mtime=0))
