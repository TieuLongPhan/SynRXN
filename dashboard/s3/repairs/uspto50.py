"""Restore stereochemistry for table 94 while preserving the audited splits.

The review compared both reaction sides with and without stereochemistry.
stereo_indices.txt lists the zero-based rows that agreed only when ignoring
stereochemistry. It records individual positions and inclusive ranges in
train, validation, test order. Only those rows use the original GLN mapping.
"""
import csv
import gzip
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile


URL = "https://ndownloader.figshare.com/files/45206101"
SHA256 = "0f3871191a47f234ba5f5f48fca7fea08169718fe6d057c998a7588d8372f5c8"
MEMBERS = (("raw_train.csv", "train"), ("raw_val.csv", "valid"), ("raw_test.csv", "test"))


def stereo_indices():
    indices = set()
    for token in Path(__file__).with_name("stereo_indices.txt").read_text("ascii").split():
        first, _, last = token.partition("-")
        start, end = int(first), int(last or first)
        if not 0 <= start <= end < 50016:
            raise ValueError(f"Invalid USPTO-50K row range {token}")
        indices.update(range(start, end + 1))
    if len(indices) != 10309:
        raise ValueError("Expected 10,309 USPTO-50K stereochemistry corrections")
    return indices


def _source(archive):
    for filename, split in MEMBERS:
        with archive.open(filename) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
            for item in csv.DictReader(stream):
                yield split, item["id"], item["reactants>reagents>production"]


def rows(release: Path, original: Path):
    """Yield the reviewed S3 fields in release order, checking every GLN row."""
    with original.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected GLN USPTO-50K archive")
    restore = stereo_indices()
    with ZipFile(original) as archive, gzip.open(release, "rt", encoding="utf-8", newline="") as stream:
        aligned = zip(csv.DictReader(stream), _source(archive), strict=True)
        for index, (row, (split, patent, mapping)) in enumerate(aligned):
            key = f"uspto_50k_{index + 1}"
            if (row["r_id"], row["split"], row["source"]) != (key, split, patent):
                raise ValueError(f"USPTO-50K ID, split or patent mismatch at {key}")
            yield {
                "r_id": key,
                "split": split,
                "aam": mapping if index in restore else row["aam"],
                "original_aam": row["aam"],
                "source": patent,
            }
