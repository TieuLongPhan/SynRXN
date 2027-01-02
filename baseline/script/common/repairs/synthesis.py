"""Minimal corrected tables consumed by S3, independent of gzip metadata."""
import csv
import gzip
import hashlib
import io
from pathlib import Path

from . import mit, uspto50

# These are digests of the five benchmark columns in the archived corrections,
# serialized in release order with the CSV writer below.
CONTENT_SHA = {
    94: "f78086cbf5fe1c6e0679d3b4e2f0b4f1a13f5e46436b5ebd42d2acb45c4823ec",
    95: "268773cb3736e7c0a234d9ff236df49f7910e241ee0c5606fbca24787097736a",
}
ROWS = {94: 50_016, 95: 479_035}


def filename(number):
    return f"synthesis-{number}.csv.gz"


def validate(number: int, path: Path) -> Path:
    with gzip.open(path, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CONTENT_SHA[number]:
            raise ValueError(f"Table {number} differs from the verified S3 inputs")
    return path


def build(number: int, release: Path, original: Path, output: Path) -> None:
    module = {94: uspto50, 95: mit}[number]
    fields = ["r_id", "split", "aam", "original_aam", "source" if number == 94 else "rc"]
    with output.open("xb") as raw, \
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=1) as zipped, \
            io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        count = 0
        for count, row in enumerate(module.rows(release, original), 1):
            writer.writerow(row)
    if count != ROWS[number]:
        raise ValueError(f"Unexpected row count {count} for table {number}")
    validate(number, output)
