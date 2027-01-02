"""Preserve the patent overlap checks for table 95 with anonymous group numbers.

The two full Lowe match reports are available only in the original review.
Replay uses a frozen group list in release order. The optional export command
lets a reviewer with both reports regenerate that list without RDKit.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

GROUPS = Path(__file__).with_name("mit_groups.jsonl.gz")
GROUP_SHA = "f8ec30227115abd2d000e9b90ba153fb5a3cfeea7c31149213d0e13b625c4090"
CANDIDATES = {
    "legacy": "a4804a2495f96fdb9a0fcd416644a7789e0ede1d73b052bfe0777ba9abe76a0b",
    "snapshot": "cc7235b3ce0aec00dc8b3259ddd589c6c91eaace61e99b4c3afbd58347395cca",
}


def patent(value):
    """Remove document kind suffixes but keep the complete patent number."""
    match = re.fullmatch(r"US0*(\d+)(?:[A-Z]\d?)?", value.strip().upper())
    return "US" + match.group(1) if match else value.strip().upper()


def matches(index, lines):
    docs = set()
    for line in lines:
        link = json.loads(line)
        if link["rowIndex"] != index:
            raise ValueError(f"Patent crosswalk out of order at row {index}")
        for view in ("jin2017", "prepared"):
            for row in (link[view] or {}).get("strict", []):
                docs.add(patent(row[1]))
    return sorted(filter(None, docs))


def verified(path=GROUPS):
    with gzip.open(path, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != GROUP_SHA:
            raise ValueError("USPTO-MIT patent groups differ from the S3 review")
    return path


def export(directory, output):
    files = []
    for kind, expected in CANDIDATES.items():
        path = directory / f"lowe-{kind}-candidates.jsonl.gz"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong Lowe crosswalk for {kind}")
        files.append(path)
    groups = {}
    with gzip.open(files[0]) as first, gzip.open(files[1]) as second, output.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0, compresslevel=6) as stream:
            for index, lines in enumerate(zip(first, second, strict=True)):
                ids = [groups.setdefault(doc, len(groups)) for doc in matches(index, lines)]
                stream.write((json.dumps(ids, separators=(",", ":")) + "\n").encode())
    verified(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.directory, args.output)
