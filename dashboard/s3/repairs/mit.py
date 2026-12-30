"""Restore Jin's atom numbering and apply the reviewed USPTO-MIT corrections."""
import csv
import gzip
import io
import json
from pathlib import Path
from zipfile import ZipFile


URL = ("https://raw.githubusercontent.com/wengong-jin/nips17-rexgen/"
       "fb7dea369b0721b88cd0133a7d66348d244f65d3/USPTO/data.zip")
SHA256 = "6d94a136e11f76fe464430cb95d1ae6db37b6ca352161ca4edddd9e6fe76a88a"


def _source(archive):
    # The release concatenates these members in split order, not ZIP order.
    for split in ("train", "valid", "test"):
        with io.TextIOWrapper(archive.open(f"data/{split}.txt"), encoding="utf-8") as lines:
            for line in lines:
                fields = line.split()
                if not fields:
                    continue
                reaction, *labels = fields
                pairs = [tuple(map(int, pair.split("-")))
                         for label in labels for pair in label.split(";")]
                yield split, reaction, str(pairs)


def _apply(reaction, edits):
    """Offsets refer to zero-based slices of the original mapped reaction."""
    boundary = len(reaction)
    for start, stop, replacement in reversed(edits):
        if not 0 <= start <= stop <= boundary:
            raise ValueError("Invalid or overlapping USPTO-MIT edit")
        reaction = reaction[:start] + replacement + reaction[stop:]
        boundary = start
    return reaction


def rows(release: Path, original: Path):
    """Pair the pinned release and source before changing any bond labels."""
    edits = json.loads(Path(__file__).with_name("mit_edits.json").read_text(encoding="utf-8"))
    if len(edits) != 37 or sum("center" in change for change in edits.values()) != 25:
        raise ValueError("Incomplete USPTO-MIT correction list")
    count = 0
    with gzip.open(release, "rt", encoding="utf-8", newline="") as src, ZipFile(original) as archive:
        rows_in_order = zip(csv.DictReader(src), _source(archive), strict=True)
        for count, (row, (split, reaction, center)) in enumerate(rows_in_order, 1):
            key = f"uspto_mit_{count}"
            if (row["r_id"], row["split"], row["rc"]) != (key, split, center):
                raise ValueError(f"USPTO-MIT row, split or original center mismatch at {key}")
            change = edits.pop(key, None)
            if change:
                reaction = _apply(reaction, change["edits"])
                if "center" in change:
                    center = str([tuple(pair) for pair in change["center"]])
            yield dict(r_id=key, split=split, aam=reaction, original_aam=row["aam"], rc=center)
    if count != 479035 or edits:
        raise ValueError("Incomplete USPTO-MIT source or unused corrections")
