"""Read preserved row comparisons without executing any code from a source archive."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def check_log(path, total, expected, exceptions_only=False):
    """Hash the on-disk log and independently count its distinct zero-based rows."""
    path = Path(path)
    digest = sha(path)
    require(digest == expected, f"{path.name}: comparison file hash mismatch")
    status = Counter(matched=0, discrepancy=0)
    seen = bytearray(total)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        for line in stream:
            row = json.loads(line)
            i = row["rowIndex"]
            require(type(i) is int and 0 <= i < total and not seen[i],
                    f"{path.name}: invalid or repeated row {i}")
            seen[i] = 1
            require(row["status"] in status, f"{path.name}: unknown result at {i}")
            status[row["status"]] += 1
    if exceptions_only:
        require(not status["matched"], f"{path.name}: expected only discrepancies")
    else:
        require(all(seen), f"{path.name}: expected {total} rows, found {sum(seen)}")
    return {"sha256": digest, "scope": "exceptions" if exceptions_only else "complete",
            "rows": sum(seen), **status}

