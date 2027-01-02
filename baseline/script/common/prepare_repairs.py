"""Rebuild the seven S3 evaluations' inputs from release 1.5.0 and pinned originals."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from repairs import hitea, mit, patents, synthesis, uspto50

HERE = Path(__file__).resolve().parent
RESULT = HERE.parents[1] / "result"
RELEASE = HERE.parents[2] / "Data/releases/1.5.0"
ORIGINALS = {
    14: (hitea, "8_SEPT_APPROVED_full_dataset.csv"),
    94: (uspto50, "gln-uspto50k.zip"),
    95: (mit, "jin2017-uspto.zip"),
}
FIELDS = "assays_hitea.json.gz"


def reserve(parent):
    # Allow room for an in-progress table while preserving the 10 GB reserve.
    if shutil.disk_usage(parent).free <= 10_000_000_000 + 256 * 1024**2:
        raise OSError("Stopped at the 10 GB free space reserve")


def check_file(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}. Check the source version.")


def release_files():
    data = json.loads((RESULT / "shared/sources.json").read_text(encoding="utf-8"))
    found = {}
    for item in data["tables"]:
        number = item["number"]
        if number in ORIGINALS:
            entry, = item["files"]
            path = RELEASE / entry["path"]
            check_file(path, entry["sha256"])
            found[number] = path
    if found.keys() != ORIGINALS.keys():
        raise ValueError("Missing a required table in all-sources.json")
    return found


def source_file(number, directory, fetch):
    spec, name = ORIGINALS[number]
    target = directory / name
    if target.exists():
        check_file(target, spec.SHA256)
        return target
    if not fetch:
        raise FileNotFoundError(f"Provide {target} from {spec.URL} or run with --fetch")
    directory.mkdir(parents=True, exist_ok=True)
    reserve(directory)
    print(f"Downloading table {number} from {spec.URL}", flush=True)
    with TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / name
        with urlopen(spec.URL, timeout=120) as response, staged.open("xb") as stream:
            while block := response.read(1024 * 1024):
                reserve(directory)
                stream.write(block)
        check_file(staged, spec.SHA256)
        target.hardlink_to(staged)
    return target


def verify(directory):
    """Check the actual data, including all rows and group memberships."""
    hitea.validate(directory / FIELDS)
    patents.verified()
    for number in synthesis.ROWS:
        synthesis.validate(number, directory / synthesis.filename(number))


def check_results(directory):
    """Check populations separately from numerical agreement with the archived run."""
    from report import read_records, run_paths
    runs = run_paths(directory.parent)
    records = read_records()
    expected = {row["id"]: row for row in records if row["number"] in ("14", "94", "95")}
    scored = []
    for section in ("hitea", "transformations"):
        scored.extend(json.loads((directory / (section + ".json")).read_text(encoding="utf-8")))
    if len(scored) != 7 or len(expected) != 7 or {s["id"] for s in scored} != expected.keys():
        raise ValueError("Expected all seven evaluated tasks on tables 14, 94 and 95")
    close = 0
    for result in scored:
        key = result["id"]
        details = expected[key]["details"][0]
        saved = expected[key]["scores"][0]["paired"]
        actual = json.loads(runs[key].read_text(encoding="utf-8"))
        for field in ("train_sha256", "validation_sha256", "test_sha256", "split_counts", "test", "panels"):
            if field in details and actual.get(field) != details[field]:
                raise ValueError(f"Changed {field} for {key}")
        for field in ("label", "items", "groups", "grouping"):
            if result[field] != saved[field]:
                raise ValueError(f"Changed {field} for {key}")
        values = result["scores"]
        if len(values) != 3 or not all(map(math.isfinite, values)):
            raise ValueError(f"Expected three finite scores for {key}")
        close += sum(math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-8)
                     for x, y in zip(values, saved["scores"], strict=True))
        print(f"{key} · new {values} · archived {saved['scores']}")
    print(f"Verified 7 evaluations and their populations. {close}/21 scores match within tolerance.")


def prepare(directory, sources, fetch):
    if directory.exists():
        raise FileExistsError(f"Use a new output directory or --check to verify {directory}")
    release = release_files()
    patents.verified()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        output = Path(temp) / "prepared"
        output.mkdir()
        for number in ORIGINALS:
            original = source_file(number, sources, fetch)
            reserve(output)
            if number == 14:
                hitea.build(release[number], original, output / FIELDS)
                count = hitea.ROWS
            else:
                synthesis.build(number, release[number], original, output / synthesis.filename(number))
                count = synthesis.ROWS[number]
            print(f"Table {number} matched all {count:,} records", flush=True)
        verify(output)
        output.rename(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory for the three prepared inputs")
    parser.add_argument("--sources", type=Path, help="Original files, default is sources beside output")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fetch", action="store_true", help="Download missing pinned originals")
    modes.add_argument("--check", action="store_true", help="Verify an existing output without downloading")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.check:
        release_files()
        verify(output)
    else:
        source = (args.sources or output.parent / "sources").resolve()
        if source.is_relative_to(output):
            parser.error("Keep original files outside the output directory")
        prepare(output, source, args.fetch)
    print(f"PASS · 568,597 rows and patent groups for seven S3 evaluations in {output}")
