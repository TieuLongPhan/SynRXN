"""Offline checks for the S3 input builders and patent split metadata."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import gzip
import hashlib
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from report import read_records
from unittest.mock import patch

import prepare_repairs as prep
from repairs import hitea, mit, patents, synthesis, uspto50


class RepairTests(unittest.TestCase):
    def test_release_and_correction_lists(self):
        self.assertEqual(set(prep.release_files()), {14, 94, 95})
        self.assertEqual(len(uspto50.stereo_indices()), 10309)
        edits = json.loads(Path(mit.__file__).with_name("mit_edits.json").read_text())
        self.assertEqual(len(edits), 37)
        self.assertEqual(sum("center" in row for row in edits.values()), 25)

    def test_edit_positions(self):
        self.assertEqual(mit._apply("abcdef", [[0, 1, "xyz"], [3, 5, ""]]), "xyzbcf")
        with self.assertRaises(ValueError):
            mit._apply("abcdef", [[1, 4, "a"], [3, 5, "b"]])

    def test_patent_membership(self):
        seen = set()
        rows = links = unknown = ambiguous = 0
        with gzip.open(patents.verified(), "rt", encoding="utf-8") as stream:
            for rows, line in enumerate(stream, 1):
                ids = json.loads(line)
                self.assertEqual(len(ids), len(set(ids)))
                seen.update(ids)
                links += len(ids)
                unknown += not ids
                ambiguous += len(ids) > 1
        self.assertEqual((rows, links, unknown, ambiguous), (479035, 858612, 87057, 199351))
        self.assertEqual(seen, set(range(100645)))

    def test_candidate_patents(self):
        item = {"rowIndex": 5, "jin2017": {"strict": [[0, "US0032A1"]]},
                "prepared": {"strict": [[1, "US32B2"], [2, "US33"]]}}
        pair = [json.dumps(item)] * 2
        self.assertEqual(patents.matches(5, pair), ["US32", "US33"])
        with self.assertRaises(ValueError):
            patents.matches(6, pair)

    def test_data_contents_are_checked_across_gzip_versions(self):
        payload = b'{"sample":{}}'
        digest = hashlib.sha256(payload).hexdigest()
        with TemporaryDirectory() as work, patch.object(hitea, "CONDITIONS_SHA256", digest), \
                patch.dict(synthesis.CONTENT_SHA, {94: digest}):
            path = Path(work) / "check.gz"
            for timestamp in (0, 112233):
                path.write_bytes(gzip.compress(payload, mtime=timestamp))
                self.assertEqual(hitea.validate(path), {"sample": {}})
                self.assertEqual(synthesis.validate(94, path), path)
            path.write_bytes(gzip.compress(b"{}"))
            for read in (hitea.validate, patents.verified, lambda p: synthesis.validate(94, p)):
                with self.assertRaises(ValueError):
                    read(path)

    def test_missing_and_wrong_inputs_do_not_overwrite_local_files(self):
        with TemporaryDirectory() as work, patch.object(prep, "urlopen") as request:
            root = Path(work)
            with self.assertRaises(FileNotFoundError):
                prep.source_file(95, root, False)
            source = root / prep.ORIGINALS[95][1]
            source.write_bytes(b"wrong archive")
            with self.assertRaises(ValueError):
                prep.source_file(95, root, True)
            with self.assertRaises(FileExistsError):
                prep.prepare(root, root, True)
            self.assertEqual(source.read_bytes(), b"wrong archive")
            request.assert_not_called()

    def test_run_comparison_requires_all_seven_and_the_original_population(self):
        rows = read_records()
        selected = [r for r in rows if r["number"] in ("14", "94", "95")]
        with TemporaryDirectory() as work:
            directory = Path(work) / "publication"
            directory.mkdir()
            for row in selected:
                folder = "results" if row["number"] == "14" else "directional"
                records = Path(work) / folder / "local"
                records.mkdir(parents=True, exist_ok=True)
                (records / (row["id"] + ".json")).write_text(json.dumps(row["details"][0]))
            for section, tables in (("hitea", ["14"]), ("transformations", ["94", "95"])):
                results = [r["scores"][0]["paired"] for r in selected if r["number"] in tables]
                (directory / (section + ".json")).write_text(json.dumps(results))
            with redirect_stdout(StringIO()) as output:
                prep.check_results(directory)
            self.assertIn("21/21 scores match", output.getvalue())
            (directory / "hitea.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "all seven"):
                prep.check_results(directory)

            records14 = [r["scores"][0]["paired"] for r in selected if r["number"] == "14"]
            records14[0]["items"] += 1
            (directory / "hitea.json").write_text(json.dumps(records14))
            with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "Changed items"):
                prep.check_results(directory)


if __name__ == "__main__":
    unittest.main()
