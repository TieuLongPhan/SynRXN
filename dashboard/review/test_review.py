"""Run from the repository root with python3 -B dashboard/review/test_review.py."""
import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from compare_sources import compare_rows
from evidence import check_log
from verify import registry, snapshot, validate


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables, cls.tasks = registry()
        cls.original = snapshot()

    def setUp(self):
        self.data = copy.deepcopy(self.original)

    def test_registry(self):
        validate(self.data, self.tables, self.tasks)

    def test_wrong_family(self):
        self.data["tables"][24]["tasks"][0]["family"] = "outcomes"
        with self.assertRaisesRegex(ValueError, "family"):
            validate(self.data, self.tables, self.tasks)

    def test_swapped_decisions_even_if_totals_match(self):
        rows = self.data["tables"]
        rows[66]["status"], rows[86]["status"] = rows[86]["status"], rows[66]["status"]
        with self.assertRaisesRegex(ValueError, "flagged_for_removal"):
            validate(self.data, self.tables, self.tasks)

    def test_row_difference(self):
        with self.assertRaisesRegex(ValueError, "Data row 2.*label"):
            compare_rows([{"label": 1}, {"label": 2}], [{"label": 1}, {"label": 3}], 2)

    def test_missing_row(self):
        with self.assertRaises(ValueError):
            compare_rows([{"id": "a"}, {"id": "b"}], [{"id": "a"}], 2)

    def test_no_matching_benchmark_without_metrics(self):
        task = next(t for r in self.data["tables"] for t in r["tasks"]
                    if t["benchmark"]["status"] == "reported")
        task["benchmark"]["metrics"] = []
        with self.assertRaisesRegex(ValueError, "author benchmark"):
            validate(self.data, self.tables, self.tasks)

    def test_duplicate_log_row(self):
        line = json.dumps({"rowIndex": 0, "status": "matched"}) + "\n"
        with patch("evidence.sha", return_value="hash"), patch(
            "builtins.open", unittest.mock.mock_open(read_data=line * 2)
        ), self.assertRaisesRegex(ValueError, "repeated row"):
            check_log(Path("test.jsonl"), 2, "hash")

    def test_hash_mismatch(self):
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            check_log(Path(__file__), 1, "0" * 64)


if __name__ == "__main__":
    unittest.main()

