"""Portable regression checks for the December 29 analysis. No training required."""
from copy import deepcopy
from collections import Counter
import csv
import io
import unittest

from expanded import suite


class ExpandedReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=suite.build()

    def test_export(self):
        exports=suite.outputs(self.report)
        for name,text in exports.items():
            self.assertEqual((suite.HERE/name).read_text(),text)
        a=list(csv.DictReader(io.StringIO(exports["evaluations.csv"])))
        b=list(csv.DictReader(io.StringIO(exports["comparisons.csv"])))
        self.assertEqual(len({r["id"] for r in a}),93)
        self.assertEqual(len({(r["id"],r["endpoint"]) for r in b}),114)
        self.assertEqual(Counter(r["batch"] for r in a),{"Original 63":63,"Added 30":30})

    def test_direction(self):
        self.assertEqual(suite.verdict([1.,0.]),"mixed")
        self.assertEqual(suite.verdict([-1.,0.]),"mixed")
        self.assertEqual(suite.verdict([-2.,-1.]),"behind")

    def test_qualifications(self):
        rows=self.report["rows"]
        main=[r for r in rows if r["stage"]=="Compared"]
        self.assertEqual(sum(r["tasks"] for r in self.report["families"]),71)
        self.assertEqual(len(main),71)
        self.assertEqual(len(self.report["main"]["reversals"]),9)
        self.assertEqual(self.report["main"]["both"],52)
        self.assertEqual(len({n for r in main for n in r["tables"]}),46)
        self.assertEqual(len({n for r in rows for n in r["tables"]}),62)

    def reject(self,mutate):
        studies=deepcopy(self.report["studies"])
        mutate(studies)
        with self.assertRaises(ValueError):
            suite.verify_studies(self.report["rows"],studies)

    def test_missing_mapping(self):
        self.reject(lambda x:x["maps"]["rows"].pop())

    def test_wrong_balance_denominator(self):
        self.reject(lambda x:x["balance"]["tables"][1]["first"]["exact"]["counts"].__setitem__(0,0))

    def test_mixed_label(self):
        self.reject(lambda x:x["views"]["levels"][0].update(level="label_0"))

    def test_wrong_pair(self):
        self.reject(lambda x:x["views"]["pairs"][0].update(balanced=74))

    def test_mismatched_training_pool(self):
        self.reject(lambda x:x["mechanisms"]["rows"][0]["size_control"]["runs"][0]["train_sizes"].pop())

    def test_changed_heldout_membership_count(self):
        self.reject(lambda x:x["mechanisms"]["rows"][0]["restricted"].update(matched_test_ids=1923))


if __name__=="__main__":
    unittest.main()
