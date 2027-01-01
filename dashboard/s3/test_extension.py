"""Regression tests for the scope, result contracts and reporting rules. No training required."""
from copy import deepcopy
import csv
import io
import json
import unittest

import extend
from supplement import seed_state


class ExpandedS3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = extend.read_js(extend.HERE/"data.js","S3")
        cls.rows = extend.read_js(extend.NEW,"S3Extra")["added"]
        cls.by_id = {r["id"]:r for r in cls.rows}

    def test_scope(self):
        extend.check_scope()
        self.assertFalse(extend.CORE.keys() & extend.PILOT.keys())
        self.assertEqual(30,len(self.by_id))
        for row in self.rows:
            extend.verify_added(row,partial=True)

    def test_decision_defaults(self):
        _, _, data, tail = extend.decisions()
        defaults = json.loads(tail.split('<script id="saved" type="application/json">', 1)[1]
                              .split("</script>", 1)[0])["entries"]
        removed = {
            "6-enzyme_activity", "11-enantioselectivity", "19-reaction_component_design",
            "20-mutation_effects", "22-enzyme_retrieval", "87-activation_barrier",
            "89-reaction_balancing",
        }
        self.assertEqual(set(defaults), removed | set(extend.PILOT))
        self.assertEqual({k for k, v in defaults.items() if v["choice"] == "Remove"}, removed)
        for row in data["items"]:
            if row["id"] in defaults:
                self.assertEqual(row["suggested"], defaults[row["id"]]["choice"])

    def test_pending_cannot_be_published_as_complete(self):
        k = "10-mechanistic_prediction"
        row = extend.snapshot(k,None)
        extend.verify_added(row,partial=True)
        with self.assertRaises(ValueError):
            extend.verify_added(row)
        row["stage"]="Compared"
        with self.assertRaises(ValueError):
            extend.verify_added(row)

    def test_lost_level(self):
        r = deepcopy(self.by_id["72-reaction_classification"])
        r["scores"].pop()
        with self.assertRaises(ValueError):
            extend.verify_added(r)

    def test_shared_hidden_layer(self):
        r = deepcopy(self.by_id["75-reaction_classification"])
        r["details"][0]["evidence"]["independent_levels"]=False
        with self.assertRaises(ValueError):
            extend.verify_added(r)

    def test_population(self):
        for k in ("10-mechanistic_prediction","73-reaction_classification","75-reaction_clustering"):
            r = deepcopy(self.by_id[k])
            r["details"][0]["test"]-=1
            with self.assertRaises(ValueError):
                extend.verify_added(r)

    def test_mapping_coverage(self):
        r = deepcopy(self.by_id["1-atom_mapping"])
        d = r["details"][0]["evidence"]["diagnostics"][0]["model"]
        self.assertLess(d["valid_comparable"],r["scores"][0]["count"])
        d["agreement_if_valid"]=r["scores"][0]["model"]
        with self.assertRaises(ValueError):
            extend.verify_added(r)

    def test_missing_mapping_repeat(self):
        r = deepcopy(self.by_id["2-atom_mapping"])
        r["details"][0]["evidence"]["diagnostics"].pop()
        with self.assertRaises(ValueError):
            extend.verify_added(r)

    def test_stale_stereo_certificate(self):
        r = deepcopy(self.by_id["2-atom_mapping"])
        r["details"][0]["evidence"]["stereo_audit"]["checked_ledger_sha256"][0]="0"*64
        with self.assertRaises(ValueError):
            extend.verify_added(r)

    def test_wrong_fold_or_hit_counts(self):
        for field in ("fold_sizes","totals"):
            r = deepcopy(self.by_id["10-mechanistic_prediction"])
            e = r["details"][0]["evidence"]
            if field=="fold_sizes":
                e[field]=[962,962]
            else:
                e[field]["hits"][0]=0
            with self.assertRaises(ValueError):
                extend.verify_added(r)

    def test_wrong_random_control(self):
        r=deepcopy(self.by_id["72-reaction_clustering"])
        r["scores"][0]["seeds"]["controls"]["17"]=1.
        with self.assertRaises(ValueError):
            extend.verify_added(r)

    def test_provisional_stays_separate(self):
        r = deepcopy(self.by_id["30-mechanistic_prediction"])
        r["stage"]="Compared"
        with self.assertRaises(ValueError):
            extend.verify_added(r)

    def test_limit_stays_separate(self):
        r = deepcopy(self.by_id["71-atom_mapping"])
        r["stage"]="Compared"
        r["details"][0].pop("limited",None)
        with self.assertRaises(ValueError):
            extend.verify_added(r)

    def test_wrong_repeat(self):
        r = deepcopy(self.by_id["10-mechanistic_prediction"])
        r["scores"][0]["replication"]["repeat"][2]+=0.02
        with self.assertRaises(ValueError):
            extend.verify_added(r)

    def test_seed_control_changes(self):
        s = dict(reference=[1,0,0],models={"17":1,"29":1},controls={"17":0,"29":2})
        self.assertEqual("Ordering varies across seeds",seed_state(s))

    def test_csv_has_one_row_per_score(self):
        rows = extend.combine(self.base,self.rows,partial=True)
        records = list(csv.DictReader(io.StringIO(extend.csv_text(rows))))
        self.assertEqual([(r["id"],s["label"]) for r in rows for s in r["scores"]],
                         [(x["task"],x["endpoint"]) for x in records])
        self.assertTrue(all(x["control_score"] and x["other_score"] and x["repeat_primary"] for x in records))
        r, = [v for v in records if v["task"]=="1-atom_mapping"]
        self.assertGreater(float(r["mapping_model_agreement_if_valid"]),float(r["score"]))


if __name__=="__main__":
    unittest.main()
