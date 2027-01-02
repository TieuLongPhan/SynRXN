"""Small, data-independent regression tests. Run in the same environment as the suite."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import unittest
from copy import deepcopy
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from report import read_records, run_paths, read_runs
from paired import average_precision, paired
from check import check_paired
from repeat import population
from supplement import seed_state
from geometry_sensitivity import permutations
from center_pairs import features
from sklearn.metrics import average_precision_score
import numpy as np

from check import check_fits, compare_runs
from engine import split_groups
from policies import replay
from screens import ranking
from selectivity import block


class StageThree(unittest.TestCase):
    def test_split_leak(self):
        with self.assertRaises((ValueError, RuntimeError, AssertionError, SystemExit)):
            split_groups(["x", "x", "z"], ["train", "test", "validation"])

    def test_validation_selection(self):
        with self.assertRaises(ValueError):
            check_fits(dict(fits=[dict(validation_mse=[1, 2], chosen=2)]))

    def test_replay_mismatch(self):
        with self.assertRaises(ValueError):
            compare_runs(dict(id="x", test_sha256="1"), dict(test_sha256="2"))

    def test_chirality(self):
        self.assertFalse(np.array_equal(block("F[C@H](Cl)Br")[1], block("F[C@@H](Cl)Br")[1]))

    def test_no_hidden_outcomes(self):
        kernel = np.eye(20)
        y = np.arange(20, dtype=float)
        for method in ("model", "control", "greedy"):
            _, picks = replay(kernel, y, 5, 2, 42, method)
            changed = y.copy()
            changed[[j for j in range(20) if j not in picks]] = -1000
            self.assertEqual(picks, replay(kernel, changed, 5, 2, 42, method)[1])

    def test_panel_regret(self):
        scores, panels, skipped = ranking(53, np.arange(5), ["x","x","x","y","y"],
            ["a","a","b","a","b"], np.array([1.,3.,4.,1.,1.]), {"model": np.array([2.,2.,3.,3.,2.])})
        self.assertEqual(scores["model"], 0.)
        self.assertEqual(scores["control"], 1.)
        self.assertEqual(len(skipped), 1)
        self.assertEqual(panels["x"]["settings"], 2)


class PublicationTests(unittest.TestCase):
    def test_group_count(self):
        r = paired("test","loss",[1]*100+list(range(2,10)),[[2,4,3]]*108,"panel")
        self.assertEqual(r["groups"],9)
        self.assertIsNone(r["control"]["interval"])
        self.assertEqual(r["control"]["gain"],2)

    def test_sign_and_pairing(self):
        # Common changes in difficulty cancel within each sampled group.
        data = [[i+1,i,i+3] for i in range(23)]
        r = paired("test","recovery",range(23),data,"pair",higher=True)
        self.assertEqual(r["replicates"],2000)
        self.assertTrue(np.allclose(r["control"]["interval"],[1,1]))
        self.assertTrue(np.allclose(r["alternative"]["interval"],[-2,-2]))

    def test_pool_counts(self):
        result = paired("test","F1",[0,1],[[[2,2]]*3,[[0,8]]*3],"query",True,True)
        self.assertTrue(np.allclose(result["scores"],[.2]*3))

    def test_precision_ties(self):
        y = [0,0,1,1,0,1]
        p = [.6,.3,.6,.6,.3,.1]
        actual,draws,_ = average_precision(y,[p,p,p],["a","a","b","b","c","c"],"ex")
        self.assertTrue(np.allclose(actual,average_precision_score(y,p)))
        self.assertIsNone(draws)

    def test_atom_numbers_are_not_features(self):
        x,ids = features("[CH3:2][Cl:1].[OH-:3]")
        y,other = features("[CH3:9][Cl:4].[OH-:8]")
        self.assertEqual(len(x),3)
        self.assertTrue(np.array_equal(x,y))
        self.assertFalse(np.array_equal(ids,other))

    def test_equivalence_needs_both_endpoints(self):
        # Two H labels are interchangeable only before the second endpoint changes.
        a = np.array([[0,0,0],[.95,0,0],[-.95,0,0]])
        b = a.copy()
        b[1,0] = 3.
        self.assertEqual(len(permutations([8,1,1],a,a)[0]),2)
        self.assertEqual(len(permutations([8,1,1],a,b)[0]),1)

    def test_identity_even_without_prediction_hash(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/"results"/"job"
            p.mkdir(parents=True)
            (p/"run.json").write_text(json.dumps(dict(id="run",test=2,test_sha256="wrong")))
            (p/"run.csv").write_text("record_id,neighbor\na,b\na,c\n")
            with self.assertRaisesRegex(ValueError,"prediction IDs"):
                read_runs(run_paths(Path(folder)))

    def test_repeated_results(self):
        a = dict(id="a",test=12,test_sha256="a")
        with self.assertRaisesRegex(ValueError,"test_sha256"):
            population(a,dict(a,test_sha256="b"))

    def test_parallel_retrieval(self):
        from unittest.mock import patch
        import retrieval
        rng = np.random.default_rng(37)
        training = rng.integers(0,256,size=(97,256),dtype=np.uint8)
        training[1]=training[0]
        tests = np.vstack([training[1],rng.integers(0,256,size=(16,256),dtype=np.uint8)])
        expected = [int(np.argmax(np.bitwise_count(training & t).sum(1) /
                                   np.bitwise_count(training | t).sum(1))) for t in tests]
        with TemporaryDirectory() as work,patch.object(retrieval,"WORK",Path(work)):
            fn = retrieval.compile_search()
            for threads in ("1","3"):
                with patch.dict("os.environ",SLURM_CPUS_PER_TASK=threads):
                    self.assertEqual(list(retrieval.nearest(training,tests,fn)),expected)
        self.assertEqual(expected[0],0)

    def test_seed_order(self):
        entry = dict(reference=[2,1,3],models={"17":.5,"29":1.2,"43":1.7})
        self.assertEqual(seed_state(entry),"Ordering varies across seeds")
        entry["models"] = {"17":.5,"29":.6,"43":.2}
        self.assertEqual(seed_state(entry),"All seeds differ from original ordering")

    def test_dashboard_tamper(self):
        rows = read_records()
        r = next(row for row in rows if row["id"]=="15-yield_conversion")
        for key,value in (("gain",-10),("interval",[6,5])):
            s = deepcopy(r["scores"][0])
            s["paired"]["control"][key]=value
            with self.assertRaises(ValueError):
                check_paired(r,s)
        s = deepcopy(r["scores"][0])
        s["model"]+=1
        with self.assertRaises(ValueError):
            check_paired(r,s)


if __name__ == "__main__":
    unittest.main()
