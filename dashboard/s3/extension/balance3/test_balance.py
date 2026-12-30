"""Small deterministic regression checks. Run from the directory containing this file."""
from collections import Counter
from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate
import score


class BalanceTests(unittest.TestCase):
    def test_maps_order_and_multiplicity(self):
        x = evaluate.equation('[CH4:9].O.O>>CO')
        self.assertEqual(x, evaluate.equation('O.C.O>>CO'))
        self.assertNotEqual(x, evaluate.equation('O.C>>CO'))
        self.assertNotEqual(evaluate.equation('N[C@H](CO)C>>C'), evaluate.equation('N[C@@H](CO)C>>C'))

    def test_elements_hydrogens_charge_and_missing(self):
        self.assertTrue(score.conserved('Cl>>[H+].[Cl-]'))
        self.assertFalse(score.conserved('Cl>>[H].[Cl-]'))
        self.assertFalse(score.conserved('Cl>>[Cl]'))
        self.assertFalse(score.conserved(''))
        self.assertFalse(score.conserved('C.C>>C'))

    def test_only_hydrogen_halide_form(self):
        x = 'CCCl>>C=C.[H+].[Cl-]'
        y = 'CCCl>>C=C.Cl'
        self.assertNotEqual(evaluate.equation(x), evaluate.equation(y))
        self.assertTrue(score.differs_only_in_hydrogen_halide_form(x, y))
        self.assertTrue(score.differs_only_in_hydrogen_halide_form(y, x))
        self.assertFalse(score.differs_only_in_hydrogen_halide_form(x, x))
        self.assertFalse(score.differs_only_in_hydrogen_halide_form(x, 'CCCl>>C=C.Br'))
        self.assertFalse(score.differs_only_in_hydrogen_halide_form(x, 'CCCl.Cl>>C=C'))
        self.assertFalse(score.differs_only_in_hydrogen_halide_form('CCCl>>C=C.[Cl-]', y))

    def test_net_change_is_diagnostic_only(self):
        x, y = 'CO.N>>CN.O', 'CO.N.N>>CN.O.N'
        self.assertNotEqual(evaluate.equation(x), evaluate.equation(y))
        self.assertEqual(score.net_change(x), score.net_change(y))
        self.assertNotEqual(score.net_change(x), score.net_change('CO.N.N>>CN.O'))
        self.assertNotEqual(score.net_change(x), score.net_change(''))

    def test_edit_needs_training_evidence_and_conservation(self):
        x = evaluate.equation('CCCl>>C=C')
        y = evaluate.equation('CCCl>>Cl.C=C')
        wrong = evaluate.equation('CCCl>>Br.C=C')
        op = evaluate.delta(x, y)
        invalid = evaluate.delta(x, wrong)
        self.assertIsNone(evaluate.predict_edit(x, {}, Counter()))
        self.assertIsNone(evaluate.predict_edit(x, {}, Counter([invalid])))
        self.assertEqual(evaluate.predict_edit(x, {evaluate.deficit(x):Counter([op])}, Counter([invalid])), y)
        self.assertIsNone(evaluate.apply_edit(x, evaluate.delta(y, x)))

    def test_omitted_batch_is_retried_and_failed_answer_retained(self):
        x = evaluate.equation('CCCl>>C=C')
        y = evaluate.equation('CCCl>>Cl.C=C')
        class Model:
            def rebalance(self, batch, output_dict):
                if len(batch)>1 or batch[0]==evaluate.smiles(y):
                    return []
                return [dict(input_reaction=batch[0], solved=True, reaction=evaluate.smiles(y),
                             solved_by='rule-based')]
        answers = evaluate.run_batch(Model(), [x, y])
        self.assertEqual(answers[0][0], y)
        self.assertEqual(answers[1], (None, 'no output', ''))

    def test_changed_evidence_rejected(self):
        with tempfile.TemporaryDirectory() as dirname:
            d = Path(dirname)
            (d/'90.json').write_text(json.dumps({'predictions_sha256':evaluate.digest(b'old')}))
            (d/'90.jsonl').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, "Changed run file"):
                score.review_run(d, 90, {}, '', '')


if __name__ == '__main__':
    unittest.main()
