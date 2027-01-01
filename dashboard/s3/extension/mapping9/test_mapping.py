"""Focused regression tests for scope, reference and symmetry rules."""
import unittest
import collections
import csv
import gzip
import stereo
from score import DATA, SOURCES
from score import score
from collect import Groups
from reconcile import endpoint_check


def assess(query,model,ref,n='2',oid='1'):
    _,_,valid,answers=score(n,query,model,[('row',oid,ref)])
    answer=answers[0][2]
    return valid[0],answer if isinstance(answer,str) else answer[0]


class MappingTests(unittest.TestCase):
    def test_renumbering(self):
        self.assertEqual(assess('CO>>CO',[0,1],'[OH:17][CH3:8]>>[CH3:8][OH:17]'),(1,1))

    def test_ring_symmetry_requires_one_consistent_permutation(self):
        s='C1CCCCC1'
        ref='[CH2:1]1[CH2:2][CH2:3][CH2:4][CH2:5][CH2:6]1'
        q=s+'>>'+s
        mapped=ref+'>>'+ref
        self.assertEqual(assess(q,[1,2,3,4,5,0],mapped),(1,1))
        self.assertEqual(assess(q,[1,0,2,3,4,5],mapped),(1,0))

    def test_chirality(self):
        q='N[C@H](F)Cl>>N[C@H](F)Cl'
        a='[NH2:1][C@H:2]([F:3])[Cl:4]'
        self.assertEqual(assess(q,[0,1,2,3],a+'>>'+a.replace('@','@@')),(1,'endpoint mismatch'))

    def test_invalid_answer_is_a_miss(self):
        q='CC>>CC'
        a='[CH3:1][CH3:2]>>[CH3:2][CH3:1]'
        self.assertEqual(assess(q,[1,1],a),(0,0))
        self.assertEqual(assess(q,'overlength',a),(0,0))

    def test_isotopes(self):
        a='[13CH3:1][CH3:2]'
        self.assertEqual(assess('[13CH3]C>>[13CH3]C',[1,0],a+'>>'+a),(0,0))

    def test_partial_maps(self):
        a='[CH4:1].[OH2:2]>>[CH4:1]'
        self.assertEqual(assess('C.O>>C',[0],a,n='69'),(1,1))
        self.assertEqual(assess('C.O>>C',[0],a,n='68'),(0,'incomplete labels'))
        self.assertEqual(assess('C.O>>C',[0],a,n='70',oid='THRS'),(0,'THRS partial reference'))

    def test_repeat_ids(self):
        q='O.O>>O.O'
        a='[OH2:1].[OH2:1]'
        self.assertEqual(assess(q,[1,0],a+'>>'+a,n='70'),(1,1))

    def test_enzyme_map_ring_orientation(self):
        with gzip.open(DATA/SOURCES['3']['path'],'rt') as stream:
            row=next(r for r in csv.DictReader(stream) if r['r_id']=='15432')
        answers=[(row['r_id'],row['original_id'],row['ground_truth'])]
        _,vectors,valid,initial=score('3',row['rxn'],'unmapped',answers)
        log=collections.Counter()
        graded=stereo.grade('3',row['rxn'],answers,[(vectors,valid)]*2,log)
        self.assertEqual(initial[0][2][2],1)
        self.assertEqual(log['alternative_witness'],1)
        self.assertEqual([item[0][2][2] for item in graded],[0,0])

    def test_valid_alternative_alignment(self):
        from rdkit import Chem
        m=Chem.MolFromSmiles('N#CC[C@H]1CC[C@H](N)CC1')
        ref='[CH2:11]1[CH2:10][C@H:9]([CH2:17][CH2:16][C@@H:12]1[CH2:13][C:14]#[N:15])[NH2:8]'
        log=collections.Counter()
        self.assertIsNotNone(stereo.align(m,ref,log))
        self.assertEqual(log['alternative_witness'],1)

    def test_redundant_label_requires_equivalent_branches(self):
        ref='[CH3:1][C@H:2]1[CH2:3][CH2:4][C:5](=[O:6])[CH2:7][CH2:8]1'
        proof=endpoint_check('CC1CCC(=O)CC1',ref)
        self.assertEqual(len(proof['redundant']),1)
        self.assertEqual(proof['redundant'][0]['center'],1)

    def test_true_orientation_reversals_cannot_be_recovered(self):
        with self.assertRaises(AssertionError):
            endpoint_check('C[C@H](F)Cl','C[C@@H](F)Cl')
        with self.assertRaises(AssertionError):
            endpoint_check('F/C=C/F',r'F/C=C\F')

    def test_group_join(self):
        g=Groups()
        p=g.join(['1','8'])
        q=g.join(['2','9'])
        self.assertNotEqual(g.find(p),g.find(q))
        g.join(['8','2'])
        self.assertEqual(g.find(p),g.find(q))


if __name__=='__main__':
    unittest.main()
