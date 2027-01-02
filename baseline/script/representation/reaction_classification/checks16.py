"""Small independent checks for grouping, SynRFP, clustering and scoring."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import adjusted_rand_score, f1_score
from synrfp.encode.core import synrfp

import split16
from fast_graph import fast_batch
from cluster16 import lloyd
from score16 import estimator


class Checks(unittest.TestCase):
    def test_paired_views(self):
        # ID 2 matches the test reaction by component reordering. ID 3 only
        # links via the other view. Both must be removed from training.
        left=['CC.O>>CCO','O.CC>>CCO','C>>C','CC>>C']
        right=['CC>>CCO','O>>O','O>>O','N>>N']
        def read(table):
            values=left if table==73 else right
            return [dict(r_id=str(i),label=str(i),rxn=values[i],split='test' if i==0 else 'train')
                    for i in range(4)]
        with patch.object(split16,'read',read),patch.dict(split16.COUNT,{73:4,74:4}):
            for n in (73,74):
                d=split16.manifest(n)
                np.testing.assert_array_equal(d['overlap'],[1,2])
                np.testing.assert_array_equal(d['test'],[0])

    def test_feature_parity(self):
        examples=['CCO.O>>CC=O.O','[NH4+].[Cl-]>>N.Cl','C=C>>CC','c1ccccc1>>c1ccncc1',
                  'O=C(O)C.CN>>CC(=O)NC.O','[CH3:1][OH:2]>>[CH2:1]=[O:2]']
        packed,failed,_=fast_batch(examples)
        self.assertEqual(failed,[])
        for x,bits in zip(examples,packed):
            np.testing.assert_array_equal(bits,np.packbits(synrfp(x,preset='classification')))

    def test_kmeans(self):
        x=np.array([[0.,0.],[0.,1.],[10.,10.],[10.,11.]],np.float32)
        for values in (x,csr_matrix(x)):
            p,_=lloyd(values,np.array([2,1,1,2],np.float32),[0,2])
            np.testing.assert_array_equal(p,[0,0,1,1])

    def test_weighted_statistics(self):
        y=np.array([0,0,1,2,0,3])
        pred=np.array([y,[3,0,3,4,0,1],[0,0,0,0,0,0]])
        for weights in ([2,0,2,1,0,1],[0,3,0,0,0,0]):
            samples=np.repeat(np.arange(len(y)),weights)
            for cluster in (False,True):
                got=estimator(y,pred,6,cluster)(np.array(weights,dtype=float))
                expected=[adjusted_rand_score(y[samples],p[samples]) if cluster else
                          f1_score(y[samples],p[samples],labels=np.arange(6),average='macro',zero_division=0)
                          for p in pred]
                np.testing.assert_allclose(got,expected,atol=1e-12,rtol=0)


if __name__=='__main__':
    unittest.main()
