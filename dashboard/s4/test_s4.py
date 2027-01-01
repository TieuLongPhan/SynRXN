"""Regression tests for scoring, split safety, model selection and the accelerated learners."""
import itertools
import unittest
from pathlib import Path
import numpy as np
from scipy import sparse

import audit
from experiment import GRID, make_loss, fill
from features import cache, encode, features, make, partition, h
from scoring import rank, expected_best, contrast, simultaneous, bootstrap, panels, score
from bridge import frozen_curve, record_curve


class Metrics(unittest.TestCase):
    def test_ties_match_brute_force(self):
        y=np.array([2.,10.,7.,23.,18.,20.])
        for p in (np.zeros(6),np.array([4,2,2,2,2,1]),np.array([1,2,2,3,3,3])):
            for k in (1,2,3,5,6):
                boundary=sorted(p,reverse=True)[k-1]
                sure=list(np.flatnonzero(p>boundary))
                choices=itertools.combinations(np.flatnonzero(p==boundary),k-len(sure))
                expected=np.mean([max(y[sure+list(c)]) for c in choices])
                self.assertAlmostEqual(expected_best(y,p,k),expected)
                self.assertAlmostEqual(expected_best(y[::-1],p[::-1],k),expected)
        self.assertEqual(rank(y,np.zeros(6))[2],50.)

    def test_paired_resampling_keeps_panels(self):
        groups=np.array([0,0,1,2])
        weights=bootstrap(groups,3,draws=40)
        values=np.array([2.,10.,13.,31.])
        point,draws=contrast(values,groups,weights)
        self.assertEqual(point,14)
        for w,x in zip(weights,draws):
            self.assertEqual(x,np.repeat(values,w[groups]).mean())
        factor,bounds=simultaneous([(point,draws),(0,np.zeros_like(draws))])
        np.testing.assert_equal(bounds[1],[0.,0.])
        self.assertGreater(factor,0.)

    def test_budget(self):
        y=np.array([0.,100.,60.,50.,80.,20.])
        np.testing.assert_allclose(frozen_curve(y,y.copy(),[0,2]),[100,40,0,0,0])
        picks=[0,2,3,5,4]
        trial={k:dict(picks=picks,curve=[100,40,40,40,20]) for k in ("control","greedy","model")}
        record_curve(trial,np.arange(6),y)
        trial["greedy"]["picks"]=[0,2,3,5,3]
        with self.assertRaises(ValueError):
            record_curve(trial,np.arange(6),y)

    def test_validation_only(self):
        d=dict(va=np.array([0,1,2]),component=np.array([0,1,1,2]),
               bad=np.array([False,False,True,False]),y=np.array([1.,4.,5.,3.]),
               info=dict(median=7.,job="source"))
        v=np.array([1.,2.])
        self.assertEqual(make_loss(d)(v),1.)
        d["y"][-1]=1e9
        self.assertEqual(make_loss(d)(v),1.)
        np.testing.assert_equal(fill(d,d["va"],v),[1,2,7])
        with self.assertRaises(ValueError):
            make_loss(d)(np.array([1.,np.nan]))

    def test_search_tamper(self):
        r=[dict(config=list(c),seed=17,validation=abs(2-i),seconds=0.) for i,c in enumerate(GRID["ridge"])]
        record=dict(attempts=r,seeds=[17],selected=r[2])
        audit.verify_search("ridge","source",record)
        for field,v in (("selected",r[0]),("attempts",r[:-1]),("seeds",[29])):
            with self.assertRaises(ValueError):
                audit.verify_search("ridge","source",{**record,field:v})

    def test_no_held_out_vocabulary_or_scaling(self):
        rows=[dict(temperature_c=v,label=l) for v,l in
              [("0","A"),("10","A"),("",""),("1e8","B"),("bad","C")]]
        self.assertIn("temperature_c",h.NUMERIC_CONTEXT)
        z,bad,params=encode(make(rows,["temperature_c","label"],set()),np.arange(2),5)
        self.assertEqual(params,dict(temperature_c=[5.,5.,5.],label=["A"]))
        np.testing.assert_equal(z.toarray()[2],[0,1,0,1,0,0])
        np.testing.assert_equal(z.toarray()[4],[0,0,1,0,1,0])
        self.assertFalse(bad.any())


@unittest.skipUnless(Path("encoded/index.json").exists(),"Run from a prepared private work directory")
class RealInputs(unittest.TestCase):
    def test_population(self):
        meta=cache("hi")
        result=audit.exposure(meta)
        self.assertEqual(sum(v["shared"]["component_id"] for v in result["row"]),39350)
        tab=panels(meta)
        self.assertEqual(len(tab["order"]),429)
        self.assertEqual(len(tab["truth"]),36606)
        p=np.full((1,len(meta["y"])),2.)
        _,detail=score(meta,p,tab,False)
        self.assertNotIn("regret1",detail)
        for f in range(3):
            tr,va,te=partition("bh",f,cache("bh"))
            self.assertTrue(len(te)>0)

    def test_forest(self):
        from fast import Forest
        d=features("flat",0)
        tr=d["tr"]
        for attr in ("x","z"):
            self.assertEqual(d[attr].shape[0],39354)
        self.assertAlmostEqual(d["w"].mean(),1.)
        cell=d["cell"][tr]
        totals=np.bincount(cell,weights=d["w"])
        self.assertLess(np.ptp(totals[totals>0]),1e-8)
        forest=Forest(d)
        # A single varying feature must split high and low responses perfectly.
        for data in (forest.bits,forest.bins):
            if data is forest.bits:
                j=np.argmin(abs(data[tr].mean(0)-.5))
                threshold=0
            else:
                _,j,threshold=min((abs((data[tr,col]<=t).mean()-.5),col,t)
                                  for col in range(data.shape[1])
                                  for t in np.unique(data[tr,col])[:-1])
            self.assertTrue(.05<(data[tr,j]<=threshold).mean()<.95)
            forecast=(data[:,j]>threshold)*25.+11.
            forest.y=forecast[tr].copy()
            predict=forest.fit((1,1.),17,trees=16)
            np.testing.assert_allclose(predict(tr),forecast[tr],atol=1e-9)
        forest.y[:]=13.25
        np.testing.assert_allclose(forest.fit((3,.3),17)(d["te"]),13.25)

    def test_knn_by_direct_distance(self):
        from neighbor_model import Neighbors
        d=features("source",0)
        model=Neighbors(d)
        tr=d["tr"]
        _,first,ids,counts=np.unique(d["cell"][tr],return_index=True,return_inverse=True,return_counts=True)
        values=np.bincount(ids,weights=d["y"][tr])/counts
        queries=d["va"][~d["bad"][d["va"]]]
        # Exercise every distinct validation request and all eight configurations.
        _,ind=np.unique(model.inputs[queries],axis=0,return_index=True)
        queries=queries[ind]
        trained=tr[first]
        for w in (.5,1.):
            matrix=sparse.hstack([d["x"],w*d["z"]],format="csr").astype(float)
            squared=np.asarray(matrix.multiply(matrix).sum(1)).ravel()
            pred={k:model.fit((k,w),17)(queries) for k in (1,3,5,10)}
            for off in range(0,len(queries),48):
                batch=queries[off:off+48]
                distances=squared[batch,None]+squared[trained]-2*(matrix[batch]@matrix[trained].T).toarray()
                limits=np.partition(distances,[0,2,4,9],axis=1)
                for k,est in pred.items():
                    delta=distances-limits[:,k-1,None]
                    near=delta < -1e-9
                    ties=np.abs(delta)<=1e-9
                    answer=(near@values+(ties@values)*(k-near.sum(1))/ties.sum(1))/k
                    np.testing.assert_allclose(answer,est[off:off+48],atol=1e-8,rtol=0)


if __name__=="__main__":
    unittest.main()
