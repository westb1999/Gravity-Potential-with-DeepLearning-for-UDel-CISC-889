import unittest
import tempfile
from pathlib import Path
import numpy as np
from evaluate import truth, checked, evaluate
class EvaluationTests(unittest.TestCase):
    def test_analytic_gradient(self):
        x=np.array([[.2,.3,.4],[2.,1.,.5]])
        h=1e-5
        for j in range(3):
            d=np.zeros_like(x);d[:,j]=h
            numeric=(truth(x+d)['potential']-truth(x-d)['potential'])/(2*h)
            np.testing.assert_allclose(numeric,truth(x)['gradient'][:,j],rtol=1e-7)
    def test_gauge_and_mass(self):
        def shifted(x):
            p=truth(x);p['potential']+=7;return p
        with tempfile.TemporaryDirectory() as d:
            rows=evaluate({'shifted':shifted},Path(d)/'result',radii_count=8,directions=16)
            self.assertLess(rows[0]['potential_aligned_mae'],1e-14)
            self.assertLess(rows[0]['enclosed_mass_relative_l2'],1e-14)
            self.assertAlmostEqual(rows[0]['gauge_offset_added'],-7)
    def test_reject_nonfinite(self):
        def bad(x):
            p=truth(x);p['density'][:]=np.nan;return p
        with self.assertRaises(ValueError):checked(bad,np.ones((2,3)))
if __name__=='__main__':unittest.main()
