import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location("session_load_analysis",Path(__file__).with_name("summarize-session-load.py"))
analysis=importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)

class Distributions(unittest.TestCase):
    def test_nearest_rank_and_finite_negative_residuals_are_preserved(self):
        result=analysis.distribution([4.,1.,3.,2.])
        self.assertEqual(result["p50"],2.)
        self.assertEqual(result["p95"],4.)
        self.assertEqual(result["mean"],2.5)
        self.assertEqual(analysis.distribution([-1.,0.,1.])["min"],-1.)
    def test_empty_and_nonfinite_measurements_are_rejected(self):
        for values in [[],[float("nan")],[float("inf")]]:
            with self.assertRaises(ValueError): analysis.distribution(values)

if __name__=="__main__": unittest.main()
