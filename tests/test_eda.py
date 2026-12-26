import json
from io import StringIO
import unittest
import numpy as np
import pandas as pd
from eda import profile, iqr_outliers, read_csv

class EDATests(unittest.TestCase):
    def setUp(self): self.df=pd.DataFrame({"a":[1,2,2,100,None],"b":[2,4,4,200,10],"group":["x","y","y","z","x"]})
    def test_overview(self): self.assertEqual(profile(self.df)["overview"]["rows"],5)
    def test_missing(self): self.assertEqual(profile(self.df)["overview"]["missing_cells"],1)
    def test_duplicates(self): self.assertEqual(profile(self.df)["overview"]["duplicates"],1)
    def test_dtype(self): self.assertEqual(profile(self.df)["columns"][2]["unique"],3)
    def test_numeric_stats(self): self.assertEqual(profile(self.df)["statistics"]["a"]["count"],4)
    def test_correlation(self): self.assertAlmostEqual(profile(self.df)["correlation"]["a"]["b"],1)
    def test_iqr(self): self.assertEqual(iqr_outliers(pd.Series([1,2,3,4,100]))["outliers"],1)
    def test_text_only(self): self.assertEqual(profile(pd.DataFrame({"text":["x"]}))["correlation"],{})
    def test_empty(self): self.assertEqual(profile(pd.DataFrame({"x":[]}))["overview"]["rows"],0)
    def test_json(self): json.dumps(profile(pd.DataFrame({"x":[np.inf,1],"y":[3,3]})),allow_nan=False)
    def test_original(self):
        old=self.df.copy(deep=True); profile(self.df); pd.testing.assert_frame_equal(self.df,old)
    def test_limit(self):
        with self.assertRaises(ValueError): read_csv(StringIO("x\n1\n2\n"),max_rows=1)

if __name__=="__main__": unittest.main()
