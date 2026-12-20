import unittest
import pandas as pd
import numpy as np
import Data
from LrtSensitivity import sensitivity


class WindowsTest(unittest.TestCase):
    def test_windows(self):
        train, test = Data.split_chronological(Data.load())
        test = test.copy()
        test['server'] = test.client
        test.loc[test.client=='client11','rtt_download_sec'] = 100.
        rows = sensitivity(train,test)
        self.assertTrue((rows.query("window=='common'").nA==0).all())
        self.assertTrue(rows.query("window=='common'").W.isna().all())
        p = rows.query("window=='full' and family=='Normal'").log_p.item()
        self.assertTrue(np.isfinite(p) and p < -1000)
        self.assertTrue(sensitivity(train,test.iloc[:1]).W.isna().all())
