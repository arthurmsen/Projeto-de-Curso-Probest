import unittest
import numpy as np
import Data
import Bayesian
import PriorSensitivity as ps


class PriorTest(unittest.TestCase):
    def test_prior_isolation(self):
        train, test = Data.split_chronological(Data.load())
        v = Data.VARIABLES[0]
        import pandas as pd
        def fit(frame):
            t, _ = Data.split_chronological(frame)
            prior = ps.empirical_prior(t, 'client11', v)
            return prior, Bayesian.posterior(v,t.loc[t.client=='client11',v].to_numpy(),prior=prior)[0]
        self.assertEqual(fit(pd.concat([train,test])),fit(pd.concat([train,test.assign(download_throughput_bps=1)])))
        old = ps.empirical_prior(train,'client11',v)
        train = train.copy()
        train.loc[train.client=='client11',v] = 1
        self.assertEqual(old,ps.empirical_prior(train,'client11',v))
        with self.assertRaises(ValueError):
            ps.empirical_prior(train.assign(rtt_download_sec=.125),'client11','rtt_download_sec')
        for prior in [(0,0), (np.inf,1), (-1,2)]:
            with self.assertRaises(ValueError):
                Bayesian.posterior(v,np.array([1.,2.]),prior=prior)
