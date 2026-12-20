import unittest
import numpy as np
import pandas as pd


class Data(unittest.TestCase):
    def test_split(self):
        import Data
        df = pd.DataFrame({"timestamp": [4, 2, 1, 3, 3]})
        train, test = Data.split_chronological(df)
        self.assertEqual(train.timestamp.tolist(), [1, 2])
        self.assertEqual(test.timestamp.tolist(), [3, 3, 4])
        np.testing.assert_equal(Data.loss_counts(np.array([0, 100])), [0, 1000])
        df = Data.load()
        train, test = Data.split_chronological(df)
        self.assertEqual((len(train), len(test)), (4960, 2127))
        self.assertEqual(df.download_throughput_bps.isna().sum(), 5)
        self.assertEqual(df.upload_throughput_bps.isna().sum(), 2)


class Legacy(unittest.TestCase):
    def test_limits(self):
        import MLE
        for p in [0, 1]:
            self.assertEqual(MLE._ExactBinomial(1000, p).pmf([1000*p])[0], 1)
        import EDA
        self.assertTrue(callable(EDA.plot_supplement))


class Bayes(unittest.TestCase):
    def test_models(self):
        import Bayesian as b
        import Data
        train, test = Data.split_chronological(Data.load())
        sample = train.iloc[:100]
        for variable in Data.VARIABLES:
            x = sample[variable].dropna().to_numpy()
            first = b.compare(variable, x, x)
            second = b.compare(variable, x, x/2)
            self.assertEqual(first["estimate"], second["estimate"])
            self.assertGreater(first["pred_var"], 0)
            if "throughput" in variable:
                self.assertAlmostEqual(first["pred_mean"], first["fixed"]*first["b"]/(first["a"]-1))
            if "loss" in variable:
                large = b.compare(variable, train[variable].dropna().to_numpy(), x)
                self.assertGreater(large["post_var"], 0)
                self.assertAlmostEqual(first["count_var"], first["pred_var"]*1e6)


class LRT(unittest.TestCase):
    def test_ratio(self):
        from HypothesisTests import lrt
        x = np.array([1., 2., 3.])
        for family in ["Gamma", "Normal"]:
            self.assertEqual(lrt(x, x, family, 2)["p"], 1)
            row = lrt(x, x+1, family, 2)
            self.assertAlmostEqual(row["W"], 2*(row["logL1"]-row["logL0"]))


class Report(unittest.TestCase):
    def test_package(self):
        from ExportReport import package
        self.assertTrue((package/"bayes.tex").is_file())
        self.assertTrue((package/"testes.tex").is_file())
        self.assertFalse(list(package.rglob("*.csv")))
