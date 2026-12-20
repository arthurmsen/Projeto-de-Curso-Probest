import unittest
import pandas as pd
import Diagnostics


class SupportTest(unittest.TestCase):
    def test_support(self):
        frame = pd.DataFrame(dict(client='a', packet_loss_percent=[0,.04,.1], rtt_download_sec=.1))
        full = pd.DataFrame(dict(entity='a', variable=['rtt_download_sec','packet_loss_percent'],
                                 mle=[.1,0], fixed=[.01,1000]))
        for p in (0, 1):
            full.loc[1,'mle'] = p
            r = Diagnostics.diagnostics(frame, full)
            self.assertAlmostEqual(r.iloc[0].negative_mass,.158655,places=6)
            self.assertEqual((r.iloc[1].raw_zero, r.iloc[1].zero), (1/3,2/3))
            self.assertEqual(r.iloc[1].model_zero, 1-p)
            self.assertTrue(pd.isna(r.iloc[1].dispersion))

    def test_reject_stale_fit(self):
        frame = pd.DataFrame(dict(client='a', rtt_download_sec=[.1, .3]))
        full = pd.DataFrame(dict(entity=['a'], variable=['rtt_download_sec'],
                                 mle=[.2], fixed=[.01], n_full=[2]))
        Diagnostics.verify_fits(frame, full)
        with self.assertRaises(ValueError):
            Diagnostics.verify_fits(frame, full.assign(mle=.4))
