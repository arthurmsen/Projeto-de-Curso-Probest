import unittest
import pandas as pd
import Temporal


class TemporalTest(unittest.TestCase):
    def test_daily_split(self):
        times = pd.to_datetime(['2025-08-01 01:00','2025-08-01 02:00','2025-08-01 02:00','2025-08-03 02:00'],utc=True)
        frame = pd.DataFrame(dict(timestamp=times, client='client11',
                                  download_throughput_bps=[1e6,100e6,300e6,None],
                                  upload_throughput_bps=1e6))
        rows = Temporal.daily(frame, times[1]).query("direction=='download'")
        self.assertEqual(rows.n.sum(), 3)
        self.assertEqual(rows.query("window=='test'").iloc[0]['median'], 200)
        self.assertTrue(rows.query('n==0')['median'].isna().all())
        self.assertIn(2, rows.day.dt.day.values)
