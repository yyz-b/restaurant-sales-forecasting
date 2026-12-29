"""Check V2 routing, probability thresholds and published counts against daily sales."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
KEY = ["outlet", "date"]


class PeakLagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        daily = pd.read_csv(HERE.parents[1] / "data/processed/daily_features.csv",
                            parse_dates=["date"]).sort_values(KEY)
        levels = daily[daily.split.eq("train")].groupby("outlet").daily_net_sales.quantile(.75)
        daily["p75"] = daily.outlet.map(levels)
        daily["onset_route"] = daily.groupby("outlet").daily_net_sales.shift().lt(daily.p75)
        daily["label"] = daily.daily_net_sales.ge(daily.p75).astype(int)
        cls.expected = daily[daily.split.isin(["valid", "test"])].set_index(KEY)
        cls.pred = pd.read_csv(HERE / "predictions.csv", parse_dates=["date"]).set_index(
            KEY).sort_index()

    def test_previous_day_selects_route_even_at_split_boundaries(self):
        self.assertTrue(self.pred.index.is_unique)
        self.assertEqual(self.pred.split.value_counts().to_dict(), {"valid": 123, "test": 123})
        pd.testing.assert_index_equal(self.pred.index, self.expected.index)
        for col in ("split", "label", "onset_route"):
            pd.testing.assert_series_equal(self.pred[col], self.expected[col])
        for col in ("p75", "daily_net_sales"):
            np.testing.assert_allclose(self.pred[col], self.expected[col], rtol=0, atol=1e-4)

    def test_onset_25_continuation_50(self):
        for data in (self.pred, pd.read_csv(HERE / "folds.csv")):
            self.assertEqual(set(data.onset_route), {False, True})
            np.testing.assert_array_equal(data.cut, np.where(data.onset_route, .25, .50))
        for name in ("v2", "omit_yesterday"):
            self.assertTrue(self.pred[name].between(0, 1).all())
            np.testing.assert_array_equal(self.pred[name + "_alert"], self.pred[name] >= self.pred.cut)

    def test_published_counts_without_optional_review(self):
        results = pd.read_csv(HERE / "results.csv")
        base = results[(results.model == "v2") & (results.segment == "all") & ~results.include_review]
        for split, expected in (("valid", (37, 27, 6)), ("test", (0, 0, 8))):
            group = self.pred[self.pred.split == split]
            actual, alert = group.label.eq(1), group.v2_alert
            counts = ((actual & alert).sum(), (~actual & alert).sum(), (actual & ~alert).sum())
            self.assertEqual(counts, expected)
            row = base[base.split == split][["hits", "false_alarms", "misses"]]
            self.assertEqual(row.values.tolist(), [list(counts)])


if __name__ == "__main__":
    unittest.main()
