"""Acceptance checks for the remote B/C delivery, in live and replay-only builds."""
from datetime import date
import os
from pathlib import Path
from shutil import copytree
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from dashboard.artifacts import load_package
from dashboard.core import DEFAULT_DATA, DEFAULT_HANDOFF, InputError, load_daily, read_json
import team_models as tm


class RemoteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = tm.check_snapshot(DEFAULT_HANDOFF, DEFAULT_DATA)
        cls.daily = load_daily(DEFAULT_HANDOFF / "a/daily.csv")
        cls.bounds = read_json(DEFAULT_HANDOFF / "a/split.json")["boundaries"]
        cls.b = load_package(DEFAULT_HANDOFF, "regression")
        cls.c = load_package(DEFAULT_HANDOFF, "classification")
        cls.live = tm.local_available(cls.meta)

    def test_remote_source_and_alignment(self):
        self.assertEqual(tm.validate_sources(), self.meta["commits"])
        self.assertEqual(self.meta["commits"]["B"][:7], "0f5524c")
        self.assertEqual(self.meta["commits"]["C"][:7], "81c8b9e")
        self.assertEqual(self.c.report["model_version"],"logistic-v1")
        self.assertEqual(self.meta["checks"]["rows"],123)
        self.assertLess(self.meta["checks"]["sales_max_error"],.01)
        self.assertLess(self.meta["checks"]["prob_max_error"],1e-10)
        self.assertEqual(self.b.report["training_end"], self.bounds["valid_end"])
        self.assertEqual(self.c.report["training_end"], self.bounds["train_end"])
        self.assertEqual(self.c.report["validation_end"], self.bounds["valid_end"])
        for store, section in self.daily[self.daily.split=="train"].groupby("outlet"):
            self.assertAlmostEqual(self.c.thresholds[store]["sales_threshold"], section.daily_net_sales.quantile(.75))
        for row in self.c.predictions.itertuples():
            req, past = tm.checked_history(self.daily,row.outlet,row.date,row.history_end,self.bounds)
            b,c = tm.lookup(req,past,self.b,self.c,self.live)
            self.assertAlmostEqual(b["actual"],row.actual)
            self.assertEqual(c["is_peak"], bool(row.prediction))

    def test_missing_duplicate_out_of_range_or_unknown(self):
        args = ("SHOP001","2025-08-31","2025-08-30")
        idx = (self.daily.outlet=="SHOP001") & (self.daily.date=="2025-08-26")
        for dataset, values in [
            (self.daily[~idx],args), (pd.concat([self.daily,self.daily[idx]]),args),
            (self.daily, ("SHOP999",*args[1:])), (self.daily, ("SHOP001","2025-08-20","2025-08-19")),
            (self.daily, ("SHOP001","2025-10-01","2025-09-30")),
            (self.daily, ("SHOP001","2025-08-31","2025-08-29"))]:
            with self.assertRaises(InputError):
                tm.checked_history(dataset,*values,self.bounds)

    def test_target_and_future_not_visible(self):
        def inputs(frame):
            return tm.checked_history(frame,"SHOP001","2025-08-31","2025-08-30",self.bounds)
        changed = self.daily.copy()
        changed.loc[changed.date >= "2025-08-31","daily_net_sales"] *= 100
        one,two = inputs(self.daily), inputs(changed)
        pd.testing.assert_frame_equal(one[1], two[1])
        self.assertEqual(set(one[1].outlet), {"SHOP001"})
        self.assertLess(one[1].date.max(),pd.Timestamp(one[0]["date"]))
        self.assertEqual(len(one[1].columns), 4)

    def test_altered_snapshot_blocked(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"external"
            copytree(DEFAULT_HANDOFF,path)
            (path/"c/metrics.csv").write_text("bad", encoding="utf-8")
            with self.assertRaisesRegex(InputError, "metrics"):
                tm.check_snapshot(path,DEFAULT_DATA)

    def test_pages_and_dates(self):
        with patch.dict(os.environ,{},clear=False):
            for key in ("RESTAURANT_HANDOFF_DIR","RESTAURANT_DATA_DIR"):
                os.environ.pop(key,None)
            app = AppTest.from_file(str(ROOT/"code/app.py"),default_timeout=90).run()
            def clean():
                self.assertFalse(app.exception, str(app.exception))
                self.assertFalse(app.error, str(app.error))
            clean()
            self.assertEqual(app.metric[1].value, "12.63%")
            if self.live:
                initial = [x.value for x in app.metric]
                app.toggle(key="use_live").set_value(False).run()
                self.assertEqual(initial, [x.value for x in app.metric])
            app.selectbox(key="forecast_outlet").set_value("SHOP003").run()
            app.date_input(key="target_date").set_value(date(2025,9,30)).run()
            clean()
            self.assertEqual(app.date_input(key="history_end").value,date(2025,9,29))
            app.date_input(key="history_end").set_value(date(2025,8,20)).run()
            clean()
            self.assertEqual(app.date_input(key="target_date").value,date(2025,8,21))
            next(btn for btn in app.button if "误报" in btn.label).click().run()
            clean()
            self.assertEqual(app.metric[2].value,"触发预警")
            for page in ("经营总览","销售洞察","交付与运行","模型评估"):
                app.radio(key="navigation").set_value(page).run()
                clean()
            self.assertIn("207,357",[m.value for m in app.metric])
            app.selectbox(key="eval_shop").set_value("SHOP002").run()
            clean()
            self.assertIn("-0.100",[m.value for m in app.metric])
            app.segmented_control(key="task").set_value("高峰分类").run()
            clean()
            self.assertEqual(app.metric[-1].value,"0.564")
            app.selectbox(key="eval_shop").set_value("ALL").run()
            clean()
            self.assertEqual(app.metric[-1].value,"0.375")
