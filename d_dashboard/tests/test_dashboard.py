from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib
import json
import os
import sys
import unittest
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from dashboard.core import InputError, DEFAULT_DATA, load_dataset, load_daily, filter_daily, verified_raw_bytes
from dashboard.artifacts import (validate_report, validate_result, make_request,
                                  load_package, recorded_prediction)


def report(task="regression"):
    # Synthetic contract fixture; never copied to the actual handoff folder.
    return {"model_name":"TEST ONLY", "model_version":"fixture-v1", "training_end":"2025-01-31",
            "evaluation_start":"2025-02-01", "evaluation_end":"2025-02-28", "evaluation_split":"test",
            "metrics":{"mae":5.0,"rmse":6.0,"r2":-0.2} if task=="regression" else
                      {"precision":0.7,"recall":0.8,"f1":0.75,"roc_auc":None}}


def write_package(root, task="regression"):
    folder = Path(root) / ("b" if task=="regression" else "c")
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"report.json").write_text(json.dumps(report(task)),encoding="utf-8")
    values={"outlet":["SHOP001"],"date":["2025-02-02"],"history_end":["2025-02-01"]}
    values["prediction" if task=="regression" else "probability"]=[100.0 if task=="regression" else 0.7]
    pd.DataFrame(values).to_csv(folder/"predictions.csv",index=False)
    if task=="classification":
        (folder/"peak_thresholds.json").write_text(json.dumps({"SHOP001":{"sales_threshold":120.0,"probability_threshold":0.6}}),encoding="utf-8")
    return folder


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=load_dataset(DEFAULT_DATA)

    def test_raw_is_complete_and_original(self):
        manifest=json.loads((DEFAULT_DATA/"source_manifest.json").read_text(encoding="utf-8"))
        for item in manifest["files"]:
            path=DEFAULT_DATA/"raw"/item["filename"]
            original = verified_raw_bytes(path, item["sha256"])
            self.assertEqual(hashlib.sha256(original).hexdigest(),item["sha256"])
        self.assertEqual(len(self.data.transactions),53820)
        self.assertEqual(len(self.data.products),96)
        self.assertAlmostEqual(self.data.daily.daily_net_sales.sum(),self.data.transactions.NetSales.sum(),places=4)
        self.assertEqual(len(self.data.transactions[self.data.transactions.NetSales==0]),1733)

    def test_git_lf_checkout_preserves_source_and_rejects_changed_content(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "example.csv"
            original = b"shop,sales\r\nS,1\r\n"
            expected = hashlib.sha256(original).hexdigest()
            lf = original.replace(b"\r\n", b"\n")
            path.write_bytes(lf)
            self.assertEqual(verified_raw_bytes(path, expected), original)
            self.assertEqual(path.read_bytes(), lf)
            path.write_bytes(lf.replace(b"S,1", b"S,2"))
            with self.assertRaises(InputError):
                verified_raw_bytes(path, expected)

    def test_scope_does_not_mix_outlets_or_dates(self):
        frame=filter_daily(self.data.daily,["SHOP002"],"2025-05-01","2025-05-31")
        self.assertEqual(set(frame.outlet),{"SHOP002"})
        self.assertTrue(frame.date.between("2025-05-01","2025-05-31").all())
        self.assertTrue(filter_daily(self.data.daily,[],"2025-05-01","2025-05-31").empty)

    def test_no_zero_imputation_and_unknown_counts_remain_missing(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"daily.csv"
            path.write_text("outlet,date,daily_net_sales\nA,2025-01-01,0\nA,2025-01-03,-10\n",encoding="utf-8")
            frame=load_daily(path)
            self.assertEqual(len(frame),2)
            self.assertNotIn(pd.Timestamp("2025-01-02"),set(frame.date))
            self.assertTrue(frame.receipt_count.isna().all())
            self.assertEqual(frame.daily_net_sales.sum(),-10)

    def test_duplicate_daily_key_is_rejected(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"daily.csv"
            path.write_text("outlet,date,daily_net_sales\nA,2025-01-01,1\nA,2025-01-01,2\n",encoding="utf-8")
            with self.assertRaises(InputError):
                load_daily(path)


class IntegrationTests(unittest.TestCase):
    def test_missing_handoff_is_normal(self):
        with TemporaryDirectory() as temp:
            package=load_package(temp,"regression")
            self.assertFalse(package.ready)
            self.assertIsNone(package.error)

    def test_bad_report_and_null_template_are_not_ready(self):
        invalid=report()
        invalid["metrics"]={"mae":None}
        with self.assertRaises(InputError):
            validate_report(invalid,"regression")
        invalid=report()
        invalid["evaluation_start"]="2025-01-20"
        with self.assertRaises(InputError):
            validate_report(invalid,"regression")

    def test_prediction_lookup_exact_and_safe(self):
        with TemporaryDirectory() as temp:
            write_package(temp)
            package=load_package(temp,"regression")
            self.assertTrue(package.ready)
            request={"outlet":"SHOP001","date":"2025-02-02","history_end":"2025-02-01"}
            result=recorded_prediction(package,request)
            self.assertEqual(result["prediction"],100.0)
            self.assertIsNone(recorded_prediction(package,{**request,"outlet":"SHOP002"}))
            self.assertIsNone(recorded_prediction(package,{**request,"date":"2025-02-03"}))

    def test_probability_threshold_and_bounds(self):
        with TemporaryDirectory() as temp:
            folder=write_package(temp,"classification")
            request={"outlet":"SHOP001","date":"2025-02-02","history_end":"2025-02-01"}
            result=recorded_prediction(load_package(temp,"classification"),request)
            self.assertTrue(result["is_peak"])
            self.assertEqual(result["sales_threshold"],120.0)
            frame=pd.read_csv(folder/"predictions.csv")
            frame["probability"]=1.2
            frame.to_csv(folder/"predictions.csv",index=False)
            self.assertIn("概率",load_package(temp,"classification").error)

    def test_history_is_cut_off_and_next_day_enforced(self):
        frame=pd.DataFrame({"outlet":["A","A","B"],"date":pd.to_datetime(["2025-01-01","2025-01-03","2025-01-01"]),"daily_net_sales":[1,10000,2]})
        request,history=make_request("A","2025-01-02","2025-01-01",frame)
        self.assertEqual(history.daily_net_sales.tolist(),[1])
        with self.assertRaises(InputError):
            make_request("A","2025-01-04","2025-01-01",frame)
        with self.assertRaises(InputError):
            make_request("A","2024-01-02","2024-01-01",frame)
        with self.assertRaises(InputError):
            validate_result({"prediction":1.0,"model_version":"future","training_end":"2025-01-03"},"regression",request)

    def test_missing_threshold_and_bad_interval(self):
        with TemporaryDirectory() as temp:
            folder=write_package(temp,"classification")
            (folder/"peak_thresholds.json").unlink()
            with self.assertRaises(InputError):
                recorded_prediction(load_package(temp,"classification"),{"outlet":"SHOP001","date":"2025-02-02","history_end":"2025-02-01"})
        with self.assertRaises(InputError):
            validate_result({"prediction":100,"lower":110,"upper":120,"interval_label":"test interval","model_version":"v1","training_end":"2025-01-01"},"regression",{"history_end":"2025-02-01"})


class AppTests(unittest.TestCase):
    def app(self,temp):
        from streamlit.testing.v1 import AppTest
        # Each test only writes in its temporary fixture directory.
        with patch.dict(os.environ,{"RESTAURANT_HANDOFF_DIR":temp},clear=False):
            app=AppTest.from_file(str(ROOT/"code/app.py"),default_timeout=45).run()
        return app

    def test_all_pages_without_abc_have_no_exception(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ,{"RESTAURANT_HANDOFF_DIR":temp},clear=False):
            app=self.app(temp)
            self.assertFalse(app.exception)
            for page in ["销售洞察","模型评估","预测工作台","交付与运行","经营总览"]:
                app.radio(key="navigation").set_value(page).run()
                self.assertFalse(app.exception, str(app.exception))
            app.multiselect(key="scope_outlets").set_value([]).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("至少选择" in x.value for x in app.info))

    def test_forecast_missing_and_invalid_date(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ,{"RESTAURANT_HANDOFF_DIR":temp},clear=False):
            app=self.app(temp)
            app.radio(key="navigation").set_value("预测工作台").run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("尚未交付" in x.value for x in app.info))
            app.date_input(key="target_date").set_value(pd.Timestamp("2025-09-28").date())
            app.button[0].click().run()
            self.assertTrue(any("下一天" in x.value for x in app.error))

    def test_real_handoff_contract_can_render(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ,{"RESTAURANT_HANDOFF_DIR":temp},clear=False):
            write_package(temp)
            write_package(temp,"classification")
            app=self.app(temp)
            app.radio(key="navigation").set_value("模型评估").run()
            self.assertFalse(app.exception)
            self.assertGreaterEqual(len(app.metric),7)
            app.radio(key="navigation").set_value("预测工作台").run()
            app.date_input(key="target_date").set_value(pd.Timestamp("2025-02-02").date())
            app.date_input(key="history_end").set_value(pd.Timestamp("2025-02-01").date())
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.metric),2)

    def test_new_a_delivery_resets_old_filter_and_invalid_delivery_falls_back(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ,{"RESTAURANT_HANDOFF_DIR":temp},clear=False):
            app=self.app(temp)
            a=Path(temp)/"a"
            a.mkdir()
            (a/"daily.csv").write_text("outlet,date,daily_net_sales,receipt_count\nSHOP001,2025-02-01,10,1\nSHOP001,2025-02-02,20,2\n",encoding="utf-8")
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.multiselect(key="scope_outlets").value,["SHOP001"])
            self.assertEqual(app.date_input(key="scope_dates").value[0],pd.Timestamp("2025-02-01").date())
            (a/"daily.csv").write_text("wrong\ninvalid\n",encoding="utf-8")
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(any("A 的交付数据未通过检查" in x.value for x in app.warning))

    def test_bad_data_path_is_explained(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ,{"RESTAURANT_HANDOFF_DIR":temp},clear=False):
            app=self.app(temp)
            app.text_input(key="data_dir").set_value(str(Path(temp)/"missing")).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)


if __name__=="__main__":
    unittest.main()
