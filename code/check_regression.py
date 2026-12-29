"""重新计算测试指标，逐日复核模型接口与历史边界。"""
import numpy as np
import pandas as pd
from predict_regression import load_bundle, predict_one
from regression_features import PROJECT_ROOT, load_daily_features, usable_rows

OUTPUT_DIR = PROJECT_ROOT / "output"
bundle = load_bundle()
daily, source = load_daily_features()
assert source == bundle["data_source"]
test = pd.read_csv(OUTPUT_DIR / "regression_predictions_test.csv", parse_dates=["date"])
metrics = pd.read_csv(OUTPUT_DIR / "regression_metrics.csv")
keys = ["outlet", "date"]
expected = usable_rows(daily).query("split == 'test'").set_index(keys).sort_index()
actual = test.set_index(keys).sort_index()
assert actual.index.equals(expected.index) and test.split.eq("test").all()
np.testing.assert_allclose(actual.daily_net_sales, expected.daily_net_sales)
np.testing.assert_allclose(actual.pred_baseline, expected.sales_lag_7)
np.testing.assert_allclose(test.residual, test.daily_net_sales - test.pred_final)
for row in metrics.query("split == 'test'").itertuples():
    group = test if row.outlet == "ALL" else test[test.outlet == row.outlet]
    assert len(group) == row.n
    y = group.daily_net_sales
    err = y - (group.pred_baseline if row.model == "seasonal_naive_lag7" else group.pred_final)
    np.testing.assert_allclose([err.abs().mean(), np.sqrt((err**2).mean()),
                                1 - (err**2).sum()/((y-y.mean())**2).sum()],
                               [row.MAE, row.RMSE, row.R2], atol=1e-8)

covered = []
for r in test.itertuples():
    past = daily[daily.date < r.date]
    result = predict_one(r.outlet, r.date, bundle, past)
    np.testing.assert_allclose(result["predicted_net_sales"], r.pred_final, rtol=0, atol=.01)
    lag = past[(past.outlet == r.outlet) & (past.date == r.date - pd.Timedelta(days=7))]
    np.testing.assert_allclose(lag.daily_net_sales.item(), r.pred_baseline)
    if bundle["kind"] == "ridge":
        assert result["mean_ci_95"] is None
        low, high = result["prediction_interval_95"]
        covered.append(low <= r.daily_net_sales <= high)

day = test.date.min()
delta = pd.Timedelta(days=1)
shop = test.outlet.iloc[0]
for outlet, target, history, end in [
    ("UNKNOWN", day, daily, None), (shop, day-delta, daily, None),
    (shop, test.date.max()+delta, daily, None), (shop, day, daily, day),
    (shop, day, daily, day-2*delta), (shop, day, daily[daily.date != day-3*delta], None)
]:
    try:
        predict_one(outlet, target, bundle, history, end)
    except ValueError:
        continue
    raise AssertionError((outlet, target, end))
print("PASS", len(test), "predictions, metrics and 6 boundary cases")
if covered:
    print("margin", bundle["valid_margin"], "covered", sum(covered), "/", len(covered))
print(test[["daily_net_sales","pred_final"]].mean())
print(daily.groupby("outlet").daily_net_sales.mean())

