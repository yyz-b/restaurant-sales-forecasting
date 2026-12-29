"""Train and evaluate the next-day peak classifier using chronological splits."""
from pathlib import Path
import hashlib
import json

import joblib
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, RocCurveDisplay)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
NUM = ['sales_lag_1', 'sales_lag_7', 'sales_mean_7_past', 'receipts_lag_1', 'receipts_lag_7']
CAT = ['outlet', 'weekday']
FEATURES = CAT + NUM

def score(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return dict(n=len(y), positives=int(sum(y)), threshold=threshold, tn=int(tn), fp=int(fp),
                fn=int(fn), tp=int(tp), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, p) if both else np.nan,
                pr_auc=average_precision_score(y, p) if both else np.nan,
                brier=brier_score_loss(y, p))

def main():
    source = ROOT / 'data/processed/daily_features.csv'
    df = pd.read_csv(source, parse_dates=['date'])
    assert not df.duplicated(['outlet', 'date']).any()
    train_all = df[(df['split'] == 'train') & (df['day_status'] == 'observed_sales')]
    thresholds = train_all.groupby('outlet')['daily_net_sales'].quantile(.75).to_dict()
    meta = dict(version='peak-p75-v1', data_version='v1.0.0', source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                definition='training observed days, linear 75th percentile; peak if sales >= threshold',
                currency='IDR', train_start=str(train_all.date.min().date()), train_end=str(train_all.date.max().date()),
                thresholds=thresholds)
    OUT.mkdir(exist_ok=True)
    (OUT / 'peak_thresholds.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    df = df[df.is_model_eligible].copy()
    df['label'] = (df.daily_net_sales >= df.outlet.map(thresholds)).astype(int)
    train, valid, test = (df[df['split'] == s].copy() for s in ('train', 'valid', 'test'))
    assert train.date.max() < valid.date.min() and valid.date.max() < test.date.min()
    pre = ColumnTransformer([('categorical', OneHotEncoder(drop='first', handle_unknown='error'), CAT),
                             ('numeric', StandardScaler(), NUM)])
    model = Pipeline([('preprocess', pre), ('classifier', LogisticRegression(max_iter=2000))])
    model.fit(train[FEATURES], train.label)
    vp = model.predict_proba(valid[FEATURES])[:, 1]
    candidates = np.arange(.10, .91, .05).round(2)
    sweep = pd.DataFrame([score(valid.label, vp, float(t)) for t in candidates])
    # Maximise validation F1, with the higher threshold as deterministic tie-break.
    selected = float(sweep.sort_values(['f1', 'threshold'], ascending=[False, False]).iloc[0].threshold)
    sweep.to_csv(OUT / 'classification_threshold_sweep.csv', index=False)
    (OUT / 'classifier').mkdir(exist_ok=True)
    bundle = dict(model=model, features=FEATURES, probability_threshold=selected, peak_thresholds=meta,
                  model_version='logistic-v1', training_end=str(train.date.max().date()),
                  validation_end=str(valid.date.max().date()), test_start=str(test.date.min().date()),
                  test_end=str(test.date.max().date()), sklearn_version=sklearn.__version__)
    joblib.dump(bundle, OUT / 'classifier/model.joblib')
    rows, predictions = [], []
    majority = int(train.label.mean() >= .5)
    for name, part in [('train', train), ('valid', valid), ('test', test)]:
        prob = model.predict_proba(part[FEATURES])[:, 1]
        part = part.assign(probability=prob, prediction=(prob >= selected).astype(int))
        predictions.append(part[['outlet', 'date', 'split', 'daily_net_sales', 'label', 'probability', 'prediction']])
        for outlet, subset in [('ALL', part)] + list(part.groupby('outlet')):
            for method in ('majority', 'logistic_0.5', 'logistic_selected'):
                pp = np.full(len(subset), float(majority)) if method == 'majority' else subset.probability.to_numpy()
                t = selected if method == 'logistic_selected' else .5
                rows.append(dict(split=name, outlet=outlet, method=method, **score(subset.label, pp, t)))
    pd.DataFrame(rows).to_csv(OUT / 'classification_metrics.csv', index=False)
    pd.concat(predictions).to_csv(OUT / 'classification_predictions.csv', index=False)

    # Approximate penalized-model Hessian intervals, conditional on chosen specification.
    x = model.named_steps['preprocess'].transform(train[FEATURES])
    x = x.toarray() if hasattr(x, 'toarray') else x
    design = np.column_stack([np.ones(len(x)), x])
    coef = np.r_[model.named_steps['classifier'].intercept_, model.named_steps['classifier'].coef_[0]]
    p = expit(design @ coef)
    penalty = np.eye(len(coef)); penalty[0, 0] = 0
    cov = np.linalg.pinv((design.T * (p * (1 - p))) @ design + penalty)
    se = np.sqrt(np.diag(cov))
    names = ['intercept'] + list(model.named_steps['preprocess'].get_feature_names_out())
    pd.DataFrame({'feature': names, 'coefficient': coef, 'approx_se': se, 'odds_ratio': np.exp(coef),
                  'or_lower_95_approx': np.exp(coef - 1.96*se), 'or_upper_95_approx': np.exp(coef + 1.96*se)}).to_csv(OUT / 'classification_odds_ratios.csv', index=False)
    tp = model.predict_proba(test[FEATURES])[:, 1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    cm = confusion_matrix(test.label, tp >= selected, labels=[0, 1])
    axes[0].imshow(cm, cmap='Blues'); axes[0].set(title=f'Test confusion matrix (p >= {selected:.2f})', xlabel='Predicted', ylabel='Observed', xticks=[0,1], yticks=[0,1])
    for (i,j), val in np.ndenumerate(cm): axes[0].text(j, i, str(val), ha='center', va='center')
    if test.label.nunique() == 2:
        RocCurveDisplay.from_predictions(test.label, tp, ax=axes[1]); axes[1].plot([0,1],[0,1], '--', color='gray'); axes[1].set_title('Test ROC')
    else: axes[1].text(.1, .5, 'ROC undefined: one class')
    bins = pd.DataFrame({'p':tp, 'y':test.label}).assign(bin=pd.cut(tp, np.linspace(0,1,6), include_lowest=True)).groupby('bin', observed=True).agg(p=('p','mean'), y=('y','mean'), n=('y','size'))
    bins.to_csv(OUT / 'classification_calibration_bins.csv')
    axes[2].plot([0,1],[0,1], '--', color='gray'); axes[2].plot(bins.p, bins.y, 'o-'); axes[2].set(xlim=(0,1), ylim=(0,1), xlabel='Mean probability', ylabel='Observed frequency', title='Test calibration (5 bins)')
    fig.tight_layout(); fig.savefig(OUT / 'classification_evaluation.png', dpi=200); plt.close(fig)
    print(f'Selected probability threshold: {selected}; test results:')
    print(pd.DataFrame(rows).query("split == 'test' and outlet == 'ALL'").to_string(index=False))

if __name__ == '__main__': main()
