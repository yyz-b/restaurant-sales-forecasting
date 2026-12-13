"""Next-day inference for the D prototype, using the same feature engine as training."""
from pathlib import Path
import argparse
import json
import joblib
import pandas as pd
from feature_utils import build_single_day_features

ROOT = Path(__file__).resolve().parents[1]

def predict_peak(history_df, outlet, target_date, cutoff_date=None, model_path=None):
    """Return probability, alert and both threshold versions; reject insufficient history."""
    bundle = joblib.load(model_path or ROOT / 'outputs/classifier/model.joblib')
    if outlet not in bundle['peak_thresholds']['thresholds']:
        raise ValueError(f'Outlet is absent from trained model: {outlet}')
    target = pd.Timestamp(target_date).normalize()
    if pd.isna(target):
        raise ValueError('Target date must be a valid date')
    if target <= pd.Timestamp(bundle['validation_end']):
        raise ValueError('Target date must be after validation_end: model and alert threshold use data through that date')
    relevant = history_df.loc[history_df['outlet'] == outlet, ['date']].copy()
    relevant['date'] = pd.to_datetime(relevant['date'], errors='raise').dt.normalize()
    cutoff = pd.Timestamp(cutoff_date).normalize() if cutoff_date is not None else target - pd.Timedelta(days=1)
    if pd.isna(cutoff):
        raise ValueError('Cutoff date must be a valid date')
    if relevant.loc[relevant.date <= cutoff, 'date'].duplicated().any():
        raise ValueError('Duplicate outlet/date records in available history')
    features = build_single_day_features(history_df, outlet, target_date, cutoff_date)
    if not features['is_ready_for_prediction']:
        raise ValueError('Insufficient history: ' + ', '.join(features['missing_required_features']))
    prob = float(bundle['model'].predict_proba(pd.DataFrame([features])[bundle['features']])[0, 1])
    return dict(outlet=outlet, date=features['date'], cutoff_date=features['cutoff_date'],
                peak_probability=prob, is_peak_alert=bool(prob >= bundle['probability_threshold']),
                probability_threshold=bundle['probability_threshold'],
                sales_threshold_idr=bundle['peak_thresholds']['thresholds'][outlet],
                threshold_version=bundle['peak_thresholds']['version'], model_version=bundle['model_version'],
                evaluation_range=[bundle['test_start'], bundle['test_end']],
                within_evaluation_range=bool(pd.Timestamp(bundle['test_start']) <= target <= pd.Timestamp(bundle['test_end'])),
                note='Experimental model; test performance was poor. Outside the evaluation range, performance is unverified.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--outlet', required=True)
    parser.add_argument('--date', required=True, help='Target date YYYY-MM-DD')
    parser.add_argument('--cutoff', default=None, help='Last available history date')
    args = parser.parse_args()
    history = pd.read_csv(ROOT / 'data/processed/daily_features.csv')
    print(json.dumps(predict_peak(history, args.outlet, args.date, args.cutoff), ensure_ascii=False, indent=2))
