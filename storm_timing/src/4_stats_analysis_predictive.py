#!/usr/bin/env python3
"""Time-horizon predictive evaluation (no data leakage).

Question: Can we predict storm longevity from early observations?
Method: Extract features from first N minutes only, predict if storm exceeds threshold
Horizons: 5, 10, 15, 20 minutes
Validation: 5-fold grouped CV, calibration analysis
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import theilslopes
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, roc_curve, brier_score_loss,
                             precision_recall_fscore_support, confusion_matrix)
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
sns.set_style("whitegrid")


def extract_early_features(tracks_df: pd.DataFrame, horizon_min: float) -> pd.DataFrame:
    """Extract features from first N minutes only."""
    features = []

    for track_key, g in tracks_df.groupby('track_key'):
        g = g[g['timestamp'].notna()].sort_values('timestamp').reset_index(drop=True)
        if len(g) < 2:
            continue

        t0 = g['timestamp'].iloc[0]
        start_date = t0.date()  # Store for temporal grouping
        mins = (g['timestamp'] - t0).dt.total_seconds() / 60.0

        # CRITICAL: Only use data up to horizon
        early = g[mins <= horizon_min].copy()
        if len(early) < 2:
            continue

        early_mins = mins[mins <= horizon_min].values

        # Enforce: storm must actually reach horizon with observations
        if early_mins.max() < horizon_min - 0.5:  # Allow 0.5 min tolerance
            continue

        feat = {
            'track_key': track_key,
            'horizon_min': horizon_min,
            'n_obs': len(early),
            'start_date': start_date,  # For temporal grouping
        }

        # Early features (no future information)
        for var in ['max_dbz', 'area']:
            if var in early.columns:
                series = early[var]
                valid_mask = series.notna()
                vals = series[valid_mask].values
                valid_times = early_mins[valid_mask.values]

                if len(vals) >= 2:
                    feat[f'{var}_initial'] = vals[0]
                    feat[f'{var}_mean_early'] = vals.mean()
                    feat[f'{var}_max_early'] = vals.max()
                    feat[f'{var}_std_early'] = vals.std()
                    try:
                        feat[f'{var}_slope_early'] = theilslopes(vals, valid_times)[0]
                    except:
                        feat[f'{var}_slope_early'] = 0.0

        # Label: full lifetime (known retrospectively)
        full_mins = (g['timestamp'] - t0).dt.total_seconds() / 60.0
        feat['lifetime_actual'] = full_mins.iloc[-1]

        features.append(feat)

    return pd.DataFrame(features)


def evaluate_horizon(df: pd.DataFrame, horizon: float, threshold_percentile: float = 66.7) -> Dict:
    """Evaluate at one horizon with grouped CV.

    Args:
        threshold_percentile: Define long-lived as storms exceeding this percentile
                             of lifetime in training set (default: top 1/3)
    """
    logger.info(f"Horizon {horizon}min, threshold {threshold_percentile}th percentile")

    # Only storms reaching this horizon
    df = df[df['n_obs'] >= 2].copy()

    if len(df) < 100:
        return {'horizon': horizon, 'auc_mean': np.nan}

    # Features
    feat_cols = [c for c in df.columns if '_early' in c or '_initial' in c or c == 'n_obs']
    X = df[feat_cols].fillna(0).values

    # Grouped 5-fold CV by temporal/spatial context (date)
    # This prevents temporal correlation between train/test folds
    if 'start_date' in df.columns:
        groups = pd.factorize(df['start_date'])[0]
        logger.info(f"Grouping by date: {df['start_date'].nunique()} unique dates")
    else:
        # Fallback to track prefix if date not available
        groups = df['track_key'].astype(str).str[:3].astype('category').cat.codes.values
        logger.warning("Date grouping not available, using track prefix")

    cv = GroupKFold(n_splits=10)

    # Hyperparameter grid for tuning
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [6, 8, 10, 12],
        'min_samples_split': [2, 5, 10],
        'max_features': ['sqrt', 'log2']
    }

    aucs, briers = [], []
    precisions, recalls, f1s = [], [], []
    thresholds_used = []
    best_params_list = []
    all_y_true = []
    all_y_pred = []
    feature_importances = []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, groups=groups)):
        # Choose threshold from TRAINING fold only (no leakage)
        train_lifetimes = df.iloc[train_idx]['lifetime_actual'].values
        threshold = np.percentile(train_lifetimes, threshold_percentile)
        thresholds_used.append(threshold)

        # Apply threshold to both sets
        y_train = (df.iloc[train_idx]['lifetime_actual'].values >= threshold).astype(int)
        y_test = (df.iloc[test_idx]['lifetime_actual'].values >= threshold).astype(int)

        # Nested GridSearchCV for hyperparameter tuning
        # Inner CV: 5-fold to find best params on training data
        inner_cv = GroupKFold(n_splits=5)
        train_groups = groups[train_idx]

        rf_base = RandomForestClassifier(random_state=42, class_weight='balanced')
        grid_search = GridSearchCV(
            rf_base, param_grid, cv=inner_cv, scoring='roc_auc',
            n_jobs=-1, verbose=0
        )
        grid_search.fit(X[train_idx], y_train, groups=train_groups)

        best_params_list.append(grid_search.best_params_)

        # Calibrate best model using isotonic regression
        calibrated_rf = CalibratedClassifierCV(
            grid_search.best_estimator_, method='isotonic', cv='prefit'
        )
        calibrated_rf.fit(X[train_idx], y_train)

        # Use calibrated model for predictions
        y_pred = calibrated_rf.predict_proba(X[test_idx])[:, 1]
        y_pred_binary = calibrated_rf.predict(X[test_idx])

        # Compute metrics
        aucs.append(roc_auc_score(y_test, y_pred))
        briers.append(brier_score_loss(y_test, y_pred))

        # Additional classification metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred_binary, average='binary', zero_division=0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

        # Feature importance (from uncalibrated model)
        feature_importances.append(grid_search.best_estimator_.feature_importances_)

        # Collect for calibration curve
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)

    logger.info(f"Threshold: {np.mean(thresholds_used):.1f}±{np.std(thresholds_used):.1f}min")
    logger.info(f"AUC: {np.mean(aucs):.3f}±{np.std(aucs):.3f}, Brier: {np.mean(briers):.3f}")
    logger.info(f"Precision: {np.mean(precisions):.3f}±{np.std(precisions):.3f}, Recall: {np.mean(recalls):.3f}±{np.std(recalls):.3f}, F1: {np.mean(f1s):.3f}±{np.std(f1s):.3f}")

    mean_fi = np.mean(feature_importances, axis=0)
    std_fi = np.std(feature_importances, axis=0)

    from collections import Counter
    logger.info("Best params: " + ", ".join([f"{p}: {Counter([bp[p] for bp in best_params_list]).most_common(1)[0][0]}" for p in param_grid.keys()]))

    # Compute calibration curve
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    prob_true, prob_pred = calibration_curve(all_y_true, all_y_pred, n_bins=10, strategy='uniform')

    return {
        'horizon': horizon,
        'n_storms': len(df),
        'threshold_mean': np.mean(thresholds_used),
        'threshold_std': np.std(thresholds_used),
        'auc_mean': np.mean(aucs),
        'auc_std': np.std(aucs),
        'brier_mean': np.mean(briers),
        'brier_std': np.std(briers),
        'precision_mean': np.mean(precisions),
        'precision_std': np.std(precisions),
        'recall_mean': np.mean(recalls),
        'recall_std': np.std(recalls),
        'f1_mean': np.mean(f1s),
        'f1_std': np.std(f1s),
        'best_params': best_params_list,
        'feature_importance_mean': mean_fi,
        'feature_importance_std': std_fi,
        'feature_names': feat_cols,
        'calibration': {'prob_true': prob_true, 'prob_pred': prob_pred}
    }


def run_multi_horizon(tracks_df: pd.DataFrame, threshold_percentile: float, output_dir: Path):
    """Evaluate multiple horizons."""
    horizons = [5, 10, 15, 20]
    results = [evaluate_horizon(extract_early_features(tracks_df, h), h, threshold_percentile) for h in horizons]

    calibration_data = {h: results[i]['calibration'] for i, h in enumerate(horizons)}

    for i, h in enumerate(horizons):
        if 'feature_names' in results[i]:
            pd.DataFrame({
                'feature': results[i]['feature_names'],
                'importance_mean': results[i]['feature_importance_mean'],
                'importance_std': results[i]['feature_importance_std']
            }).sort_values('importance_mean', ascending=False).to_csv(
                output_dir / f'feature_importance_horizon_{h}min.csv', index=False
            )
            logger.info(f"Saved feature importance for {h}min")

    results_clean = [{k: v for k, v in r.items() if k not in ['calibration', 'best_params', 'feature_importance_mean', 'feature_importance_std', 'feature_names']} for r in results]
    results_df = pd.DataFrame(results_clean)
    results_df.to_csv(output_dir / 'predictive_horizon_results.csv', index=False)
    logger.info(f"\n{results_df}")

    import matplotlib
    matplotlib.rcParams['axes.facecolor'] = [0.9,0.9,0.9]

    fig, ax = plt.subplots(figsize=(7.1, 5))
    ax.errorbar(results_df['horizon'], results_df['auc_mean'], yerr=results_df['auc_std'], fmt='o-', capsize=5, linewidth=2, markersize=8, color='dodgerblue')
    ax.axhline(0.5, color='k', linestyle='--', alpha=0.5, label='Random')

    # Add sample size annotations
    for _, row in results_df.iterrows():
        ax.text(row['horizon'].item(), row['auc_mean'].item() + 0.03,
                f"n={row['n_storms'].item():,.0f}",
                ha='center', va='bottom', fontsize=9, color='darkblue')

    ax.set_xlabel('Forecast Horizon (mins)')
    ax.set_ylabel('Cross-Validated AUC')
    ax.set_title(f'Early Prediction of Storm Longevity (Calibrated, Threshold: {threshold_percentile}th percentile)')
    ax.legend()
    ax.grid(ls='--', alpha=0.3)
    ax.set_ylim(0.4, 1.0)
    plt.tight_layout()
    plt.savefig(output_dir / 'fig_predictive_horizon.png', dpi=300, bbox_inches='tight')
    logger.info(f"Saved {output_dir / 'fig_predictive_horizon.png'}")
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    feature_name_map = {
        'max_dbz_initial': 'Initial Refl.', 'max_dbz_mean_early': 'Mean Refl.',
        'max_dbz_max_early': 'Max Refl.', 'max_dbz_std_early': 'Std. Refl.',
        'max_dbz_slope_early': 'Refl. Growth',
        'area_initial': 'Initial Cell Area', 'area_mean_early': 'Mean Cell Area',
        'area_max_early': 'Max Cell Area', 'area_std_early': 'Std. Cell Area',
        'area_slope_early': 'Cell Area Growth',
        'n_obs': 'Obs. Count'
    }

    for i, h in enumerate(horizons):
        ax = axes[i]
        if 'feature_names' in results[i]:
            feat_names = results[i]['feature_names']
            importance_mean = results[i]['feature_importance_mean']
            importance_std = results[i]['feature_importance_std']

            sorted_idx = np.argsort(importance_mean)[::-1][:5]
            sorted_names = [feature_name_map.get(feat_names[idx], feat_names[idx]) for idx in sorted_idx]
            sorted_importance = importance_mean[sorted_idx]
            sorted_std = importance_std[sorted_idx]

            y_pos = np.arange(len(sorted_names))
            ax.barh(y_pos, sorted_importance, xerr=sorted_std, capsize=3, color='dodgerblue')
            ax.set_yticks(y_pos)
            ax.set_yticklabels(sorted_names, fontsize=13)
            ax.invert_yaxis()
            ax.set_xlabel('Feature Importance', fontsize=13)
            ax.set_title(f'Horizon: {h} min', fontsize=14)
            ax.grid(ls='--')

    plt.suptitle('Top 5 Predictive Features by Time Horizon', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_dir / 'fig_feature_importance.png', dpi=300, bbox_inches='tight')
    logger.info(f"Saved {output_dir / 'fig_feature_importance.png'}")
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for i, h in enumerate(horizons):
        ax = axes[i]
        cal = calibration_data[h]
        ax.plot(cal['prob_pred'], cal['prob_true'], 'o-', linewidth=2, markersize=6, label='Model')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect')
        ax.set_xlabel('Predicted Probability', fontsize=13); ax.set_ylabel('Observed Frequency', fontsize=13)
        ax.set_title(f'Horizon: {h} min'); ax.legend(loc='upper left')
        ax.grid(ls='--', alpha=0.3); ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05); ax.set_aspect('equal')

    plt.suptitle(f'Reliability Curves (Threshold: {threshold_percentile}th percentile)', fontsize=13)
    plt.tight_layout()
    plt.savefig(output_dir / 'fig_reliability_curves.png', dpi=300, bbox_inches='tight')
    logger.info(f"Saved {output_dir / 'fig_reliability_curves.png'}")
    plt.close()


if __name__ == '__main__':
    base = Path(__file__).resolve().parents[2]
    tracks_path = base / 'data' / 'stats_tracks.parquet'
    output_dir = base / 'results'

    logger.info("Loading tracks...")
    tracks = pd.read_parquet(tracks_path)

    threshold_percentile = 75  # Define long-lived as top 1/3
    logger.info(f"Longevity threshold: {threshold_percentile}th percentile (computed per-fold)")

    run_multi_horizon(tracks, threshold_percentile, output_dir)
    logger.info("\nPredictive evaluation complete (no leakage)")
