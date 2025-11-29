#!/usr/bin/env python3
"""Statistical analysis with physically meaningful features and time quantification.

This version addresses:
1. Quantifying specific time thresholds (e.g., "storms lasting >X min transition at Y min")
2. Using only scientifically explainable features (time, intensity, rates)

IMPORTANT - Data Leakage Warning:
This is a RETROSPECTIVE association study. Features use full lifecycle data, so ML
results (AUC~1.0) reflect perfect hindsight, not prediction. For prospective
prediction, see stats_analysis_predictive.py which uses time-horizon evaluation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


def prepare_data(features_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare data with physically meaningful features only."""
    df = features_df.copy()

    # Calculate relative transition timing (key predictor)
    df['t_p_rel'] = df['transition_time_minutes'] / df['lifetime_minutes_obs']

    # Define long-lived storms (top quartile of lifetime)
    lifetime_q75 = df['lifetime_minutes_obs'].quantile(0.75)
    df['is_longlived'] = (df['lifetime_minutes_obs'] >= lifetime_q75).astype(int)

    # Log statistics
    logger.info(f"Data preparation:")
    logger.info(f"  Total storms: {len(df)}")
    logger.info(f"  Lifetime Q75 threshold: {lifetime_q75:.1f} minutes")
    logger.info(f"  Long-lived storms: {df['is_longlived'].sum()} ({df['is_longlived'].mean()*100:.1f}%)")

    return df


def quantify_transition_times(df: pd.DataFrame) -> Dict:
    """Quantify transition timing for different lifetime categories.

    Answers: "Storms lasting >X minutes typically transition at Y minutes after initiation"
    """
    logger.info("Quantifying transition times by storm lifetime categories")

    lifetime_bins = [0, 15, 30, 45, 60, 90, 120, np.inf]
    lifetime_labels = ['0-15min', '15-30min', '30-45min', '45-60min',
                       '60-90min', '90-120min', '>120min']

    df['lifetime_category'] = pd.cut(df['lifetime_minutes_obs'],
                                      bins=lifetime_bins,
                                      labels=lifetime_labels)

    results = []
    for category in lifetime_labels:
        subset = df[df['lifetime_category'] == category]
        if len(subset) == 0:
            continue

        stats = {
            'category': category,
            'n_storms': len(subset),
            'lifetime_mean_min': subset['lifetime_minutes_obs'].mean(),
            'transition_median_min': subset['transition_time_minutes'].median(),
            'transition_q25_min': subset['transition_time_minutes'].quantile(0.25),
            'transition_q75_min': subset['transition_time_minutes'].quantile(0.75),
            't_p_rel_median': subset['t_p_rel'].median(),
            't_p_rel_mean': subset['t_p_rel'].mean()
        }
        results.append(stats)

        logger.info(f"{category}: n={stats['n_storms']}, trans={stats['transition_median_min']:.1f}min "
                   f"(IQR: {stats['transition_q25_min']:.1f}-{stats['transition_q75_min']:.1f}), "
                   f"rel={stats['t_p_rel_median']:.2f}")

    results_df = pd.DataFrame(results)

    longlived_subset = df[df['is_longlived'] == 1]
    longlived_stats = {
        'median': longlived_subset['transition_time_minutes'].median(),
        'q25': longlived_subset['transition_time_minutes'].quantile(0.25),
        'q75': longlived_subset['transition_time_minutes'].quantile(0.75),
        't_p_rel': longlived_subset['t_p_rel'].median()
    }

    logger.info(f"Long-lived storms (>{df['lifetime_minutes_obs'].quantile(0.75):.1f}min): "
               f"n={len(longlived_subset)}, trans={longlived_stats['median']:.1f}min "
               f"(IQR: {longlived_stats['q25']:.1f}-{longlived_stats['q75']:.1f}), rel={longlived_stats['t_p_rel']:.2f}")

    return {
        'results_by_category': results_df,
        'longlived_transition_median': longlived_stats['median'],
        'longlived_transition_q25': longlived_stats['q25'],
        'longlived_transition_q75': longlived_stats['q75'],
        'longlived_t_p_rel_median': longlived_stats['t_p_rel']
    }


def test_hypothesis_glm_physical(df: pd.DataFrame) -> Dict:
    """Test hypothesis using ONLY physically meaningful features."""
    logger.info("Testing hypothesis with physically meaningful features")

    physical_features = [
        'is_longlived', 't_p_rel',
        'lifetime_minutes_obs', 'transition_time_minutes',
        'max_dbz_peak', 'max_dbz_slope_growth', 'max_dbz_slope_decay',
        'area_peak'
    ]

    analysis_df = df[physical_features].dropna()
    logger.info(f"Using {len(analysis_df)} storms with complete measurements")

    # Model with t_p_rel as primary predictor (exclude multicollinear features)
    formula = 'is_longlived ~ t_p_rel + max_dbz_peak + max_dbz_slope_growth + area_peak + max_dbz_slope_decay'
    model = smf.logit(formula, data=analysis_df).fit(cov_type='HC3')

    # Extract t_p_rel results
    t_p_rel_coef = model.params['t_p_rel']
    t_p_rel_pvalue = model.pvalues['t_p_rel']
    t_p_rel_or = np.exp(t_p_rel_coef)
    t_p_rel_ci = np.exp(model.conf_int().loc['t_p_rel'])

    print(model.summary())

    logger.info(f"t_p_rel: OR={t_p_rel_or:.4f}, p={t_p_rel_pvalue:.4e}, CI=[{t_p_rel_ci[0]:.4f}, {t_p_rel_ci[1]:.4f}]")

    # All coefficients
    logger.info("All coefficients (OR):")
    for param in model.params.index:
        if param != 'Intercept':
            or_val = np.exp(model.params[param])
            logger.info(f"  {param}: {or_val:.4f} (p={model.pvalues[param]:.4e})")

    success = (t_p_rel_or > 1.0) and (t_p_rel_pvalue < 0.05)
    logger.info(f"Hypothesis: {'SUPPORTED' if success else 'NOT SUPPORTED'} (OR>1: {t_p_rel_or > 1.0}, p<0.05: {t_p_rel_pvalue < 0.05})")

    return {
        'model': model,
        'odds_ratio': t_p_rel_or,
        'p_value': t_p_rel_pvalue,
        'ci_lower': t_p_rel_ci[0],
        'ci_upper': t_p_rel_ci[1],
        'success': success
    }


def compare_nested_glm_models(df: pd.DataFrame) -> Dict:
    """Compare nested GLM models to test if timing adds information beyond physical features.

    Model 0 (Baseline): Physical features only
    Model 1 (Extended): Physical + Timing features
    """
    logger.info("Comparing nested GLM models: baseline vs extended")

    baseline_features = ['max_dbz_peak', 'area_peak', 'max_dbz_slope_growth', 'max_dbz_slope_decay']
    timing_features = ['t_p_rel']
    extended_features = baseline_features + timing_features

    df_complete = df[extended_features + ['is_longlived']].dropna()
    y = df_complete['is_longlived'].values
    logger.info(f"Dataset: {len(df_complete)} storms, long-lived: {y.sum()} ({y.mean()*100:.1f}%)")

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(df_complete[extended_features]),
                           columns=extended_features, index=df_complete.index)

    # Fit models
    X0 = sm.add_constant(X_scaled[baseline_features])
    X1 = sm.add_constant(X_scaled)
    model0 = sm.Logit(y, X0).fit(disp=0)
    model1 = sm.Logit(y, X1).fit(disp=0)

    # Model comparison
    lr_stat = -2 * (model0.llf - model1.llf)
    lr_pval = chi2.sf(lr_stat, df=len(timing_features))
    delta_aic = model1.aic - model0.aic

    # AUC on test split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y)
    model0_train = sm.Logit(y_train, sm.add_constant(X_train[baseline_features])).fit(disp=0)
    model1_train = sm.Logit(y_train, sm.add_constant(X_train)).fit(disp=0)

    y_pred0 = model0_train.predict(sm.add_constant(X_test[baseline_features]))
    y_pred1 = model1_train.predict(sm.add_constant(X_test))
    auc0 = roc_auc_score(y_test, y_pred0)
    auc1 = roc_auc_score(y_test, y_pred1)

    logger.info(f"Model 0: AIC={model0.aic:.1f}, AUC={auc0:.4f}")
    logger.info(f"Model 1: AIC={model1.aic:.1f}, AUC={auc1:.4f}")
    logger.info(f"Comparison: ΔAIC={delta_aic:.1f}, LR p={lr_pval:.2e}, ΔAUC={auc1-auc0:.4f}")

    evidence = "Strong" if delta_aic < -10 else "Moderate" if delta_aic < -2 else "Weak"
    logger.info(f"Evidence for timing: {evidence} (ΔAIC={delta_aic:.1f})")

    return {
        'model0': model0, 'model1': model1,
        'model0_aic': model0.aic, 'model1_aic': model1.aic,
        'delta_aic': delta_aic, 'delta_bic': model1.bic - model0.bic,
        'lr_statistic': lr_stat, 'lr_test_pvalue': lr_pval,
        'pseudo_r2_model0': model0.prsquared, 'pseudo_r2_model1': model1.prsquared,
        'auc_baseline': auc0, 'auc_extended': auc1, 'auc_improvement': auc1 - auc0,
        'baseline_features': baseline_features, 'extended_features': extended_features,
        'y_test': y_test, 'y_pred_baseline': y_pred0, 'y_pred_extended': y_pred1
    }


def create_visualizations(df: pd.DataFrame, time_quant: Dict, glm_results: Dict,
                          model_comp: Dict, output_dir: Path):

    """Create publication-quality figures."""
    output_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.rcParams['axes.facecolor'] = [0.9,0.9,0.9]

    # Figure 1: Transition timing
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    category_data = time_quant['results_by_category']
    x_pos = np.arange(len(category_data))

    # Clean labels: remove 'min' suffix
    clean_labels = [cat.replace('min', '') for cat in category_data['category']]

    # Panel A: Absolute timing
    axes[0].errorbar(x_pos, category_data['transition_median_min'],
                    yerr=[category_data['transition_median_min'] - category_data['transition_q25_min'],
                          category_data['transition_q75_min'] - category_data['transition_median_min']],
                    fmt='o-', capsize=5, linewidth=2, markersize=8, color='seagreen')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(clean_labels, ha='center')
    axes[0].set_xlabel('Storm Lifetime (minutes)', fontsize=13)
    axes[0].set_ylabel('Transition Time After Initiation (minutes)', fontsize=13)
    axes[0].set_title('a) Absolute Transition Timing by Storm Duration', fontsize=13)
    axes[0].grid(ls='--')

    # Panel B: Relative timing
    axes[1].bar(x_pos, category_data['t_p_rel_median'], color='dodgerblue', width=0.6)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(clean_labels, ha='center')
    axes[1].set_xlabel('Storm Lifetime (minutes)', fontsize=13)
    axes[1].set_ylabel('Relative Transition Timing', fontsize=13)
    axes[1].set_title('b) Relative Transition Timing (fraction of lifecycle)', fontsize=13)
    axes[1].axhline(y=0.5, color='black', linestyle='--', linewidth=1, label='Midpoint')
    axes[1].legend()
    axes[1].grid(ls='--')

    plt.tight_layout()
    plt.savefig(output_dir / 'fig1_transition_timing_quantified.png', dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_dir / 'fig1_transition_timing_quantified.png'}")
    plt.close()

    # Figure 2: ROC curves
    fig, ax = plt.subplots(figsize=(5, 5.1))
    fpr_base, tpr_base, _ = roc_curve(model_comp['y_test'], model_comp['y_pred_baseline'])
    fpr_ext, tpr_ext, _ = roc_curve(model_comp['y_test'], model_comp['y_pred_extended'])

    ax.plot(fpr_base, tpr_base, label=f'Physical Only (AUC={model_comp["auc_baseline"]:.3f})', linewidth=2, color='dodgerblue')
    ax.plot(fpr_ext, tpr_ext, label=f'Physical + Timing (AUC={model_comp["auc_extended"]:.3f})', linewidth=2, color='tomato')
    ax.plot([0, 1], [0, 1], color='gray', ls='--')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('AUC of ROC Curve')
    ax.legend()
    ax.grid(ls='--', alpha=0.3)
    ax.set_xlim([0,1])
    ax.set_ylim([0,1])
    plt.tight_layout()
    plt.savefig(output_dir / 'fig2_roc_model_comparison.png', dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_dir / 'fig2_roc_model_comparison.png'}")
    plt.close()

    # Figure 3: Coefficient plot
    fig, ax = plt.subplots(figsize=(7, 5))
    model1 = model_comp['model1']
    params = model1.params.drop('const')
    conf_int = model1.conf_int().drop('const')
    odds_ratios = np.exp(params)
    ci_lower, ci_upper = np.exp(conf_int[0]), np.exp(conf_int[1])

    feature_name_map = {
        'max_dbz_peak': 'Peak Intensity \n(dBZ)',
        'area_peak': 'Peak Area \n(km²)',
        'max_dbz_slope_growth': 'Growth Rate \n(dBZ/min)',
        'max_dbz_slope_decay': 'Decay Rate \n(dBZ/min)',
        't_p_rel': 'Transition Timing \n(relative)'
    }

    sort_idx = odds_ratios.argsort()
    feature_names = [feature_name_map.get(f, f) for f in params.index[sort_idx]]
    odds_sorted = odds_ratios.iloc[sort_idx]
    ci_lower_sorted = ci_lower.iloc[sort_idx]
    ci_upper_sorted = ci_upper.iloc[sort_idx]

    y_pos = np.arange(len(feature_names))
    colors = ['tomato' if 'Transition Timing' in f else 'dodgerblue' for f in feature_names]

    ax.errorbar(odds_sorted, y_pos, xerr=[odds_sorted - ci_lower_sorted, ci_upper_sorted - odds_sorted],
                fmt='o', markersize=8, capsize=5, linewidth=2, elinewidth=2)
    for i, (or_val, color) in enumerate(zip(odds_sorted, colors)):
        ax.plot(or_val, i, 'o', markersize=8, color=color)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_names, fontsize=10)
    ax.set_xlabel('Odds Ratio (95% CI)', fontsize=12)
    ax.set_title('Independent Predictors of Storm Longevity', fontsize=13)
    ax.axvline(x=1.0, color='black', linestyle='--', alpha=0.5, linewidth=1.5)
    ax.grid(alpha=0.3, linestyle='--')
    # ax.set_xscale('log')

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='dodgerblue', label='Physical'),
        Patch(facecolor='tomato', label='Timing'),
        plt.Line2D([0], [0], color='black', linestyle='--', label='OR = 1')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig3_coefficient_plot.png', dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_dir / 'fig3_coefficient_plot.png'}")
    plt.close()


if __name__ == '__main__':
    base = Path(__file__).resolve().parents[2]
    features_path = base / 'data' / 'stats_features.parquet'
    output_dir = base / 'results'

    logger.info("Loading features...")
    features = pd.read_parquet(features_path)
    df = prepare_data(features)

    time_quant = quantify_transition_times(df)
    glm_results = test_hypothesis_glm_physical(df)
    model_comp = compare_nested_glm_models(df)

    logger.info("Creating visualizations...")
    create_visualizations(df, time_quant, glm_results, model_comp, output_dir)

    # Final summary
    logger.info("FINAL RESULTS SUMMARY")
    logger.info(f"GLM: {'SUPPORTED' if glm_results['success'] else 'NOT SUPPORTED'} "
               f"(OR={glm_results['odds_ratio']:.4f}, p={glm_results['p_value']:.4e})")
    logger.info(f"Model Comp: ΔAIC={model_comp['delta_aic']:.1f}, LR p={model_comp['lr_test_pvalue']:.2e}, "
               f"ΔAUC={model_comp['auc_improvement']:.4f}")
    logger.info(f"Long-lived timing: median={time_quant['longlived_transition_median']:.1f}min, "
               f"rel={time_quant['longlived_t_p_rel_median']:.2f}")

    results_summary = {
        'glm_odds_ratio': glm_results['odds_ratio'], 'glm_p_value': glm_results['p_value'],
        'glm_ci_lower': glm_results['ci_lower'], 'glm_ci_upper': glm_results['ci_upper'],
        'glm_success': glm_results['success'],
        'model_comp_delta_aic': model_comp['delta_aic'], 'model_comp_delta_bic': model_comp['delta_bic'],
        'model_comp_lr_pvalue': model_comp['lr_test_pvalue'],
        'model_comp_pseudo_r2_improvement': model_comp['pseudo_r2_model1'] - model_comp['pseudo_r2_model0'],
        'model_comp_auc_baseline': model_comp['auc_baseline'], 'model_comp_auc_extended': model_comp['auc_extended'],
        'model_comp_auc_improvement': model_comp['auc_improvement'],
        'longlived_transition_median_min': float(time_quant['longlived_transition_median']),
        'longlived_transition_q25_min': float(time_quant['longlived_transition_q25']),
        'longlived_transition_q75_min': float(time_quant['longlived_transition_q75']),
        'longlived_t_p_rel_median': float(time_quant['longlived_t_p_rel_median'])
    }

    pd.Series(results_summary).to_json(output_dir / 'results_summary_v2.json', indent=2)
    logger.info(f"Results saved to {output_dir / 'results_summary_v2.json'}")
    time_quant['results_by_category'].to_csv(output_dir / 'transition_timing_by_lifetime.csv', index=False)
    logger.info(f"Timing table saved to {output_dir / 'transition_timing_by_lifetime.csv'}")
