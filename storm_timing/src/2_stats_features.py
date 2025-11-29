#!/usr/bin/env python3
"""Extract per-track lifecycle features from storm time series.

This module computes aggregate statistics for each storm track including
start/end values, peaks, and temporal trends. Features are extracted for
both the entire lifecycle and adaptive growth/decay phases.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ('area', 'core_mean_y', 'core_mean_x', 'max_dbz')
PHASE_DETECTION_VARS = ('area', 'max_dbz')  # Variables used to detect lifecycle phases


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    """Calculate robust Theil-Sen slope with light smoothing."""
    from scipy.stats import theilslopes
    from scipy.ndimage import median_filter
    valid = ~(np.isnan(x) | np.isnan(y))
    x_clean, y_clean = x[valid], y[valid]
    if len(x_clean) < 2:
        return np.nan
    # Light 3-point median filter if enough points
    if len(y_clean) >= 3:
        y_clean = median_filter(y_clean, size=3, mode='nearest')
    try:
        return float(theilslopes(y_clean, x_clean)[0])
    except Exception as e:
        print(f"Slope calculation error: {e}")
        return np.nan


def _detect_growth_decay_transition(track: pd.DataFrame, min_phase_len: int = 2) -> int:
    """Detect transition point ensuring minimum phase length for stable slopes."""
    n = len(track)
    if n < 2 * min_phase_len:
        return max(min_phase_len, n // 2)

    peak_indices = [int(np.nanargmax(track[var].values)) for var in PHASE_DETECTION_VARS
                    if var in track.columns and not np.all(np.isnan(track[var].values))]
    if not peak_indices:
        return n // 2

    transition_idx = int(np.median(peak_indices))
    # Clamp to ensure min_phase_len in both phases
    transition_idx = max(min_phase_len, min(transition_idx, n - min_phase_len))
    return transition_idx


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract lifecycle features from storm track time series."""
    df = df.sort_values(['track_key', 'timestamp'])
    rows = []
    total_tracks = df['track_key'].nunique()
    print(f"Extracting features from {total_tracks} tracks")

    phase_stats = {'only_growth': 0, 'only_decay': 0, 'both_phases': 0, 'no_phases': 0}

    for key, g in df.groupby('track_key'):
        g = g[g['timestamp'].notna()].copy()
        if len(g) == 0:
            continue
        g = g.reset_index(drop=True)
        t0 = g['timestamp'].iloc[0]
        mins = (g['timestamp'] - t0).dt.total_seconds() / 60.0

        # Guard against zero-duration tracks
        if mins.iloc[-1] <= 0:
            continue

        transition_idx = _detect_growth_decay_transition(g)
        transition_idx = min(transition_idx, len(g) - 1)  # Clamp to valid range

        growth_phase = g.iloc[:transition_idx]
        decay_phase = g.iloc[transition_idx:]
        growth_mins = mins.iloc[:transition_idx]
        decay_mins = mins.iloc[transition_idx:] - mins.iloc[transition_idx]

        if len(growth_phase) >= 2 and len(decay_phase) >= 2:
            phase_stats['both_phases'] += 1
        elif len(growth_phase) >= 2:
            phase_stats['only_growth'] += 1
        elif len(decay_phase) >= 2:
            phase_stats['only_decay'] += 1
        else:
            phase_stats['no_phases'] += 1

        out = {
            'track_key': key, 
            'frames': len(g), 
            'lifetime_minutes_obs': mins.iloc[-1] if len(mins) else 0.0, 
            'transition_idx': transition_idx, 
            'transition_time_minutes': mins.iloc[transition_idx] if transition_idx < len(mins) else np.nan, 
            'growth_frames': len(growth_phase), 
            'decay_frames': len(decay_phase)
            }

        for col in FEATURE_COLUMNS:
            if col not in g.columns:
                print(f"Track {key}: missing column '{col}'")
                continue
            series = g[col].astype(float)
            out.update({
                f'{col}_start': series.iloc[0], 
                f'{col}_end': series.iloc[-1], 
                f'{col}_peak': np.nanmax(series), 
                f'{col}_slope_all': _slope(mins.to_numpy(), series.to_numpy())
                })
            if len(growth_phase) >= 2:
                growth_series = growth_phase[col].astype(float)
                out.update({
                    f'{col}_mean_growth': np.nanmean(growth_series), 
                    f'{col}_slope_growth': _slope(growth_mins.to_numpy(), growth_series.to_numpy()), 
                    f'{col}_range_growth': np.nanmax(growth_series) - np.nanmin(growth_series)
                })
            else:
                out.update({
                    f'{col}_mean_growth': np.nan, 
                    f'{col}_slope_growth': np.nan, 
                    f'{col}_range_growth': np.nan
                })
            if len(decay_phase) >= 2:
                decay_series = decay_phase[col].astype(float)
                out.update({
                    f'{col}_mean_decay': np.nanmean(decay_series), 
                    f'{col}_slope_decay': _slope(decay_mins.to_numpy(), decay_series.to_numpy()), 
                    f'{col}_range_decay': np.nanmax(decay_series) - np.nanmin(decay_series)
                })
            else:
                out.update({
                    f'{col}_mean_decay': np.nan, 
                    f'{col}_slope_decay': np.nan, 
                    f'{col}_range_decay': np.nan
                })

        rows.append(out)

    result_df = pd.DataFrame(rows).set_index('track_key')
    
    if len(result_df) == 0:
        print("No tracks produced valid features.")
        return result_df
    else:
        print(f"Extracted {len(result_df.columns)} features for {len(result_df)} tracks")
        print(f"Phase detection: both={phase_stats['both_phases']} ({phase_stats['both_phases']/len(result_df)*100:.1f}%), growth_only={phase_stats['only_growth']} ({phase_stats['only_growth']/len(result_df)*100:.1f}%), decay_only={phase_stats['only_decay']} ({phase_stats['only_decay']/len(result_df)*100:.1f}%), none={phase_stats['no_phases']} ({phase_stats['no_phases']/len(result_df)*100:.1f}%)")
        return result_df


if __name__ == '__main__':
    base = Path(__file__).resolve().parents[2] / 'data'
    tracks_path = base / 'stats_tracks.parquet'
    output_path = base / 'stats_features.parquet'

    print(f"Loading tracks from {tracks_path}")
    tracks = pd.read_parquet(tracks_path)

    print("Building features with adaptive phase detection...")
    feats = build_features(tracks)

    feats.to_parquet(output_path)
    print(f"Features saved to {output_path}")

    print("\nFirst few features:")
    print(feats.head())

    print("\nFeature summary:")
    print(f"Total features: {len(feats.columns)}")
    print(f"Tracks processed: {len(feats)}")
    print("\nSample statistics:")
    print(feats[['frames', 'lifetime_minutes_obs', 'transition_time_minutes',
                 'growth_frames', 'decay_frames']].describe())
