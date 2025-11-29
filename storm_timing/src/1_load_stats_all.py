#!/usr/bin/env python3
"""Convert stats_all.nc (track x time) into a tidy per-track time series.

This module loads PyFLEXTRKR tracking statistics and filters to keep only
independent storm lifecycles (no splits at start, no merges at end).

Performance note: For datasets with millions of tracks, implement chunked
loading (ds.isel(tracks=slice(start, end))) to reduce memory footprint.
Current implementation loads full dataset (~1-2GB for 100k tracks).
"""

from __future__ import annotations

import functools
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import xarray as xr

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


EXCLUDE_VARS: set[str] = {
    # indices / coords
    "tracks",
    "times",
}


def _as_series(ds: xr.Dataset, var: str) -> pd.DataFrame:
    """Convert an xarray variable to a long-format DataFrame."""
    da = ds[var]
    if da.dims == ("tracks",):
        return pd.DataFrame({"tracks": np.arange(len(da)), var: da.values})
    elif da.dims == ("tracks", "times"):
        arr = da.values
        idx = np.indices(arr.shape).reshape(2, -1).T
        return pd.DataFrame({"tracks": idx[:, 0], "times": idx[:, 1], var: arr.ravel()})
    return pd.DataFrame()


def _filter_independent_tracks(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to keep only independent storm lifecycles."""
    if 'start_split_tracknumber' not in df.columns or 'end_merge_tracknumber' not in df.columns:
        logger.warning("Split/merge columns not found. Skipping track filtering.")
        return df

    track_info = df.groupby('track_key').first()[['start_split_tracknumber', 'end_merge_tracknumber']]
    total_tracks = len(track_info)
    has_split = track_info['start_split_tracknumber'].notna().sum()
    has_merge = track_info['end_merge_tracknumber'].notna().sum()
    has_both = (track_info['start_split_tracknumber'].notna() & track_info['end_merge_tracknumber'].notna()).sum()

    independent_mask = track_info['start_split_tracknumber'].isna() & track_info['end_merge_tracknumber'].isna()
    independent_keys = track_info[independent_mask].index
    filtered_df = df[df['track_key'].isin(independent_keys)].copy()

    kept_tracks = len(independent_keys)
    pct = lambda x: f"{x/total_tracks*100:.1f}%" if total_tracks else "0%"
    logger.info(f"Track filtering: {total_tracks} total, {has_split} split ({pct(has_split)}), {has_merge} merge ({pct(has_merge)}), {has_both} both ({pct(has_both)}), {kept_tracks} kept ({pct(kept_tracks)}), {total_tracks - kept_tracks} filtered ({pct(total_tracks - kept_tracks)})")

    return filtered_df


def load_stats_nc(path: Path, filter_tracks: bool = True) -> tuple[pd.DataFrame, Dict]:
    """Load and process PyFLEXTRKR tracking statistics.

    Returns:
        Tuple of (dataframe, metadata_dict with provenance info)
    """
    with xr.open_dataset(path) as ds:
        # Extract metadata for provenance
        metadata = {
            'source_file': str(path),
            'total_tracks': ds.sizes.get('tracks', 0),
            'total_times': ds.sizes.get('times', 0),
            'time_resolution_hours': float(ds.attrs.get('time_resolution_hour', 0.0833)),
            'has_base_time': 'base_time' in ds.data_vars,
        }
        total_tracks = ds.sizes.get('tracks', 0)
        logger.info(f"Loading {path.name}: {total_tracks} total tracks")

        vars_to_use = [v for v in ds.data_vars if v not in EXCLUDE_VARS]
        frames = [_as_series(ds, v) for v in vars_to_use]
        wide = functools.reduce(lambda left, right: pd.merge(left, right, on=[c for c in ("tracks", "times") if c in left.columns and c in right.columns], how="outer"), frames)

        if "base_time" in vars_to_use and ds["base_time"].dims == ("tracks", "times"):
            wide["timestamp"] = pd.to_datetime(ds["base_time"].values.reshape(-1), unit="s", utc=True)
        else:
            trh = float(ds.attrs.get("time_resolution_hour", 0.0833))
            rel_min = wide.get("times", 0) * (trh * 60.0)
            wide["timestamp"] = pd.Timestamp("1970-01-01", tz="UTC") + pd.to_timedelta(rel_min, unit="m")

    wide.replace({-9999: np.nan, -9999.0: np.nan}, inplace=True)
    if "tracks" in wide and "times" in wide:
        wide = wide.sort_values(["tracks", "times"]).reset_index(drop=True)
    wide.dropna(how="all", subset=[c for c in wide.columns if c not in {"tracks", "times", "timestamp"}], inplace=True)
    wide["track_key"] = wide["tracks"].astype(int).astype(str)

    metadata['rows_before_filter'] = len(wide)

    if filter_tracks:
        wide = _filter_independent_tracks(wide)
        metadata['rows_after_filter'] = len(wide)
        metadata['unique_tracks_final'] = wide['track_key'].nunique()

    return wide, metadata


def run(in_path: Path, out_path: Path) -> None:
    """Load, process, and save data with metadata."""
    df, metadata = load_stats_nc(in_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.info(f"Saved to {out_path}")

    # Save metadata JSON for provenance
    meta_path = out_path.with_suffix('.meta.json')
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info(f"Metadata saved to {meta_path}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[2]
    run(base / "data" / "stats_all.nc", base / "data" / "stats_tracks.parquet")
