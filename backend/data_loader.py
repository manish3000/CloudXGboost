"""
data_loader.py — Loads and preprocesses the Google Cloud Cluster dataset
for the simPy simulation. Replicates the same pipeline used in cloudXGboost.ipynb.
"""

import os
import pandas as pd
import numpy as np

# Path to the raw dataset (relative to project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_CSV = os.path.join(BASE_DIR, "final_dataset.csv")
CACHE_FILE = os.path.join(BASE_DIR, "backend", "workload_cache.parquet")


# The 46 features expected by the trained XGBoost model
FEATURE_COLS = [
    "total_records", "failure_count",
    "instance_events_type_mean", "scheduling_class_mean",
    "collection_type_mean", "priority_mean",
    "collections_events_type_mean", "vertical_scaling_mean",
    "scheduler_mean", "start_time_mean", "end_time_mean",
    "assigned_memory_mean", "page_cache_memory_mean",
    "cycles_per_instruction_mean", "memory_accesses_per_instruction_mean",
    "sample_rate_mean", "failed_mean",
    "has_start_after_collection_ids_mean", "has_constraint_mean",
    "req_cpus_mean", "req_memory_mean", "logical_freq_mean",
    "avg_cpu_mean", "avg_memory_mean", "max_cpu_mean", "max_memory_mean",
    "rand_cpu_mean", "cpu_spike_mean", "memory_spike_mean",
    "cpu_mean_mean", "cpu_std_mean", "cpu_max_mean", "cpu_min_mean",
    "cpu_range_mean", "cpu_p90_mean", "cpu_p50_mean",
    "tail_cpu_mean_mean", "tail_cpu_std_mean",
    "tail_cpu_max_mean", "tail_cpu_min_mean",
    "tail_cpu_spike_mean", "tail_cpu_range_mean",
    "tail_cpu_p90_mean", "tail_cpu_p50_mean",
    "cpu_peak_ratio_mean", "event_encoded_mean",
]

TARGET_COL = "failure_rate"


def _build_timeseries(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Replicate the preprocessing from cloudXGboost.ipynb:
      1. Drop duplicates.
      2. Drop non-numeric / identifier columns.
      3. Add a datetime index from the 'time' column.
      4. Resample to hourly intervals using mean.
      5. Compute failure_rate target.
    """
    df = df_raw.copy()
    df.drop_duplicates(inplace=True)

    # Create a datetime index from the 'time' column (microsecond epoch)
    if "time" in df.columns:
        # Google Cloud traces: 'time' is in microseconds but may contain
        # sentinel/garbage values (e.g. int64.max).  Filter to a sensible
        # range before converting.
        MAX_REASONABLE_US = int(2e15)  # ~year 2033 in microseconds
        df = df[df["time"].between(0, MAX_REASONABLE_US)]
        df["datetime"] = pd.to_datetime(df["time"], unit="us", errors="coerce")
        df.dropna(subset=["datetime"], inplace=True)
        df.set_index("datetime", inplace=True)
    else:
        # fallback: use a synthetic hourly index
        df.index = pd.date_range("2019-05-01", periods=len(df), freq="h")

    # Keep only numeric columns for resampling
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Remove identifier / raw columns that aren't needed
    drop_cols = ["time", "collection_id", "alloc_collection_id", "cluster"]
    numeric_cols = [c for c in numeric_cols if c not in drop_cols]
    df = df[numeric_cols]

    # Resample hourly
    ts_df = df.resample("1h").mean().dropna()

    # Rename columns to the _mean convention expected by the model
    rename_map = {}
    for col in ts_df.columns:
        target_name = col + "_mean" if col + "_mean" in FEATURE_COLS else col
        rename_map[col] = target_name
    ts_df.rename(columns=rename_map, inplace=True)

    # Compute derived columns if missing
    if "total_records" not in ts_df.columns and "total_records" in FEATURE_COLS:
        ts_df["total_records"] = 1  # placeholder per-row value

    if "failure_count" not in ts_df.columns and "failure_count" in FEATURE_COLS:
        if "failed_mean" in ts_df.columns:
            ts_df["failure_count"] = ts_df["failed_mean"]
        else:
            ts_df["failure_count"] = 0.0

    # Compute failure_rate target
    if TARGET_COL not in ts_df.columns:
        if "failure_count" in ts_df.columns and "total_records" in ts_df.columns:
            denom = ts_df["total_records"].replace(0, 1)
            ts_df[TARGET_COL] = ts_df["failure_count"] / denom
        else:
            ts_df[TARGET_COL] = 0.0

    # Ensure all feature columns exist (fill missing with 0)
    for fc in FEATURE_COLS:
        if fc not in ts_df.columns:
            ts_df[fc] = 0.0

    ts_df = ts_df.reset_index()
    return ts_df


def get_workload_timeseries(force_rebuild: bool = False) -> pd.DataFrame:
    """Return the hourly workload DataFrame, using a cache when available."""
    if not force_rebuild and os.path.exists(CACHE_FILE):
        return pd.read_parquet(CACHE_FILE)

    if not os.path.exists(RAW_CSV):
        # Generate a small synthetic workload for demo/testing
        return _generate_synthetic_workload()

    df_raw = pd.read_csv(RAW_CSV)
    ts_df = _build_timeseries(df_raw)

    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    ts_df.to_parquet(CACHE_FILE, index=False)
    return ts_df


def _generate_synthetic_workload(hours: int = 168) -> pd.DataFrame:
    """Create a small synthetic workload dataset for testing (1 week)."""
    np.random.seed(42)
    rows = []
    for h in range(hours):
        row = {}
        # time-of-day pattern: higher CPU during "business hours"
        hour_of_day = h % 24
        base_cpu = 0.3 + 0.4 * np.sin(np.pi * hour_of_day / 12)
        base_cpu += np.random.normal(0, 0.05)
        base_cpu = np.clip(base_cpu, 0.05, 0.99)

        row["datetime"] = pd.Timestamp("2019-05-01") + pd.Timedelta(hours=h)
        for fc in FEATURE_COLS:
            if "cpu" in fc.lower():
                row[fc] = base_cpu + np.random.normal(0, 0.02)
            elif "memory" in fc.lower():
                row[fc] = base_cpu * 0.6 + np.random.normal(0, 0.03)
            elif "failure" in fc.lower() or "failed" in fc.lower():
                row[fc] = max(0, np.random.normal(0.05, 0.03))
            else:
                row[fc] = np.random.uniform(0, 1)

        # Inject occasional spikes
        if np.random.random() < 0.1:
            row["avg_cpu_mean"] = np.clip(base_cpu + 0.3, 0, 1)
            row["cpu_spike_mean"] = 1.0

        row[TARGET_COL] = max(0, np.random.normal(0.05, 0.04))
        rows.append(row)

    return pd.DataFrame(rows)
