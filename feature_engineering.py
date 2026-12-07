#!/usr/bin/env python
"""
Time-series feature engineering module for AAVAIL 30-day revenue forecasting.

Transforms daily aggregated time-series tables into supervised learning
feature matrices (`X`), 30-day forward revenue targets (`y`), and corresponding
reference `dates`.
"""

from collections import defaultdict
from typing import Tuple

import numpy as np
import pandas as pd

PREVIOUS_WINDOWS = (7, 14, 28, 70)


def engineer_features(
    df: pd.DataFrame,
    training: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    For each date in `df`, engineer lagged revenue and engagement features
    to forecast the summed revenue over the next 30 days `[date, date + 30d)`.

    Parameters
    ----------
    df : pd.DataFrame
        Daily time-series DataFrame returned by `convert_to_ts` or `fetch_ts`.
    training : bool, default=True
        When True, removes the trailing 30 days whose 30-day forward target
        window extends beyond the end of `df`. When False, keeps all active
        rows so inference can run up to the latest available date.

    Returns
    -------
    X : pd.DataFrame
        Engineered numeric feature matrix.
    y : np.ndarray
        1D array of 30-day forward revenue targets.
    dates : np.ndarray
        1D array of ISO date strings ('YYYY-MM-DD') aligned with `X` and `y`.
    """
    if df is None or df.empty:
        raise ValueError("Input time-series DataFrame `df` cannot be empty.")

    required_cols = {"date", "revenue", "unique_invoices", "total_views"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in time-series DataFrame: {missing}")

    df_sorted = df.copy()
    df_sorted["date"] = pd.to_datetime(df_sorted["date"])
    df_sorted = df_sorted.sort_values("date").reset_index(drop=True)

    dates_dt = df_sorted["date"].values.astype("datetime64[D]")
    revenues = df_sorted["revenue"].values.astype(float)
    invoices = df_sorted["unique_invoices"].values.astype(float)
    views = df_sorted["total_views"].values.astype(float)
    has_streams = "unique_streams" in df_sorted.columns
    streams = (
        df_sorted["unique_streams"].values.astype(float)
        if has_streams
        else np.zeros_like(revenues)
    )

    # Map every calendar day to an array index via searchsorted on sorted dates
    eng_features = defaultdict(list)
    y = np.zeros(dates_dt.size, dtype=float)

    for idx, current in enumerate(dates_dt):
        # Lagged cumulative revenue windows: [current - num, current)
        for num in PREVIOUS_WINDOWS:
            prev = current - np.timedelta64(num, "D")
            left = np.searchsorted(dates_dt, prev, side="left")
            right = np.searchsorted(dates_dt, current, side="left")
            eng_features[f"previous_{num}"].append(float(revenues[left:right].sum()))

        # Forward 30-day target revenue: [current, current + 30)
        plus_30 = current + np.timedelta64(30, "D")
        t_left = np.searchsorted(dates_dt, current, side="left")
        t_right = np.searchsorted(dates_dt, plus_30, side="left")
        y[idx] = float(revenues[t_left:t_right].sum())

        # Year-over-year seasonality: [current - 365, current + 30 - 365)
        yoy_start = current - np.timedelta64(365, "D")
        yoy_stop = plus_30 - np.timedelta64(365, "D")
        y_left = np.searchsorted(dates_dt, yoy_start, side="left")
        y_right = np.searchsorted(dates_dt, yoy_stop, side="left")
        eng_features["previous_year"].append(float(revenues[y_left:y_right].sum()))

        # Rolling 30-day customer engagement signals: [current - 30, current)
        minus_30 = current - np.timedelta64(30, "D")
        r_left = np.searchsorted(dates_dt, minus_30, side="left")
        r_right = np.searchsorted(dates_dt, current, side="left")
        if r_right > r_left:
            eng_features["recent_invoices"].append(float(invoices[r_left:r_right].mean()))
            eng_features["recent_views"].append(float(views[r_left:r_right].mean()))
            if has_streams:
                eng_features["recent_streams"].append(float(streams[r_left:r_right].mean()))
        else:
            eng_features["recent_invoices"].append(0.0)
            eng_features["recent_views"].append(0.0)
            if has_streams:
                eng_features["recent_streams"].append(0.0)

    X = pd.DataFrame(eng_features).fillna(0.0)

    # Filter out initial warm-up rows where all historical features are zero
    active_mask = (X.sum(axis=1) > 0).values
    X = X.loc[active_mask].reset_index(drop=True)
    y = y[active_mask]
    dates_filtered = dates_dt[active_mask]

    if training and X.shape[0] > 30:
        X = X.iloc[:-30].reset_index(drop=True)
        y = y[:-30]
        dates_filtered = dates_filtered[:-30]

    dates_str = np.array([str(d) for d in dates_filtered], dtype=str)
    return X, y, dates_str
