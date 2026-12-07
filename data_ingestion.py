#!/usr/bin/env python
"""
Data ingestion module for the AAVAIL Revenue Forecasting Capstone Project.

Loads raw monthly JSON invoice files from multiple data sources, reconciles
inconsistent schema definitions, cleans invoice identifiers, and aggregates
transaction records into contiguous daily time-series tables per country.
"""

import argparse
import os
import re
import shutil
import time
from typing import Dict, Optional

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TRAIN_DIR = os.path.join(BASE_DIR, "data", "cs-train")
DEFAULT_PROD_DIR = os.path.join(BASE_DIR, "data", "cs-production")

EXPECTED_COLUMNS = [
    "country",
    "customer_id",
    "day",
    "invoice",
    "month",
    "price",
    "stream_id",
    "times_viewed",
    "year",
]

COLUMN_RENAMES = {
    "StreamID": "stream_id",
    "TimesViewed": "times_viewed",
    "total_price": "price",
}


def fetch_data(data_dir: str) -> pd.DataFrame:
    """
    Load all JSON-formatted monthly invoice files from `data_dir` into a single
    cleaned and chronologically sorted pandas DataFrame.
    """
    if not data_dir or not os.path.isdir(data_dir):
        raise ValueError(f"Specified data directory does not exist: {data_dir}")

    json_files = sorted(
        os.path.join(data_dir, fname)
        for fname in os.listdir(data_dir)
        if fname.lower().endswith(".json")
    )
    if not json_files:
        raise ValueError(f"Specified data directory contains no JSON files: {data_dir}")

    monthly_frames = []
    for file_path in json_files:
        df_month = pd.read_json(file_path)
        df_month = df_month.rename(columns=COLUMN_RENAMES)

        cols = sorted(df_month.columns.tolist())
        if cols != EXPECTED_COLUMNS:
            raise ValueError(
                f"Column mismatch in {os.path.basename(file_path)}: "
                f"got {cols}, expected {EXPECTED_COLUMNS}"
            )
        monthly_frames.append(df_month[EXPECTED_COLUMNS])

    df = pd.concat(monthly_frames, ignore_index=True)

    df["invoice_date"] = pd.to_datetime(
        dict(year=df["year"], month=df["month"], day=df["day"])
    ).values.astype("datetime64[D]")

    df["invoice"] = (
        df["invoice"].astype(str).str.replace(r"\D+", "", regex=True)
    )

    df = df.sort_values(by="invoice_date", kind="mergesort").reset_index(drop=True)
    return df


def convert_to_ts(df_orig: pd.DataFrame, country: Optional[str] = None) -> pd.DataFrame:
    """
    Aggregate raw transaction records into a contiguous daily time-series
    DataFrame, optionally filtered to a single `country`.
    """
    if df_orig is None or df_orig.empty:
        raise ValueError("Input DataFrame `df_orig` cannot be empty.")

    if country is not None:
        unique_countries = set(df_orig["country"].unique())
        if country not in unique_countries:
            raise ValueError(f"Country '{country}' not found in dataset.")
        df = df_orig[df_orig["country"] == country].copy()
    else:
        df = df_orig.copy()

    # Span from the first day of the dataset to the last observed invoice date (inclusive)
    min_date = pd.Timestamp(df_orig["invoice_date"].min()).normalize()
    max_date = pd.Timestamp(df_orig["invoice_date"].max()).normalize()
    full_date_index = pd.date_range(start=min_date, end=max_date, freq="D")

    df["day_key"] = pd.to_datetime(df["invoice_date"]).dt.normalize()
    grouped = df.groupby("day_key")

    daily = pd.DataFrame(index=full_date_index)
    daily["purchases"] = grouped.size()
    daily["unique_invoices"] = grouped["invoice"].nunique()
    daily["unique_streams"] = grouped["stream_id"].nunique()
    daily["total_views"] = grouped["times_viewed"].sum()
    daily["revenue"] = grouped["price"].sum()

    daily = daily.fillna(0)
    daily["purchases"] = daily["purchases"].astype(int)
    daily["unique_invoices"] = daily["unique_invoices"].astype(int)
    daily["unique_streams"] = daily["unique_streams"].astype(int)
    daily["total_views"] = daily["total_views"].astype(int)
    daily["revenue"] = daily["revenue"].astype(float)

    df_time = pd.DataFrame(
        {
            "date": daily.index.values.astype("datetime64[D]"),
            "purchases": daily["purchases"].values,
            "unique_invoices": daily["unique_invoices"].values,
            "unique_streams": daily["unique_streams"].values,
            "total_views": daily["total_views"].values,
            "year_month": daily.index.strftime("%Y-%m").values,
            "revenue": daily["revenue"].values,
        }
    )
    return df_time


def fetch_ts(
    data_dir: Optional[str] = None,
    clean: bool = False,
    top_n: int = 10,
) -> Dict[str, pd.DataFrame]:
    """
    Load daily time-series DataFrames for 'all' and the top `top_n` countries
    by total revenue. Caches processed CSV files under `<data_dir>/ts-data`
    unless `clean=True` is passed.
    """
    if data_dir is None:
        data_dir = DEFAULT_TRAIN_DIR

    if not os.path.isdir(data_dir):
        raise ValueError(f"Specified data directory does not exist: {data_dir}")

    ts_data_dir = os.path.join(data_dir, "ts-data")

    if clean and os.path.exists(ts_data_dir):
        shutil.rmtree(ts_data_dir)

    os.makedirs(ts_data_dir, exist_ok=True)

    cached_files = sorted(
        f for f in os.listdir(ts_data_dir) if f.startswith("ts-") and f.endswith(".csv")
    )
    if cached_files:
        dfs: Dict[str, pd.DataFrame] = {}
        for csv_file in cached_files:
            key = re.sub(r"\.csv$", "", csv_file)[3:]
            df_cached = pd.read_csv(os.path.join(ts_data_dir, csv_file))
            df_cached["date"] = pd.to_datetime(df_cached["date"]).values.astype(
                "datetime64[D]"
            )
            dfs[key] = df_cached
        return dfs

    df = fetch_data(data_dir)

    revenue_by_country = (
        df.groupby("country")["price"].sum().sort_values(ascending=False)
    )
    top_countries = revenue_by_country.head(top_n).index.tolist()

    dfs = {"all": convert_to_ts(df)}
    for country in top_countries:
        country_id = re.sub(r"\s+", "_", country.strip().lower())
        dfs[country_id] = convert_to_ts(df, country=country)

    for key, df_ts in dfs.items():
        out_path = os.path.join(ts_data_dir, f"ts-{key}.csv")
        df_to_save = df_ts.copy()
        df_to_save["date"] = pd.to_datetime(df_to_save["date"]).dt.strftime("%Y-%m-%d")
        df_to_save.to_csv(out_path, index=False)

    return dfs


def fetch_combined_ts(
    train_dir: Optional[str] = None,
    prod_dir: Optional[str] = None,
    top_n: int = 10,
) -> Dict[str, pd.DataFrame]:
    """
    Combine training (`cs-train`) and production (`cs-production`) JSON records
    into unified contiguous daily time-series DataFrames for seamless inference
    and post-production monitoring across 2017-11 through 2019-12.
    """
    train_dir = train_dir or DEFAULT_TRAIN_DIR
    prod_dir = prod_dir or DEFAULT_PROD_DIR

    df_train = fetch_data(train_dir)
    if prod_dir and os.path.isdir(prod_dir):
        prod_jsons = [f for f in os.listdir(prod_dir) if f.lower().endswith(".json")]
        if prod_jsons:
            df_prod = fetch_data(prod_dir)
            df_all = (
                pd.concat([df_train, df_prod], ignore_index=True)
                .sort_values(by="invoice_date", kind="mergesort")
                .reset_index(drop=True)
            )
        else:
            df_all = df_train
    else:
        df_all = df_train

    # Top countries ranked on training data so model tags stay consistent
    top_countries = (
        df_train.groupby("country")["price"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )

    dfs = {"all": convert_to_ts(df_all)}
    for country in top_countries:
        country_id = re.sub(r"\s+", "_", country.strip().lower())
        dfs[country_id] = convert_to_ts(df_all, country=country)

    return dfs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest AAVAIL JSON invoice data.")
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_TRAIN_DIR,
        help="Directory containing monthly JSON invoice files.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Force regeneration of cached ts-data CSV files.",
    )
    args = parser.parse_args()

    start_ts = time.time()
    ts_dict = fetch_ts(args.data_dir, clean=args.clean)
    elapsed = time.time() - start_ts
    print(f"Ingested {len(ts_dict)} time-series tables in {elapsed:.2f}s:")
    for country_key, country_df in ts_dict.items():
        print(f"  - {country_key:16s}: shape={country_df.shape}")
