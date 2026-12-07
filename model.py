#!/usr/bin/env python
"""
Core modeling module for AAVAIL 30-day revenue forecasting.

Provides model comparison, training, serialization, loading, and inference
across overall ('all') and top-10 country markets, with strict isolation
between test (`test-*.joblib`, `*-test.log`) and production (`sl-*.joblib`,
monthly `*.log`) artifacts.
"""

import os
import re
import time
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_ingestion import (
    DEFAULT_PROD_DIR,
    DEFAULT_TRAIN_DIR,
    fetch_combined_ts,
    fetch_ts,
)
from feature_engineering import engineer_features
from logger import update_predict_log, update_train_log

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
COMBINED_CACHE_DIR = os.path.join(BASE_DIR, "data", "ts-combined")

MODEL_VERSION = 0.1
MODEL_VERSION_NOTE = "supervised learning model for time-series revenue forecasting"


def _format_runtime(start_time: float) -> str:
    elapsed = max(0.0, time.time() - start_time)
    minutes, seconds = divmod(elapsed, 60)
    hours, minutes = divmod(minutes, 60)
    return "%03d:%02d:%02d" % (int(hours), int(minutes), int(seconds))


def compare_models(df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """
    Evaluate multiple candidate regression architectures using expanding-window
    TimeSeriesSplit cross-validation to select the production model family.
    """
    X, y, _ = engineer_features(df, training=True)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    candidates = {
        "Ridge Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
                    ),
                ),
            ]
        ),
        "Extra Trees": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=100,
                        learning_rate=0.05,
                        max_depth=4,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    records = []
    for name, pipeline in candidates.items():
        rmses, maes, r2s = [], [], []
        for train_idx, val_idx in tscv.split(X):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]
            pipeline.fit(X_tr, y_tr)
            preds = pipeline.predict(X_val)
            rmses.append(float(np.sqrt(mean_squared_error(y_val, preds))))
            maes.append(float(mean_absolute_error(y_val, preds)))
            r2s.append(float(r2_score(y_val, preds)))

        records.append(
            {
                "model": name,
                "cv_rmse_mean": round(float(np.mean(rmses)), 2),
                "cv_rmse_std": round(float(np.std(rmses)), 2),
                "cv_mae_mean": round(float(np.mean(maes)), 2),
                "cv_r2_mean": round(float(np.mean(r2s)), 4),
            }
        )

    return pd.DataFrame(records).sort_values("cv_rmse_mean").reset_index(drop=True)


def _model_train(
    df: pd.DataFrame,
    tag: str,
    test: bool = False,
    model_dir: Optional[str] = None,
    log_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Train, evaluate, serialize, and log a supervised time-series model for a
    single country/market `tag`.
    """
    time_start = time.time()
    target_model_dir = model_dir or MODEL_DIR
    os.makedirs(target_model_dir, exist_ok=True)

    X, y, dates = engineer_features(df, training=True)

    if test:
        rng = np.random.RandomState(42)
        n_samples = max(20, int(np.round(0.3 * X.shape[0])))
        n_samples = min(n_samples, X.shape[0])
        subset_indices = np.sort(
            rng.choice(np.arange(X.shape[0]), n_samples, replace=False)
        )
        X = X.iloc[subset_indices].reset_index(drop=True)
        y = y[subset_indices]
        dates = dates[subset_indices]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, shuffle=True, random_state=42
    )

    if test:
        param_grid = {
            "rf__n_estimators": [15, 25],
            "rf__max_depth": [5, 10],
        }
        cv_folds = 3
    else:
        param_grid = {
            "rf__criterion": ["squared_error"],
            "rf__n_estimators": [50, 100, 150],
            "rf__max_depth": [6, 10, None],
        }
        cv_folds = 5

    pipe_rf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("rf", RandomForestRegressor(random_state=42)),
        ]
    )

    grid = GridSearchCV(
        pipe_rf,
        param_grid=param_grid,
        cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    y_pred = grid.predict(X_test)
    eval_rmse = round(float(np.sqrt(mean_squared_error(y_test, y_pred))))

    # Retrain on all available historical training rows before deployment
    grid.fit(X, y)

    version_token = re.sub(r"\.", "_", str(MODEL_VERSION))
    prefix = "test" if test else "sl"
    saved_model = os.path.join(
        target_model_dir, f"{prefix}-{tag}-{version_token}.joblib"
    )
    joblib.dump(grid, saved_model)

    runtime = _format_runtime(time_start)

    update_train_log(
        tag=tag,
        date_range=(str(dates[0]), str(dates[-1])),
        eval_test={"rmse": eval_rmse},
        runtime=runtime,
        model_version=MODEL_VERSION,
        model_version_note=MODEL_VERSION_NOTE,
        test=test,
        log_dir=log_dir,
    )

    return {
        "tag": tag,
        "saved_model": saved_model,
        "rmse": eval_rmse,
        "date_range": (str(dates[0]), str(dates[-1])),
        "runtime": runtime,
    }


def model_train(
    data_dir: Optional[str] = None,
    test: bool = False,
    model_dir: Optional[str] = None,
    log_dir: Optional[str] = None,
    clean: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Train forecasting models across all target countries in `data_dir`.
    When `test=True`, trains only `['all', 'united_kingdom']` and saves
    isolated `test-*` model files and test logs.
    """
    target_data_dir = data_dir or DEFAULT_TRAIN_DIR
    target_model_dir = model_dir or MODEL_DIR
    os.makedirs(target_model_dir, exist_ok=True)

    ts_data = fetch_ts(target_data_dir, clean=clean)

    results: Dict[str, Dict[str, Any]] = {}
    for country, df in ts_data.items():
        if test and country not in ["all", "united_kingdom"]:
            continue
        results[country] = _model_train(
            df,
            country,
            test=test,
            model_dir=target_model_dir,
            log_dir=log_dir,
        )

    return results


def _load_or_build_combined_ts(clean: bool = False) -> Dict[str, pd.DataFrame]:
    """
    Load cached combined (train + production) time-series tables for fast
    inference across both historical and operational dates.
    """
    if not clean and os.path.isdir(COMBINED_CACHE_DIR):
        cached = sorted(
            f
            for f in os.listdir(COMBINED_CACHE_DIR)
            if f.startswith("ts-") and f.endswith(".csv")
        )
        if cached:
            dfs: Dict[str, pd.DataFrame] = {}
            for fname in cached:
                key = re.sub(r"\.csv$", "", fname)[3:]
                df_c = pd.read_csv(os.path.join(COMBINED_CACHE_DIR, fname))
                df_c["date"] = pd.to_datetime(df_c["date"]).values.astype("datetime64[D]")
                dfs[key] = df_c
            return dfs

    dfs = fetch_combined_ts(DEFAULT_TRAIN_DIR, DEFAULT_PROD_DIR)
    os.makedirs(COMBINED_CACHE_DIR, exist_ok=True)
    for key, df_ts in dfs.items():
        out_path = os.path.join(COMBINED_CACHE_DIR, f"ts-{key}.csv")
        df_to_save = df_ts.copy()
        df_to_save["date"] = pd.to_datetime(df_to_save["date"]).dt.strftime("%Y-%m-%d")
        df_to_save.to_csv(out_path, index=False)
    return dfs


def model_load(
    prefix: str = "sl",
    data_dir: Optional[str] = None,
    training: bool = False,
    model_dir: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Load serialized `{prefix}-*.joblib` models alongside engineered feature
    tables ready for evaluation or prediction.
    """
    target_model_dir = model_dir or MODEL_DIR
    if not os.path.isdir(target_model_dir):
        raise FileNotFoundError(
            f"Model directory '{target_model_dir}' does not exist. Train models first."
        )

    model_files = sorted(
        f
        for f in os.listdir(target_model_dir)
        if f.startswith(f"{prefix}-") and f.endswith(".joblib")
    )
    if not model_files:
        raise FileNotFoundError(
            f"Models with prefix '{prefix}' cannot be found in '{target_model_dir}'. Did you train?"
        )

    all_models: Dict[str, Any] = {}
    for filename in model_files:
        parts = filename.split("-")
        if len(parts) >= 3:
            country_key = "-".join(parts[1:-1])
            all_models[country_key] = joblib.load(
                os.path.join(target_model_dir, filename)
            )

    if data_dir is not None:
        ts_data = fetch_ts(data_dir)
    elif not training and os.path.isdir(DEFAULT_PROD_DIR):
        ts_data = _load_or_build_combined_ts()
    else:
        ts_data = fetch_ts(DEFAULT_TRAIN_DIR)

    all_data: Dict[str, Dict[str, Any]] = {}
    for country, df in ts_data.items():
        X, y, dates = engineer_features(df, training=training)
        dates_arr = np.array([str(d) for d in dates], dtype=str)
        all_data[country] = {"X": X, "y": y, "dates": dates_arr}

    return all_data, all_models


def model_predict(
    country: str,
    year: Any,
    month: Any,
    day: Any,
    all_models: Optional[Dict[str, Any]] = None,
    all_data: Optional[Dict[str, Dict[str, Any]]] = None,
    test: bool = False,
    data_dir: Optional[str] = None,
    model_dir: Optional[str] = None,
    log_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate a 30-day forward revenue prediction for `country` starting on
    `year-month-day` and record the prediction in the appropriate log stream.
    """
    time_start = time.time()

    year_str = str(year).strip()
    month_str = str(month).strip()
    day_str = str(day).strip()

    for part_name, part_val in [("year", year_str), ("month", month_str), ("day", day_str)]:
        if not part_val or re.search(r"\D", part_val):
            raise ValueError(
                f"ERROR (model_predict) - invalid {part_name}: '{part_val}' (must contain digits only)"
            )

    country_norm = re.sub(r"\s+", "_", str(country).strip().lower())

    prefix = "test" if test else "sl"
    if all_models is None or all_data is None:
        loaded_data, loaded_models = model_load(
            prefix=prefix,
            data_dir=data_dir,
            training=False,
            model_dir=model_dir,
        )
        if all_models is None:
            all_models = loaded_models
        if all_data is None:
            all_data = loaded_data

    if country_norm not in all_models:
        raise ValueError(
            f"ERROR (model_predict) - model for country '{country_norm}' could not be found. "
            f"Available countries: {sorted(all_models.keys())}"
        )

    if country_norm not in all_data:
        raise ValueError(
            f"ERROR (model_predict) - feature data for country '{country_norm}' could not be found."
        )

    model = all_models[country_norm]
    data = all_data[country_norm]

    target_date = f"{int(year_str):04d}-{int(month_str):02d}-{int(day_str):02d}"
    if target_date not in data["dates"]:
        raise ValueError(
            f"ERROR (model_predict) - date {target_date} not in supported range "
            f"{data['dates'][0]} to {data['dates'][-1]}"
        )

    if data["dates"].shape[0] != data["X"].shape[0]:
        raise RuntimeError("ERROR (model_predict) - feature/date dimensions mismatch")

    date_indx = int(np.where(data["dates"] == target_date)[0][0])
    query = data["X"].iloc[[date_indx]]

    y_pred = model.predict(query)
    y_proba = None
    if hasattr(model, "predict_proba") and getattr(model, "probability", False):
        y_proba = model.predict_proba(query)

    runtime = _format_runtime(time_start)

    update_predict_log(
        country=country_norm,
        y_pred=y_pred,
        y_proba=y_proba,
        target_date=target_date,
        runtime=runtime,
        model_version=MODEL_VERSION,
        test=test,
        log_dir=log_dir,
    )

    return {
        "y_pred": y_pred,
        "y_proba": y_proba,
        "country": country_norm,
        "target_date": target_date,
        "model_version": MODEL_VERSION,
    }


if __name__ == "__main__":
    print("Training test models...")
    train_summary = model_train(DEFAULT_TRAIN_DIR, test=True)
    for k, info in train_summary.items():
        print(f"  Trained {k}: RMSE={info['rmse']} ({info['saved_model']})")

    print("Loading test models...")
    loaded_data, loaded_models = model_load(prefix="test", training=False)
    print("Loaded models:", ", ".join(sorted(loaded_models.keys())))

    sample_result = model_predict(
        "all", "2018", "01", "05",
        all_models=loaded_models,
        all_data=loaded_data,
        test=True,
    )
    print("Sample 30-day revenue prediction (2018-01-05, all):", sample_result["y_pred"])
