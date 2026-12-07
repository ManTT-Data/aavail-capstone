#!/usr/bin/env python
"""
Structured CSV logging module for AAVAIL model training and prediction events.

Strictly isolates unit-test log streams (`train-test.log`, `predict-test.log`)
from monthly production log files (`train-YYYY-MM.log`, `predict-YYYY-MM.log`).
"""

import csv
import os
import time
import uuid
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")

TRAIN_HEADER = [
    "unique_id",
    "timestamp",
    "tag",
    "date_range",
    "eval_test",
    "model_version",
    "model_version_note",
    "runtime",
]

PREDICT_HEADER = [
    "unique_id",
    "timestamp",
    "country",
    "y_pred",
    "y_proba",
    "target_date",
    "model_version",
    "runtime",
]


def _resolve_log_dir(log_dir: Optional[str] = None) -> str:
    target_dir = log_dir or LOG_DIR
    os.makedirs(target_dir, exist_ok=True)
    return target_dir


def get_train_log_path(test: bool = False, log_dir: Optional[str] = None) -> str:
    """Return path to the active training log file (isolated by `test` flag)."""
    target_dir = _resolve_log_dir(log_dir)
    if test:
        return os.path.join(target_dir, "train-test.log")
    today = date.today()
    return os.path.join(target_dir, f"train-{today.year}-{today.month:02d}.log")


def get_predict_log_path(test: bool = False, log_dir: Optional[str] = None) -> str:
    """Return path to the active prediction log file (isolated by `test` flag)."""
    target_dir = _resolve_log_dir(log_dir)
    if test:
        return os.path.join(target_dir, "predict-test.log")
    today = date.today()
    return os.path.join(target_dir, f"predict-{today.year}-{today.month:02d}.log")


def _format_scalar_or_array(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return round(float(value.ravel()[0]), 2)
        return [round(float(v), 2) for v in value.ravel()]
    if isinstance(value, (list, tuple)):
        if len(value) == 1 and isinstance(value[0], (int, float, np.floating)):
            return round(float(value[0]), 2)
        return list(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 2)
    return value


def update_train_log(
    tag: str,
    date_range: Tuple[str, str],
    eval_test: Dict[str, Any],
    runtime: str,
    model_version: Any,
    model_version_note: str,
    test: bool = False,
    log_dir: Optional[str] = None,
) -> str:
    """
    Append a training event record to the appropriate train log file.
    Returns the path to the written log file.
    """
    logfile = get_train_log_path(test=test, log_dir=log_dir)
    write_header = not os.path.exists(logfile)

    row = [
        str(uuid.uuid4()),
        time.time(),
        tag,
        f"{date_range[0]}:{date_range[1]}",
        eval_test,
        model_version,
        model_version_note,
        runtime,
    ]

    with open(logfile, mode="a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(TRAIN_HEADER)
        writer.writerow(row)

    return logfile


def update_predict_log(
    country: str,
    y_pred: Any,
    y_proba: Any,
    target_date: str,
    runtime: str,
    model_version: Any,
    test: bool = False,
    log_dir: Optional[str] = None,
) -> str:
    """
    Append a prediction event record to the appropriate predict log file.
    Returns the path to the written log file.
    """
    logfile = get_predict_log_path(test=test, log_dir=log_dir)
    write_header = not os.path.exists(logfile)

    row = [
        str(uuid.uuid4()),
        time.time(),
        country,
        _format_scalar_or_array(y_pred),
        _format_scalar_or_array(y_proba),
        target_date,
        model_version,
        runtime,
    ]

    with open(logfile, mode="a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(PREDICT_HEADER)
        writer.writerow(row)

    return logfile


def list_logs(log_dir: Optional[str] = None) -> List[str]:
    """List available `.log` files in the log directory."""
    target_dir = _resolve_log_dir(log_dir)
    return sorted(f for f in os.listdir(target_dir) if f.endswith(".log"))


def read_log(filename: str, log_dir: Optional[str] = None) -> pd.DataFrame:
    """
    Safely read a `.log` CSV file from `log_dir` into a pandas DataFrame.
    Prevents directory traversal outside `log_dir`.
    """
    target_dir = os.path.abspath(_resolve_log_dir(log_dir))
    safe_name = os.path.basename(filename)
    if safe_name != filename or not safe_name.endswith(".log"):
        raise ValueError(f"Invalid log filename: {filename}")

    full_path = os.path.abspath(os.path.join(target_dir, safe_name))
    if not full_path.startswith(target_dir):
        raise ValueError("Access outside log directory is prohibited.")
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Log file not found: {safe_name}")

    return pd.read_csv(full_path)
