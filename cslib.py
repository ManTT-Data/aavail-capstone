#!/usr/bin/env python
"""
Compatibility facade matching IBM's `cslib.py` module interface by re-exporting
data ingestion and time-series feature engineering utilities.
"""

from data_ingestion import (
    DEFAULT_PROD_DIR,
    DEFAULT_TRAIN_DIR,
    convert_to_ts,
    fetch_combined_ts,
    fetch_data,
    fetch_ts,
)
from feature_engineering import PREVIOUS_WINDOWS, engineer_features

COLORS = ["darkorange", "royalblue", "slategrey"]

__all__ = [
    "COLORS",
    "DEFAULT_PROD_DIR",
    "DEFAULT_TRAIN_DIR",
    "PREVIOUS_WINDOWS",
    "convert_to_ts",
    "engineer_features",
    "fetch_combined_ts",
    "fetch_data",
    "fetch_ts",
]
