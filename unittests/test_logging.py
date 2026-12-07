#!/usr/bin/env python
"""
Unit tests for logging functionality and test/production log isolation.
"""

import os
import tempfile
import unittest
from datetime import date

import numpy as np
import pandas as pd

from logger import (
    PREDICT_HEADER,
    TRAIN_HEADER,
    list_logs,
    read_log,
    update_predict_log,
    update_train_log,
)


class LoggingTest(unittest.TestCase):
    """Test suite for `logger.py`."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_dir = self.temp_dir.name

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_01_update_train_log(self) -> None:
        """Ensure train-test.log is created with expected schema and values."""
        log_file = update_train_log(
            tag="united_kingdom",
            date_range=("2017-11-29", "2019-06-30"),
            eval_test={"rmse": 14500},
            runtime="000:00:04",
            model_version=0.1,
            model_version_note="unit test model",
            test=True,
            log_dir=self.log_dir,
        )
        self.assertTrue(os.path.exists(log_file))
        self.assertEqual(os.path.basename(log_file), "train-test.log")

        df = pd.read_csv(log_file)
        self.assertEqual(list(df.columns), TRAIN_HEADER)
        self.assertEqual(df.shape[0], 1)
        self.assertEqual(df.loc[0, "tag"], "united_kingdom")

    def test_02_update_predict_log(self) -> None:
        """Ensure predict-test.log records predictions cleanly."""
        log_file = update_predict_log(
            country="all",
            y_pred=np.array([183450.678]),
            y_proba=None,
            target_date="2019-08-15",
            runtime="000:00:01",
            model_version=0.1,
            test=True,
            log_dir=self.log_dir,
        )
        self.assertTrue(os.path.exists(log_file))
        self.assertEqual(os.path.basename(log_file), "predict-test.log")

        df = pd.read_csv(log_file)
        self.assertEqual(list(df.columns), PREDICT_HEADER)
        self.assertEqual(df.shape[0], 1)
        self.assertEqual(df.loc[0, "country"], "all")
        self.assertAlmostEqual(float(df.loc[0, "y_pred"]), 183450.68, places=2)

    def test_03_test_vs_production_isolation(self) -> None:
        """Ensure test=True writes never create or touch monthly production logs."""
        update_train_log(
            tag="all",
            date_range=("2018-01-01", "2019-05-31"),
            eval_test={"rmse": 12000},
            runtime="000:00:02",
            model_version=0.1,
            model_version_note="isolated test",
            test=True,
            log_dir=self.log_dir,
        )
        today = date.today()
        prod_train_log = os.path.join(
            self.log_dir, f"train-{today.year}-{today.month:02d}.log"
        )
        self.assertFalse(os.path.exists(prod_train_log))
        self.assertEqual(list_logs(self.log_dir), ["train-test.log"])

    def test_04_read_log_and_path_traversal_guard(self) -> None:
        """Ensure read_log returns DataFrame and blocks invalid traversal paths."""
        update_predict_log(
            country="eire",
            y_pred=[8250.5],
            y_proba=None,
            target_date="2019-09-01",
            runtime="000:00:00",
            model_version=0.1,
            test=True,
            log_dir=self.log_dir,
        )
        df = read_log("predict-test.log", log_dir=self.log_dir)
        self.assertEqual(len(df), 1)

        with self.assertRaises(ValueError):
            read_log("../app.py", log_dir=self.log_dir)

        with self.assertRaises(FileNotFoundError):
            read_log("nonexistent.log", log_dir=self.log_dir)


if __name__ == "__main__":
    unittest.main()
