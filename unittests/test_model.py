#!/usr/bin/env python
"""
Unit tests for data ingestion, feature engineering, and model lifecycle
(train, load, predict) with strict test/production artifact isolation.
"""

import json
import os
import tempfile
import unittest

import numpy as np

from data_ingestion import DEFAULT_TRAIN_DIR, convert_to_ts, fetch_data
from feature_engineering import engineer_features
from model import model_load, model_predict, model_train


class ModelTest(unittest.TestCase):
    """Test suite for `data_ingestion.py`, `feature_engineering.py`, and `model.py`."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.model_dir = os.path.join(cls.temp_dir.name, "models")
        cls.log_dir = os.path.join(cls.temp_dir.name, "logs")
        os.makedirs(cls.model_dir, exist_ok=True)
        os.makedirs(cls.log_dir, exist_ok=True)

        # Train isolated test models once for model test suite
        cls.train_results = model_train(
            data_dir=DEFAULT_TRAIN_DIR,
            test=True,
            model_dir=cls.model_dir,
            log_dir=cls.log_dir,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp_dir.cleanup()

    def test_01_ingestion_schema_reconciliation(self) -> None:
        """Ensure inconsistent JSON column names and alphanumeric invoice IDs are cleaned."""
        with tempfile.TemporaryDirectory() as sample_dir:
            records = [
                {
                    "country": "United Kingdom",
                    "customer_id": 13085,
                    "day": 1,
                    "invoice": "A536365",
                    "month": 12,
                    "total_price": 25.5,
                    "StreamID": "85123A",
                    "TimesViewed": 6,
                    "year": 2018,
                },
                {
                    "country": "United Kingdom",
                    "customer_id": 13086,
                    "day": 2,
                    "invoice": "C536366",
                    "month": 12,
                    "total_price": 40.0,
                    "StreamID": "85124B",
                    "TimesViewed": 10,
                    "year": 2018,
                },
            ]
            with open(os.path.join(sample_dir, "invoices-sample.json"), "w", encoding="utf-8") as f:
                json.dump(records, f)

            df = fetch_data(sample_dir)
            self.assertEqual(df.shape[0], 2)
            self.assertIn("stream_id", df.columns)
            self.assertIn("times_viewed", df.columns)
            self.assertIn("price", df.columns)
            self.assertEqual(df.loc[0, "invoice"], "536365")

            ts_df = convert_to_ts(df)
            self.assertEqual(ts_df.shape[0], 2)
            self.assertAlmostEqual(float(ts_df["revenue"].sum()), 65.5, places=2)

    def test_02_feature_engineering_shapes(self) -> None:
        """Verify feature matrix engineering and 30-day training horizon trimming."""
        import pandas as pd

        dates = pd.date_range("2018-01-01", periods=120, freq="D")
        df_ts = pd.DataFrame(
            {
                "date": dates,
                "purchases": np.full(120, 10),
                "unique_invoices": np.full(120, 5),
                "unique_streams": np.full(120, 8),
                "total_views": np.full(120, 50),
                "year_month": dates.strftime("%Y-%m"),
                "revenue": np.full(120, 100.0),
            }
        )
        X_train, y_train, d_train = engineer_features(df_ts, training=True)
        X_infer, y_infer, d_infer = engineer_features(df_ts, training=False)

        self.assertEqual(X_infer.shape[0] - X_train.shape[0], 30)
        self.assertEqual(len(y_train), len(d_train))
        self.assertIn("previous_7", X_train.columns)
        self.assertIn("previous_28", X_train.columns)
        self.assertIn("previous_year", X_train.columns)
        self.assertAlmostEqual(float(y_train[0]), 3000.0, places=2)

    def test_03_model_train_creates_isolated_artifacts(self) -> None:
        """Ensure test=True produces only test-*.joblib artifacts and no sl-*.joblib files."""
        files = os.listdir(self.model_dir)
        self.assertTrue(any(f.startswith("test-all-") for f in files))
        self.assertTrue(any(f.startswith("test-united_kingdom-") for f in files))
        self.assertFalse(any(f.startswith("sl-") for f in files))

    def test_04_model_load(self) -> None:
        """Ensure trained test models and feature matrices deserialize properly."""
        all_data, all_models = model_load(
            prefix="test",
            data_dir=DEFAULT_TRAIN_DIR,
            training=False,
            model_dir=self.model_dir,
        )
        self.assertIn("all", all_models)
        self.assertIn("united_kingdom", all_models)
        self.assertIn("all", all_data)
        self.assertGreater(all_data["all"]["X"].shape[0], 100)

    def test_05_model_predict_valid_and_invalid_inputs(self) -> None:
        """Ensure model_predict outputs positive revenue forecast and validates inputs."""
        all_data, all_models = model_load(
            prefix="test",
            data_dir=DEFAULT_TRAIN_DIR,
            training=False,
            model_dir=self.model_dir,
        )
        result = model_predict(
            country="all",
            year="2018",
            month="01",
            day="05",
            all_models=all_models,
            all_data=all_data,
            test=True,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
        )
        self.assertIn("y_pred", result)
        self.assertGreater(float(result["y_pred"][0]), 0.0)

        # Invalid country
        with self.assertRaises(ValueError):
            model_predict(
                country="atlantis",
                year="2018",
                month="01",
                day="05",
                all_models=all_models,
                all_data=all_data,
                test=True,
                log_dir=self.log_dir,
            )

        # Non-numeric date component
        with self.assertRaises(ValueError):
            model_predict(
                country="all",
                year="2018a",
                month="01",
                day="05",
                all_models=all_models,
                all_data=all_data,
                test=True,
                log_dir=self.log_dir,
            )

        # Out-of-range date
        with self.assertRaises(ValueError):
            model_predict(
                country="all",
                year="2025",
                month="01",
                day="01",
                all_models=all_models,
                all_data=all_data,
                test=True,
                log_dir=self.log_dir,
            )


if __name__ == "__main__":
    unittest.main()
