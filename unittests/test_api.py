#!/usr/bin/env python
"""
Unit tests for the Flask REST API (`app.py`) verifying `/health`, `/train`,
`/predict`, and `/logs` endpoints in an isolated test environment.
"""

import os
import tempfile
import unittest

from app import app
from data_ingestion import DEFAULT_TRAIN_DIR


class ApiTest(unittest.TestCase):
    """Test suite for Flask API endpoints."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.model_dir = os.path.join(cls.temp_dir.name, "models")
        cls.log_dir = os.path.join(cls.temp_dir.name, "logs")
        os.makedirs(cls.model_dir, exist_ok=True)
        os.makedirs(cls.log_dir, exist_ok=True)

        app.config["TESTING"] = True
        app.config["MODEL_DIR"] = cls.model_dir
        app.config["LOG_DIR"] = cls.log_dir
        app.config["DATA_DIR"] = DEFAULT_TRAIN_DIR
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp_dir.cleanup()

    def test_01_health_endpoint(self) -> None:
        """Verify GET /health returns HTTP 200 and expected JSON metadata."""
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["status"], "healthy")
        self.assertIn("endpoints", body)

    def test_02_train_endpoint(self) -> None:
        """Verify POST /train trains test models cleanly."""
        resp = self.client.post("/train", json={"mode": "test"})
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["status"], "success")
        self.assertEqual(body["mode"], "test")
        self.assertIn("all", body["trained_countries"])
        self.assertIn("united_kingdom", body["trained_countries"])

    def test_03_predict_endpoint_post_and_get(self) -> None:
        """Verify /predict supports flat JSON, nested query JSON, and GET params."""
        # Ensure test model exists
        if not os.listdir(self.model_dir):
            self.client.post("/train", json={"mode": "test"})

        # Flat POST payload
        resp_post = self.client.post(
            "/predict",
            json={
                "country": "all",
                "year": "2018",
                "month": "01",
                "day": "05",
                "mode": "test",
            },
        )
        self.assertEqual(resp_post.status_code, 200)
        data_post = resp_post.get_json()
        self.assertEqual(data_post["country"], "all")
        self.assertEqual(data_post["target_date"], "2018-01-05")
        self.assertGreater(data_post["y_pred"][0], 0.0)

        # Nested query POST payload
        resp_nested = self.client.post(
            "/predict",
            json={
                "query": {"country": "united_kingdom", "date": "2018-02-15"},
                "test": True,
            },
        )
        self.assertEqual(resp_nested.status_code, 200)
        self.assertGreater(resp_nested.get_json()["predicted_30d_revenue"], 0.0)

        # GET query parameters
        resp_get = self.client.get(
            "/predict?country=all&year=2018&month=03&day=10&mode=test"
        )
        self.assertEqual(resp_get.status_code, 200)
        self.assertGreater(resp_get.get_json()["y_pred"][0], 0.0)

    def test_04_predict_endpoint_validation_errors(self) -> None:
        """Verify malformed requests return HTTP 400."""
        # Missing date parameters
        resp_missing = self.client.post(
            "/predict", json={"country": "all", "mode": "test"}
        )
        self.assertEqual(resp_missing.status_code, 400)

        # Unsupported country
        resp_country = self.client.post(
            "/predict",
            json={
                "country": "wakanda",
                "year": "2018",
                "month": "01",
                "day": "05",
                "mode": "test",
            },
        )
        self.assertEqual(resp_country.status_code, 400)

        # Out-of-range date
        resp_date = self.client.post(
            "/predict",
            json={
                "country": "all",
                "year": "2030",
                "month": "01",
                "day": "05",
                "mode": "test",
            },
        )
        self.assertEqual(resp_date.status_code, 400)

    def test_05_logs_endpoints(self) -> None:
        """Verify GET /logs and GET /logs/<filename> return test logs safely."""
        if not os.listdir(self.log_dir):
            self.client.post("/train", json={"mode": "test"})

        resp_list = self.client.get("/logs")
        self.assertEqual(resp_list.status_code, 200)
        logs_body = resp_list.get_json()
        self.assertIn("train-test.log", logs_body["logs"])

        resp_detail = self.client.get("/logs/train-test.log")
        self.assertEqual(resp_detail.status_code, 200)
        detail_body = resp_detail.get_json()
        self.assertGreaterEqual(detail_body["rows"], 1)

        resp_raw = self.client.get("/logs/train-test.log?raw=true")
        self.assertEqual(resp_raw.status_code, 200)
        self.assertIn("unique_id", resp_raw.get_data(as_text=True))

        resp_not_found = self.client.get("/logs/missing-file.log")
        self.assertEqual(resp_not_found.status_code, 404)


if __name__ == "__main__":
    unittest.main()
