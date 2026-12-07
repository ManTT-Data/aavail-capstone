#!/usr/bin/env python
"""
Flask REST API for AAVAIL 30-day revenue forecasting.

Exposes endpoints for health checks (`/` & `/health`), model training (`/train`),
30-day revenue prediction (`/predict`), and log inspection (`/logs`, `/logs/<filename>`).
"""

import os
from typing import Any, Dict, Optional, Tuple

from flask import Flask, Response, jsonify, request

from data_ingestion import DEFAULT_TRAIN_DIR
from logger import LOG_DIR, list_logs, read_log
from model import MODEL_DIR, MODEL_VERSION, model_load, model_predict, model_train

app = Flask(__name__)

# Lazy in-memory cache for production models & feature matrices
_PROD_CACHE: Dict[str, Any] = {"data": None, "models": None}


def _get_prod_assets(force_reload: bool = False) -> Tuple[Optional[Dict], Optional[Dict]]:
    if force_reload or _PROD_CACHE["models"] is None or _PROD_CACHE["data"] is None:
        all_data, all_models = model_load(
            prefix="sl",
            training=False,
            model_dir=app.config.get("MODEL_DIR", MODEL_DIR),
        )
        _PROD_CACHE["data"] = all_data
        _PROD_CACHE["models"] = all_models
    return _PROD_CACHE["data"], _PROD_CACHE["models"]


def _parse_test_flag(payload: Dict[str, Any]) -> bool:
    if "test" in payload:
        val = payload["test"]
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in {"true", "1", "yes"}
    mode = str(payload.get("mode", "")).strip().lower()
    return mode == "test"


@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
def health() -> Tuple[Response, int]:
    """Health check and service metadata endpoint."""
    model_dir = app.config.get("MODEL_DIR", MODEL_DIR)
    available_models = []
    if os.path.isdir(model_dir):
        available_models = sorted(
            f.split("-")[1]
            for f in os.listdir(model_dir)
            if f.startswith("sl-") and f.endswith(".joblib") and len(f.split("-")) >= 3
        )
    return (
        jsonify(
            {
                "service": "AAVAIL Revenue Forecasting API",
                "status": "healthy",
                "model_version": MODEL_VERSION,
                "available_countries": available_models,
                "endpoints": {
                    "health": "GET /health",
                    "train": "POST /train",
                    "predict": "POST /predict (or GET /predict?country=all&year=2019&month=08&day=15)",
                    "logs_list": "GET /logs",
                    "log_detail": "GET /logs/<filename>",
                },
            }
        ),
        200,
    )


@app.route("/train", methods=["POST"])
def train_endpoint() -> Tuple[Response, int]:
    """Trigger model training in production or isolated test mode."""
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    test_flag = _parse_test_flag(payload)
    data_dir = payload.get("data_dir") or app.config.get("DATA_DIR", DEFAULT_TRAIN_DIR)
    model_dir = app.config.get("MODEL_DIR", MODEL_DIR)
    log_dir = app.config.get("LOG_DIR", LOG_DIR)

    try:
        results = model_train(
            data_dir=data_dir,
            test=test_flag,
            model_dir=model_dir,
            log_dir=log_dir,
        )
        if not test_flag:
            _get_prod_assets(force_reload=True)

        return (
            jsonify(
                {
                    "status": "success",
                    "mode": "test" if test_flag else "production",
                    "trained_countries": sorted(results.keys()),
                    "summary": {
                        k: {
                            "rmse": v["rmse"],
                            "date_range": v["date_range"],
                            "runtime": v["runtime"],
                        }
                        for k, v in results.items()
                    },
                }
            ),
            200,
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/predict", methods=["GET", "POST"])
def predict_endpoint() -> Tuple[Response, int]:
    """
    Forecast next 30-day revenue for a given `country` and target date
    (`year`, `month`, `day`, or ISO `date` = 'YYYY-MM-DD').
    """
    if request.method == "POST":
        payload = request.get_json(silent=True)
        if not payload or not isinstance(payload, dict):
            return jsonify({"error": "POST /predict requires a valid JSON payload."}), 400
    else:
        payload = request.args.to_dict()

    test_flag = _parse_test_flag(payload)

    # Support both flat payload and nested {"query": {...}} structure
    query_obj = payload.get("query") if isinstance(payload.get("query"), dict) else payload

    country = query_obj.get("country", "all")
    year = query_obj.get("year")
    month = query_obj.get("month")
    day = query_obj.get("day")

    if (year is None or month is None or day is None) and query_obj.get("date"):
        date_parts = str(query_obj["date"]).strip().split("-")
        if len(date_parts) == 3:
            year, month, day = date_parts

    if year is None or month is None or day is None:
        return (
            jsonify(
                {
                    "error": (
                        "Missing required date parameters. Provide 'year', 'month', and 'day' "
                        "(or 'date' in 'YYYY-MM-DD' format)."
                    )
                }
            ),
            400,
        )

    model_dir = app.config.get("MODEL_DIR", MODEL_DIR)
    log_dir = app.config.get("LOG_DIR", LOG_DIR)
    data_dir = app.config.get("DATA_DIR", None)

    try:
        all_data, all_models = None, None
        if not test_flag and data_dir is None and model_dir == MODEL_DIR:
            all_data, all_models = _get_prod_assets()

        result = model_predict(
            country=country,
            year=year,
            month=month,
            day=day,
            all_models=all_models,
            all_data=all_data,
            test=test_flag,
            data_dir=data_dir,
            model_dir=model_dir,
            log_dir=log_dir,
        )
        y_pred_list = [round(float(v), 2) for v in result["y_pred"].ravel()]
        return (
            jsonify(
                {
                    "country": result["country"],
                    "target_date": result["target_date"],
                    "y_pred": y_pred_list,
                    "predicted_30d_revenue": y_pred_list[0],
                    "y_proba": result["y_proba"],
                    "model_version": result["model_version"],
                    "mode": "test" if test_flag else "production",
                }
            ),
            200,
        )
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/logs", methods=["GET"])
def logs_list_endpoint() -> Tuple[Response, int]:
    """List all available training and prediction log files."""
    log_dir = app.config.get("LOG_DIR", LOG_DIR)
    files = list_logs(log_dir=log_dir)
    return jsonify({"logs": files, "count": len(files)}), 200


@app.route("/logs/<path:filename>", methods=["GET"])
def log_detail_endpoint(filename: str) -> Tuple[Response, int]:
    """Retrieve parsed records (or raw CSV via `?raw=true`) for a specific log file."""
    log_dir = app.config.get("LOG_DIR", LOG_DIR)
    try:
        df = read_log(filename, log_dir=log_dir)
        if str(request.args.get("raw", "")).lower() in {"true", "1", "csv"}:
            csv_content = df.to_csv(index=False)
            return Response(csv_content, status=200, mimetype="text/csv")

        df_clean = df.where(df.notna(), None)
        return (
            jsonify(
                {
                    "filename": filename,
                    "rows": int(df_clean.shape[0]),
                    "columns": df_clean.columns.tolist(),
                    "records": df_clean.to_dict(orient="records"),
                }
            ),
            200,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8080"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
