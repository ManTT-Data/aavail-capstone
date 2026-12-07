#!/usr/bin/env python
"""
Post-production performance monitoring and drift detection module for AAVAIL.

Evaluates deployed models against operational production data (`data/cs-production`,
2019-08 through 2019-12), tracks actual vs. predicted 30-day revenue, detects
covariate drift via Kolmogorov-Smirnov statistics and z-score shift thresholds,
and generates visual monitoring diagnostics.
"""

import argparse
import json
import os
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import mean_absolute_error, mean_squared_error

from data_ingestion import DEFAULT_PROD_DIR, DEFAULT_TRAIN_DIR, fetch_ts
from feature_engineering import engineer_features
from model import MODEL_DIR, model_load

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def evaluate_production_performance(
    country: str = "all",
    prod_start_date: str = "2019-08-01",
    model_dir: str = MODEL_DIR,
) -> Dict[str, Any]:
    """
    Compare model 30-day revenue forecasts against realized ground-truth 30-day
    revenue across the `cs-production` window and compute feature drift metrics.
    """
    # Load training distribution for drift baseline
    train_ts = fetch_ts(DEFAULT_TRAIN_DIR)
    X_train_base, y_train_base, _ = engineer_features(train_ts[country], training=True)

    # Load combined historical + production features (trimming last 30 days so y_actual is complete)
    all_data, all_models = model_load(
        prefix="sl", training=False, model_dir=model_dir
    )
    if country not in all_models:
        raise ValueError(f"Model for country '{country}' not found.")

    model = all_models[country]
    X_full = all_data[country]["X"]
    y_full = all_data[country]["y"]
    dates_full = all_data[country]["dates"]

    # Exclude final 30 calendar days where 30-day forward ground truth is truncated
    valid_cutoff = len(dates_full) - 30
    X_eval = X_full.iloc[:valid_cutoff].reset_index(drop=True)
    y_eval = y_full[:valid_cutoff]
    dates_eval = dates_full[:valid_cutoff]

    prod_mask = dates_eval >= prod_start_date
    X_prod = X_eval.loc[prod_mask].reset_index(drop=True)
    y_prod_actual = y_eval[prod_mask]
    dates_prod = dates_eval[prod_mask]

    y_prod_pred = model.predict(X_prod)

    rmse = float(np.sqrt(mean_squared_error(y_prod_actual, y_prod_pred)))
    mae = float(mean_absolute_error(y_prod_actual, y_prod_pred))
    mape = float(
        np.mean(np.abs((y_prod_actual - y_prod_pred) / np.maximum(y_prod_actual, 1.0)))
        * 100.0
    )

    # Two-sample Kolmogorov-Smirnov covariate drift check across features
    drift_report = {}
    drifted_features = []
    for col in X_train_base.columns:
        ks_stat, p_val = ks_2samp(X_train_base[col].values, X_prod[col].values)
        is_drifted = bool(p_val < 0.01 and ks_stat > 0.25)
        if is_drifted:
            drifted_features.append(col)
        drift_report[col] = {
            "ks_statistic": round(float(ks_stat), 4),
            "p_value": round(float(p_val), 6),
            "drift_alert": is_drifted,
        }

    os.makedirs(REPORTS_DIR, exist_ok=True)
    pred_df = pd.DataFrame(
        {
            "date": dates_prod,
            "actual_30d_revenue": np.round(y_prod_actual, 2),
            "predicted_30d_revenue": np.round(y_prod_pred, 2),
            "residual": np.round(y_prod_actual - y_prod_pred, 2),
            "abs_pct_error": np.round(
                np.abs((y_prod_actual - y_prod_pred) / np.maximum(y_prod_actual, 1.0))
                * 100.0,
                2,
            ),
        }
    )
    csv_out = os.path.join(REPORTS_DIR, f"production_monitoring_{country}.csv")
    pred_df.to_csv(csv_out, index=False)

    # Plot Actual vs Predicted 30-day Revenue & Residuals over Production Window
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    dt_index = pd.to_datetime(dates_prod)

    ax1.plot(
        dt_index,
        y_prod_actual / 1000.0,
        label="Actual 30-Day Revenue",
        color="#1f77b4",
        linewidth=2.2,
    )
    ax1.plot(
        dt_index,
        y_prod_pred / 1000.0,
        label="Predicted 30-Day Revenue",
        color="#ff7f0e",
        linestyle="--",
        linewidth=2.2,
    )
    ax1.fill_between(
        dt_index,
        y_prod_actual / 1000.0,
        y_prod_pred / 1000.0,
        color="#ff7f0e",
        alpha=0.15,
    )
    ax1.set_title(
        f"AAVAIL Post-Production Monitoring ({country.upper()}) | "
        f"RMSE: £{rmse:,.0f} | MAE: £{mae:,.0f} | MAPE: {mape:.1f}%",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_ylabel("30-Day Revenue (£ Thousands)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    residuals_k = (y_prod_actual - y_prod_pred) / 1000.0
    threshold_k = (2.0 * np.std(y_train_base - model.predict(X_train_base))) / 1000.0
    ax2.plot(dt_index, residuals_k, color="#2ca02c", linewidth=1.8, label="Residual (Actual - Predicted)")
    ax2.axhline(0, color="black", linewidth=1.0)
    ax2.axhline(threshold_k, color="#d62728", linestyle=":", label="+2σ Alert Threshold")
    ax2.axhline(-threshold_k, color="#d62728", linestyle=":", label="-2σ Alert Threshold")
    ax2.set_ylabel("Residual (£ Thousands)")
    ax2.set_xlabel("Production Forecast Date (2019)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_out = os.path.join(REPORTS_DIR, "production_monitoring.png")
    fig.savefig(plot_out, dpi=150)
    plt.close(fig)

    summary = {
        "country": country,
        "evaluation_window": [str(dates_prod[0]), str(dates_prod[-1])],
        "n_days_evaluated": int(len(dates_prod)),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "mape_percent": round(mape, 2),
        "drifted_features": drifted_features,
        "retrain_recommended": bool(len(drifted_features) >= 3 or mape > 20.0),
        "feature_drift": drift_report,
        "csv_report": csv_out,
        "plot_report": plot_out,
    }
    json_out = os.path.join(REPORTS_DIR, "monitoring_summary.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run post-production performance & drift monitoring on cs-production."
    )
    parser.add_argument("--country", default="all", help="Country tag to monitor (default: all).")
    args = parser.parse_args()

    report = evaluate_production_performance(country=args.country)
    print(f"=== Post-Production Monitoring Report [{report['country']}] ===")
    print(f"Window           : {report['evaluation_window'][0]} -> {report['evaluation_window'][1]} ({report['n_days_evaluated']} days)")
    print(f"Production RMSE  : {report['rmse']:,.2f}")
    print(f"Production MAE   : {report['mae']:,.2f}")
    print(f"Production MAPE  : {report['mape_percent']:.2f}%")
    print(f"Drifted Features : {report['drifted_features'] or 'None'}")
    print(f"Retrain Advised  : {report['retrain_recommended']}")
    print(f"Saved Plot       : {report['plot_report']}")
