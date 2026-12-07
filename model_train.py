#!/usr/bin/env python
"""
Command-line script for comparing candidate architectures and training
AAVAIL 30-day revenue forecasting models.
"""

import argparse
import os
import time

from data_ingestion import DEFAULT_TRAIN_DIR, fetch_ts
from model import MODEL_DIR, compare_models, model_train

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare candidate models and train AAVAIL forecasting models."
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_TRAIN_DIR,
        help="Path to training invoice directory (default: data/cs-train).",
    )
    parser.add_argument(
        "--model-dir",
        default=MODEL_DIR,
        help="Directory to store trained .joblib model artifacts.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run in isolated test mode (subsets data & countries, saves test-* artifacts).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run TimeSeriesSplit model architecture comparison prior to training.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Re-ingest raw JSON data before training.",
    )
    args = parser.parse_args()

    start_time = time.time()

    if args.compare:
        print("=== Running Candidate Model Comparison (TimeSeriesSplit CV) ===")
        ts_data = fetch_ts(args.data_dir, clean=args.clean)
        comp_df = compare_models(ts_data["all"])
        print(comp_df.to_string(index=False))
        os.makedirs(REPORTS_DIR, exist_ok=True)
        comp_csv = os.path.join(REPORTS_DIR, "model_comparison.csv")
        comp_df.to_csv(comp_csv, index=False)
        print(f"Saved model comparison table to {comp_csv}\n")

    mode_label = "TEST" if args.test else "PRODUCTION"
    print(f"=== Training AAVAIL Revenue Forecasting Models [{mode_label} MODE] ===")
    summary = model_train(
        data_dir=args.data_dir,
        test=args.test,
        model_dir=args.model_dir,
        clean=args.clean and not args.compare,
    )

    elapsed = time.time() - start_time
    print(f"\nCompleted training {len(summary)} model(s) in {elapsed:.2f}s:")
    for country, meta in summary.items():
        print(
            f"  - {country:16s} | Hold-out RMSE: {meta['rmse']:8d} | "
            f"Range: {meta['date_range'][0]} -> {meta['date_range'][1]} | "
            f"Artifact: {os.path.basename(meta['saved_model'])}"
        )


if __name__ == "__main__":
    main()
