from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stock_predictor.data import FetchConfig, fetch_price_data
from stock_predictor.features import FeatureConfig, build_features_and_target, build_features_only
from stock_predictor.models import (
	TrainConfig,
	build_model_pipeline,
	evaluate_metrics,
	fit_evaluate_and_forecast,
	save_artifacts,
	time_series_cv_scores,
	train_test_split_time_order,
)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Stock next-day close prediction using Linear/Polynomial Regression",
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	parser.add_argument("--ticker", type=str, required=True, help="Ticker symbol, e.g., AAPL")
	parser.add_argument("--period", type=str, default="5y", help="Yahoo period, e.g., 5y")
	parser.add_argument("--start", type=str, default=None, help="Start date YYYY-MM-DD")
	parser.add_argument("--end", type=str, default=None, help="End date YYYY-MM-DD")
	parser.add_argument("--model", type=str, default="linear", choices=["linear", "polynomial"], help="Model type")
	parser.add_argument("--degree", type=int, default=2, help="Degree for polynomial features")
	parser.add_argument("--test_size_days", type=int, default=60, help="Days for test set")
	parser.add_argument("--cv_splits", type=int, default=5, help="Number of CV splits")
	parser.add_argument("--plot", action="store_true", help="Show matplotlib plot")
	parser.add_argument("--output_dir", type=str, default="/workspace/artifacts", help="Directory to save artifacts")
	parser.add_argument("--force_refresh", action="store_true", help="Force refresh Yahoo data cache")
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	fetch_cfg = FetchConfig(
		ticker=args.ticker,
		period=args.period,
		start=args.start,
		end=args.end,
		interval="1d",
		auto_adjust=True,
		force_refresh=args.force_refresh,
	)
	df = fetch_price_data(fetch_cfg)

	feat_cfg = FeatureConfig()
	X, y, feature_names = build_features_and_target(df, feat_cfg)
	X_all_features = build_features_only(df, feat_cfg).dropna()

	train_cfg = TrainConfig(
		model_type=args.model,
		polynomial_degree=args.degree,
		test_size_days=args.test_size_days,
		cv_splits=args.cv_splits,
		output_dir=Path(args.output_dir),
	)

	X_train, X_test, y_train, y_test = train_test_split_time_order(
		X, y, test_size_days=train_cfg.test_size_days
	)

	model = build_model_pipeline(train_cfg.model_type, train_cfg.polynomial_degree)

	cv_scores = time_series_cv_scores(model, X_train, y_train, n_splits=train_cfg.cv_splits)
	print("Cross-Validation (time series) average metrics:")
	for k, v in cv_scores.items():
		print(f"  {k}: {v:.6f}")

	x_last_row = X_all_features[feature_names].iloc[[-1]]
	test_scores, pred_test, next_day_forecast = fit_evaluate_and_forecast(
		X_train, y_train, X_test, y_test, model, x_last_row
	)

	print("\nTest metrics:")
	for k, v in test_scores.items():
		print(f"  {k}: {v:.6f}")

	print(f"\nNext-day forecast for {args.ticker}: {next_day_forecast:.4f}")

	# Prepare predictions DataFrame for saving/plotting
	pred_df = pd.DataFrame(
		{
			"y_true": y_test.to_numpy(),
			"y_pred": pred_test,
		},
		index=y_test.index,
	)

	save_artifacts(model, {**cv_scores, **test_scores, "next_day_forecast": next_day_forecast}, pred_df, train_cfg)

	if args.plot:
		import matplotlib.pyplot as plt
		plt.figure(figsize=(12, 5))
		plt.plot(pred_df.index, pred_df["y_true"], label="Actual", color="black")
		plt.plot(pred_df.index, pred_df["y_pred"], label="Predicted", color="tab:blue")
		plt.title(f"{args.ticker} - Test set: Actual vs Predicted Next-Day Close")
		plt.xlabel("Date")
		plt.ylabel("Price")
		plt.legend()
		plt.grid(True, alpha=0.3)
		plt.tight_layout()
		plt.show()


if __name__ == "__main__":
	main()