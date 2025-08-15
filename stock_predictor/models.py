from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
	mean_absolute_error,
	mean_absolute_percentage_error,
	mean_squared_error,
	r2_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


@dataclass(frozen=True)
class TrainConfig:
	"""Configuration for training and evaluation."""

	model_type: str = "linear"  # 'linear' or 'polynomial'
	polynomial_degree: int = 2
	test_size_days: int = 60
	cv_splits: int = 5
	output_dir: Path = Path("/workspace/artifacts")


METRIC_NAMES = ["MAE", "RMSE", "MAPE", "R2"]


def train_test_split_time_order(
	X: pd.DataFrame, y: pd.Series, test_size_days: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
	if test_size_days <= 0 or test_size_days >= len(X):
		raise ValueError("test_size_days must be > 0 and < number of samples")
	X_train = X.iloc[:-test_size_days].copy()
	X_test = X.iloc[-test_size_days:].copy()
	y_train = y.iloc[:-test_size_days].copy()
	y_test = y.iloc[-test_size_days:].copy()
	return X_train, X_test, y_train, y_test


def build_model_pipeline(model_type: str, polynomial_degree: int) -> Pipeline:
	# Numeric preprocessing: impute then scale
	numeric_transformer = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="median")),
			("scaler", StandardScaler()),
		]
	)
	preprocessor = ColumnTransformer(
		transformers=[("num", numeric_transformer, slice(0, None))], remainder="drop"
	)

	if model_type == "linear":
		regressor = LinearRegression(n_jobs=None)
		pipeline = Pipeline(steps=[("pre", preprocessor), ("model", regressor)])
	elif model_type == "polynomial":
		pipeline = Pipeline(
			steps=[
				("pre", preprocessor),
				("poly", PolynomialFeatures(degree=polynomial_degree, include_bias=False)),
				("model", Ridge(alpha=1.0)),
			]
		)
	else:
		raise ValueError("model_type must be 'linear' or 'polynomial'")
	return pipeline


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
	mae = mean_absolute_error(y_true, y_pred)
	mse = mean_squared_error(y_true, y_pred)
	rmse = float(np.sqrt(mse))
	mape = mean_absolute_percentage_error(y_true, y_pred)
	r2 = r2_score(y_true, y_pred)
	return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def time_series_cv_scores(
	model: Pipeline, X: pd.DataFrame, y: pd.Series, n_splits: int
) -> Dict[str, float]:
	tscv = TimeSeriesSplit(n_splits=n_splits)
	all_scores: Dict[str, List[float]] = {k: [] for k in METRIC_NAMES}
	for train_idx, valid_idx in tscv.split(X):
		X_tr, X_va = X.iloc[train_idx], X.iloc[valid_idx]
		y_tr, y_va = y.iloc[train_idx], y.iloc[valid_idx]
		model.fit(X_tr, y_tr)
		preds = model.predict(X_va)
		scores = evaluate_metrics(y_va.to_numpy(), preds)
		for k in METRIC_NAMES:
			all_scores[k].append(float(scores[k]))
	# Average across folds
	return {f"cv_{k}": float(np.mean(v)) for k, v in all_scores.items()}


def fit_evaluate_and_forecast(
	X_train: pd.DataFrame,
	y_train: pd.Series,
	X_test: pd.DataFrame,
	y_test: pd.Series,
	model: Pipeline,
	x_last_row: pd.DataFrame,
) -> Tuple[Dict[str, float], np.ndarray, float]:
	model.fit(X_train, y_train)
	pred_test = model.predict(X_test)
	test_scores = evaluate_metrics(y_test.to_numpy(), pred_test)
	# True next-day forecast uses the last feature row (aligned to last available date)
	next_day_forecast = float(model.predict(x_last_row)[0])
	return test_scores, pred_test, next_day_forecast


def save_artifacts(
	model: Pipeline,
	metrics: Dict[str, float],
	predictions: pd.DataFrame,
	config: TrainConfig,
) -> None:
	config.output_dir.mkdir(parents=True, exist_ok=True)
	joblib.dump(model, config.output_dir / "model.joblib")
	predictions.to_csv(config.output_dir / "test_predictions.csv", index=True)
	pd.Series(metrics).to_json(config.output_dir / "metrics.json", indent=2)