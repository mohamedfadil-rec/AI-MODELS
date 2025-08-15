from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd


TARGET_COLUMN = "target_next_close"


@dataclass(frozen=True)
class FeatureConfig:
	"""Configuration controlling feature engineering for next-day prediction."""

	close_column: str = "Adj Close"
	use_adjusted_close_first: bool = True
	lag_days: int = 3
	sma_windows: Tuple[int, int] = (5, 10)
	volatility_window: int = 10
	rsi_window: int = 14


def select_close_series(df: pd.DataFrame, config: FeatureConfig) -> pd.Series:
	"""Select the appropriate close series, preferring adjusted close if present."""
	if config.use_adjusted_close_first and "Adj Close" in df.columns:
		return df["Adj Close"].rename("CloseRef")
	return df["Close"].rename("CloseRef")


def compute_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
	"""Compute Relative Strength Index (RSI) using Wilder's smoothing.

	RSI is bounded in [0, 100].
	"""
	delta = prices.diff()
	gain = delta.clip(lower=0.0)
	loss = -delta.clip(upper=0.0)
	# Wilder's smoothing (exponential-like)
	avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
	avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
	rs = avg_gain / (avg_loss.replace(0, np.nan))
	rsi = 100 - (100 / (1 + rs))
	return rsi


def build_features_only(df: pd.DataFrame, config: FeatureConfig = FeatureConfig()) -> pd.DataFrame:
	"""Build features using only historical information, without creating targets.

	Returns a DataFrame indexed like `df` with feature columns.
	"""
	prices = select_close_series(df, config)
	prices = pd.to_numeric(prices, errors="coerce")
	features = pd.DataFrame(index=df.index)

	# Lags of close
	for lag in range(1, config.lag_days + 1):
		features[f"close_lag{lag}"] = prices.shift(lag)

	# One-day return
	features["return_1d"] = prices.pct_change(1, fill_method=None)

	# Simple moving averages
	for w in config.sma_windows:
		features[f"sma_{w}"] = prices.rolling(window=w, min_periods=w).mean()

	# Realized volatility of returns
	features["volatility_10"] = (
		prices.pct_change(fill_method=None).rolling(config.volatility_window, min_periods=config.volatility_window).std()
	)

	# RSI
	features["rsi_14"] = compute_rsi(prices, window=config.rsi_window)

	# Volume-derived feature if available
	if "Volume" in df.columns:
		vol = pd.to_numeric(df["Volume"], errors="coerce")
		features["volume_change_1d"] = vol.pct_change(1, fill_method=None)

	return features


def build_features_and_target(
	df: pd.DataFrame,
	config: FeatureConfig = FeatureConfig(),
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
	"""Construct a supervised learning dataset for next-day close prediction.

	Features are computed using only information available up to and including day t.
	The target is the close price at day t+1.
	"""
	features = build_features_only(df, config)
	prices = select_close_series(df, config)
	prices = pd.to_numeric(prices, errors="coerce")

	# Target: next day's close
	target = prices.shift(-1).rename(TARGET_COLUMN)

	# Align and drop rows with any NaNs introduced by rolling/lagging
	dataset = features.join(target, how="inner")
	dataset = dataset.dropna().copy()

	feature_names = [c for c in dataset.columns if c != TARGET_COLUMN]
	X = dataset[feature_names]
	y = dataset[TARGET_COLUMN]
	return X, y, feature_names