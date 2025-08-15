from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

try:
	import yfinance as yf
except Exception as exc:  # pragma: no cover - import-time guard
	raise RuntimeError(
		"yfinance is required. Please install it via `pip install yfinance`."
	) from exc


DEFAULT_CACHE_DIR = Path("/workspace/data")
DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class FetchConfig:
	"""Configuration for fetching Yahoo Finance data."""

	ticker: str
	period: Optional[str] = "5y"
	start: Optional[str] = None
	end: Optional[str] = None
	interval: str = "1d"
	auto_adjust: bool = True
	force_refresh: bool = False
	cache_dir: Path = DEFAULT_CACHE_DIR

	def cache_path(self) -> Path:
		label = self.period if self.period else f"{self.start or 'NA'}_{self.end or 'NA'}"
		file_name = f"{self.ticker.upper()}_{self.interval}_{label}_{'adj' if self.auto_adjust else 'raw'}.csv"
		return self.cache_dir / file_name


def fetch_price_data(config: FetchConfig) -> pd.DataFrame:
	"""Fetch historical OHLCV data from Yahoo Finance with simple CSV caching.

	Parameters
	----------
	config: FetchConfig
		Parameters controlling the fetch and caching behavior.

	Returns
	-------
	pd.DataFrame
		DataFrame indexed by Date with columns: [Open, High, Low, Close, (Adj Close), (Volume)]
	"""
	cache_path = config.cache_path()
	if cache_path.exists() and not config.force_refresh:
		# Attempt robust cache read
		try:
			df = pd.read_csv(cache_path, parse_dates=["Date"], index_col="Date")
			return _validate_dataframe(df)
		except Exception:
			try:
				df = pd.read_csv(cache_path, index_col=0)
				df.index = pd.to_datetime(df.index, errors="coerce")
				df.index.name = "Date"
				return _validate_dataframe(df)
			except Exception:
				# Corrupt cache; refetch
				try:
					cache_path.unlink(missing_ok=True)
				except Exception:
					pass

	# Fetch fresh data
	df = yf.download(
		config.ticker,
		period=config.period,
		start=config.start,
		end=config.end,
		interval=config.interval,
		auto_adjust=config.auto_adjust,
		progress=False,
		group_by="column",
	)

	if not isinstance(df, pd.DataFrame) or df.empty:
		raise ValueError(
			f"No data returned for ticker={config.ticker}, period={config.period}, "
			f"start={config.start}, end={config.end}, interval={config.interval}"
		)

	# Normalize index and persist
	df = df.copy()
	# Flatten MultiIndex columns if present (keep first level like 'Open','Close',...)
	if isinstance(df.columns, pd.MultiIndex):
		df.columns = df.columns.get_level_values(0)
	# Ensure Date index name
	df.index.name = "Date"
	cache_path.parent.mkdir(parents=True, exist_ok=True)
	df.to_csv(cache_path)
	return _validate_dataframe(df)


def _validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
	"""Ensure expected columns are present and index is DatetimeIndex.

	Accepts frames with either 'Close' or 'Adj Close'; 'Volume' is optional.
	"""
	# Flatten MultiIndex columns if needed
	if isinstance(df.columns, pd.MultiIndex):
		df = df.copy()
		df.columns = df.columns.get_level_values(0)

	available = set(df.columns.astype(str))
	if not ({"Close"} <= available or {"Adj Close"} <= available):
		raise ValueError(
			"Fetched data lacks both 'Close' and 'Adj Close' columns; cannot proceed."
		)
	if not isinstance(df.index, pd.DatetimeIndex):
		raise TypeError("DataFrame index must be a DatetimeIndex with daily frequency.")
	# Coerce to daily frequency order ascending
	df = df.sort_index()
	return df