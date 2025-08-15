# Stock Market Price Prediction (Basic)

Predict next-day closing price using Linear Regression or Polynomial Regression on Yahoo Finance historical data.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r /workspace/requirements.txt
```

## Usage

Run from the project root:

```bash
python /workspace/cli.py --ticker AAPL --period 5y --model linear --test_size_days 60 --cv_splits 5 --plot
```

Arguments:
- `--ticker`: e.g., AAPL, MSFT
- `--period`: e.g., 1y, 5y, max (or use `--start`/`--end`)
- `--model`: `linear` or `polynomial` (degree controlled by `--degree`)
- `--test_size_days`: size of test window (chronological split)
- `--cv_splits`: time-series cross-validation folds (on train only)
- `--plot`: show Actual vs Predicted on test
- `--output_dir`: artifacts directory (model, metrics, predictions)

Artifacts are saved to `/workspace/artifacts/`:
- `model.joblib`: trained pipeline
- `test_predictions.csv`: test predictions with dates
- `metrics.json`: CV and test metrics plus next-day forecast

## Notes
- Data cached under `/workspace/data`. Use `--force_refresh` to refetch.
- Features include lags, returns, SMA(5,10), volatility(10), RSI(14), and volume change.
- Forecast is the model's prediction for the day after the last available row.