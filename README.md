# Retail Demand Forecasting

Time-series forecasting to predict daily product demand for inventory optimization.

## Quickstart
```bash
pip install -r requirements.txt

# Train a SARIMAX per (item, store) and save forecasts
python src/train_forecast.py --data data/sample_retail_daily.csv --horizon 30 --out forecasts.csv

# Evaluate with RMSE and MAPE on a holdout period
python src/evaluate.py --data data/sample_retail_daily.csv --split_date 2024-07-01
```

## Notes
- Aggregates per (item_id, store_id) and fits a simple SARIMAX with promo + dow exogenous.
- Produces forecasts and confidence intervals.
- You can swap in `LSTM` or `XGBoost` later; scaffolding provided.
