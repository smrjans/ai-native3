# DeviceHealthAI Forecasting Platform

End-to-end high-frequency telemetry forecasting system for IoT devices. The platform ingests 5-second telemetry data, performs data cleaning + feature engineering, trains a global LightGBM multi-output model for 2160-step forecasting (3 hours), evaluates baseline vs advanced models, and serves predictions via CLI, FastAPI, and Streamlit UI.

## Quickstart

## 1) Environment setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Prepare input data
Provide `data/telemetry.parquet` (or update `src/config/default.yaml`) with columns:
- `timestamp` (UTC ISO8601)
- `device_id`
- `target_*` columns (one or more)
- optional exogenous columns

Or generate synthetic telemetry:
```bash
python scripts/generate_synthetic_data.py --output data/telemetry.parquet --devices 5 --hours 8 --freq-seconds 5
```

## 3) Run EDA
```bash
python scripts/run_eda.py --config src/config/default.yaml
```

## 4) Train model
```bash
python scripts/train.py --config src/config/default.yaml
```

Use Spark ingest/pre-clean path:
```bash
python scripts/train.py --config src/config/default.yaml --use-spark
```

## 5) Evaluate model
```bash
python scripts/evaluate.py --config src/config/default.yaml
```

## 6) Generate forecasts (CLI)
```bash
python scripts/predict.py --input data/telemetry.parquet --output artifacts/predictions.parquet
```

## 7) Run API
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

## 8) Run UI
```bash
streamlit run src/ui/streamlit_app.py
```

## Key outputs
- Trained model: `artifacts/model_bundle.pkl`
- Cleaned data: `artifacts/cleaned.parquet`
- Metrics: `reports/metrics.csv`
- Horizon metrics: `reports/horizon_metrics.csv`
- Model report: `reports/model_report.md`
- EDA report: `reports/eda/EDA_REPORT.md`

## Testing + Coverage
```bash
pytest --cov=src --cov-report=term-missing --cov-report=xml
```
