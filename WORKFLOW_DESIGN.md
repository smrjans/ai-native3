# WORKFLOW_DESIGN

## 1. Data Ingestion & Preprocessing Pipeline

`CSV/Parquet -> Ingest -> Validate -> Clean -> Persist`

```mermaid
flowchart LR
  A[CSV/Parquet] --> B[Ingest]
  B --> C[Validate]
  C --> D[Clean]
  D --> E[Cleaned Dataset]
  C --> F[Quality Report]
```

- Ingest: load telemetry with schema assumptions.
- Validate:
  - null timestamps/device ids
  - duplicate key rows (`device_id`,`timestamp`)
  - expected 5-second gap detection
- Clean:
  - timestamp normalization to UTC
  - duplicate removal
  - IQR clipping for `target_*` outliers

## 2. Forecasting Workflow

`Cleaned Data -> Feature Engineering -> Supervised Matrix (2160-step targets) -> Train -> Backtest -> Evaluate -> Register Artifact`

```mermaid
flowchart LR
  A[Cleaned Data] --> B[Feature Engineering]
  B --> C[Supervised Matrix]
  C --> D[Train Model]
  D --> E[Backtest]
  E --> F[Metrics + Plots]
  D --> G[Model Bundle]
```

- Feature engineering:
  - time/cyclic features
  - Fourier terms (daily/weekly)
  - lag + rolling features
  - device one-hot encoding
- Validation:
  - rolling-origin backtesting across folds
- Evaluation:
  - RMSE, MAE, MAPE (+ sMAPE)
  - per-horizon error curves
  - forecast-vs-actual plots

## 3. Inference Workflow

`Recent Window -> Shared Preprocessing -> Model Predict -> 2160-step output formatter`

- Produces rows from `t+5s` through `t+3h` for each target.
- Available via:
  - `scripts/predict.py`
  - FastAPI `POST /forecast`
  - Streamlit demo app

## 4. Metadata / Artifact Schema

Model bundle contains:
- `model`: trained LightGBM multi-output estimator
- `feature_columns`: ordered model features
- `target_columns`: list of target signals
- `horizon_steps`: integer (2160)
- `metadata`:
  - `schema_version`
  - validation metrics
  - `saved_at` timestamp
