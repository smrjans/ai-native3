# PROJECT_STRUCTURE

- `src/config/default.yaml`: central runtime/training settings.
- `src/data/`: ingestion (`ingest.py`), validation (`validate.py`), cleaning (`clean.py`).
- `src/features/`: causal feature builders and realtime feature state.
- `src/models/`: baselines, LightGBM multi-output wrapper, training helpers, artifact registry.
- `src/evaluation/`: metrics, rolling backtest, visualization utilities.
- `src/inference/`: shared inference preprocessing + predictor orchestration.
- `src/api/main.py`: FastAPI service exposing `/forecast`.
- `src/ui/streamlit_app.py`: customer-facing demo UI.
- `scripts/`: executable workflows for synthetic data generation, EDA, training, evaluation, and prediction.
- `tests/`: unit, integration, e2e tests.
- `artifacts/`: generated model/data artifacts.
- `reports/`: EDA and evaluation outputs.
