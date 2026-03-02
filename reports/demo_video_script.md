# Demo Video Script (5-8 min)

## 1) Data Characteristics and Challenges (1.5 min)
- Explain 5-second cadence and volume.
- Highlight irregularities: missing timestamps, duplicates, outliers.
- Show EDA outputs in `reports/eda/`.

## 2) Feature Engineering Decisions (1.5 min)
- Walk through lag/rolling/time/Fourier feature logic in `src/features/`.
- Explain causality and realtime feature-state design.

## 3) Model Design and Validation (2 min)
- Baselines: persistence + moving average.
- Advanced: global LightGBM multi-output (fallback-safe wrapper).
- Rolling-origin backtesting and metric coverage.

## 4) Forecast Demo (1.5 min)
- Run `scripts/predict.py` on a held-out window.
- Show forecast output schema and horizon coverage.
- Open Streamlit app and visualize forecast lines.

## 5) Trade-offs (1 min)
- Accuracy vs compute for long horizon (2160-step direct output).
- Why global model for scalability.
- CPU-first deployment posture and artifact reproducibility.
