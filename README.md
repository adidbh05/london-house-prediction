<div align="center">

# 🏠 London House Price Prediction

Predict London property prices end‑to‑end: generate data, train, evaluate, report, and explore via a beautiful Streamlit UI.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#) [![scikit‑learn](https://img.shields.io/badge/scikit--learn-Modeling-orange.svg)](#) [![Streamlit](https://img.shields.io/badge/Streamlit-UI-red.svg)](#)

</div>

## ✨ Highlights
- Synthetic, London‑style dataset with borough effects, distance to tube, and amenity signals.
- Robust preprocessing (impute + scale + One‑Hot + TF‑IDF) and `RandomForestRegressor` model.
- One‑command report (MAE/RMSE/R² + charts) and interactive dashboard (upload/evaluate/predict/retrain).

## 🖼️ Screenshots

<p align="center">
  <img src="app-screenshots/1.png" alt="Dashboard metrics and charts" width="85%" />
  <br/>
  <em>Interactive dashboard: metrics, actual vs predicted, residuals</em>
</p>

<p align="center">
  <img src="app-screenshots/2.png" alt="Evaluate labeled CSV" width="85%" />
  <br/>
  <em>Evaluate a labeled CSV: compare predictions vs actuals, download results</em>
</p>

<p align="center">
  <img src="app-screenshots/3.png" alt="Generate and train" width="85%" />
  <br/>
  <em>Generate synthetic data and retrain the model from the UI</em>
</p>

## 🚀 Quickstart
- Requirements: Python 3.10+ (tested on 3.13), macOS/Linux.

Setup and full pipeline (install → data → train → predict):

```bash
make all
```

Launch the interactive UI:

```bash
make ui
```

## 🧪 CLI Usage
Generate data:
```bash
python app.py generate --rows 6000 --output london_house_prices.csv --new-output new_listings.csv
```

Train a model (80/20 split by default):
```bash
python app.py train --data london_house_prices.csv --target price --model artifacts/model.joblib \
  --test-size 0.2 --n-estimators 300 --random-state 42
```

Cross‑validate (no model saved):
```bash
python app.py train --data london_house_prices.csv --target price --cv 5
```

Predict on new (unlabeled) data:
```bash
python app.py predict --model artifacts/model.joblib --input new_listings.csv --output predictions.csv
```

Evaluate on labeled data (compare to actuals):
```bash
python app.py evaluate --model artifacts/model.joblib --data london_house_prices.csv \
  --target price --output artifacts/evaluation_predictions.csv
```

Build a visual report from test predictions:
```bash
python app.py report --predictions artifacts/test_predictions.csv --target price --group-by location --outdir reports
```

## 📦 Outputs
- `london_house_prices.csv`: Synthetic training dataset
- `new_listings.csv`: Sample unlabeled rows for prediction
- `artifacts/model.joblib`: Trained pipeline (preprocessing + model)
- `artifacts/metadata.json`: Training metadata and metrics
- `artifacts/test_predictions.csv`: Held‑out test with actual `price` and `predicted_price`
- `predictions.csv`: Predictions for `new_listings.csv`
- `reports/index.html`: Charts (scatter, residuals, error by group)
- `reports/summary.json`: MAE/RMSE/R² summary

## 🧠 Data & Model
Data schema (synthetic):
- Features: `location`, `square_footage`, `bedrooms`, `bathrooms`, `property_type`, `year_built`, `distance_to_tube_km`, `amenities` (text)
- Target: `price` (GBP)

Modeling:
- Preprocessing: `ColumnTransformer` with numeric imputation + scaling, categorical One‑Hot, TF‑IDF on `amenities`
- Estimator: `RandomForestRegressor` (configurable hyperparameters)
- Default split: 80/20; reproducible via `--random-state`
- Typical synthetic performance: MAE ≈ 80k–90k, RMSE ≈ 115k–125k, R² ≈ 0.97

## 🗂️ Project Structure
```
├── app.py                 # CLI (generate/train/predict/evaluate/report)
├── ui_app.py              # Streamlit dashboard
├── requirements.txt       # Dependencies
├── Makefile               # Common workflows
├── reports/               # Generated charts + summary
├── artifacts/             # Model + metadata + test predictions
├── app-screenshots/       # README screenshots
└── tests/                 # Smoke tests
```

## 🛠️ Development
- Create venv and install: `make install`
- Run smoke test: `python tests/smoke_test.py`
- Clean workspace: `make clean`

## ⚠️ Notes
- Data is synthetic for demonstration; not financial advice.
- Replace with real data + ETL for production scenarios.

## 💡 Roadmap
- Hyperparameter tuning (Grid/Random Search)
- Feature importance + SHAP explanations
- Experiment tracking (MLflow)
- Real open data integration (transport, schools, amenities)
