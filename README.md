# Heavy Equipment Price Prediction

A machine learning project that predicts auction prices for heavy equipment (bulldozers, excavators, loaders) based on age, manufacturer, operating hours, and market attributes.

Based on the classic Kaggle Blue Book for Bulldozers regression problem.

## Tech Stack & Approach

- **Language & Frameworks**: Python, Scikit-Learn, Pandas, NumPy, XGBoost, Matplotlib, Seaborn
- **Primary Metric**: RMSLE (Root Mean Squared Log Error) to handle large positive skews in asset prices
- **Models Explored**:
  - Baseline (median predictor)
  - Random Forest Regressor (tuned depth & min samples)
  - XGBoost Regressor

## Project Layout

```
├── data/
│   ├── raw/                       # generated raw auction records
│   └── processed/                 # cached feature splits
├── src/
│   ├── data_loader.py             # CSV ingestion & inspection
│   ├── preprocessor.py            # categorical encoding & median imputation
│   ├── model.py                   # training & evaluation routines
│   └── predict.py                 # single-sample prediction interface
├── app/                           # web interface
├── models/                        # serialized models (.joblib)
├── plots/                         # EDA & evaluation charts
├── generate_dataset.py
├── 01_data_exploration.py
├── 02_data_preprocessing.py
├── 03_model_training.py
└── 04_evaluation.py
```

## Running the Pipeline

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate sample dataset (50k records)
python generate_dataset.py

# 3. Run EDA & generate charts
python 01_data_exploration.py

# 4. Fit preprocessing & feature engineering pipeline
python 02_data_preprocessing.py

# 5. Train baseline & Random Forest / XGBoost models
python 03_model_training.py

# 6. Evaluate residuals & export web assets
python 04_evaluation.py
```

## Results Summary

- **Random Forest R²**: ~0.88
- **Validation RMSLE**: ~0.24
- Key price drivers: `EquipmentAge`, `YearMade`, `ProductType`, `MachineHoursCurrentMeter`.

## Web App

Open `app/index.html` in your browser to test interactive price predictions.
