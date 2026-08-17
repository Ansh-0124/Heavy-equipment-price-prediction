# 🚜 Heavy Equipment Selling Price Prediction

A complete machine learning project that predicts the auction selling price of heavy equipment (bulldozers, excavators, loaders, etc.) based on equipment specifications, age, manufacturer, and market conditions.

## 🎯 Project Overview

| Item | Detail |
|---|---|
| **Problem** | Regression — predict continuous sale price |
| **Dataset** | 50,000 synthetic auction records (mirrors Kaggle's Blue Book for Bulldozers) |
| **Models** | Random Forest, XGBoost |
| **Metric** | RMSLE (Root Mean Squared Log Error) |
| **Web App** | Interactive price prediction interface |

## 📁 Project Structure

```
heavy-equipment-price-prediction/
├── data/                          # Raw and processed datasets
├── src/
│   ├── data_loader.py             # Data loading & inspection
│   ├── preprocessor.py            # Feature engineering pipeline
│   ├── model.py                   # Model training & evaluation
│   └── predict.py                 # Prediction interface
├── app/                           # Web prediction interface
│   ├── index.html
│   ├── style.css
│   └── app.js
├── models/                        # Saved trained models
├── plots/                         # Generated visualizations
├── generate_dataset.py            # Synthetic data generator
├── 01_data_exploration.py         # Step 1: EDA
├── 02_data_preprocessing.py       # Step 2: Preprocessing
├── 03_model_training.py           # Step 3: Training
├── 04_evaluation.py               # Step 4: Evaluation
└── requirements.txt
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Dataset
```bash
python generate_dataset.py
```

### 3. Run the Pipeline (Step by Step)
```bash
python 01_data_exploration.py      # Explore the data
python 02_data_preprocessing.py    # Clean & engineer features
python 03_model_training.py        # Train models
python 04_evaluation.py            # Evaluate & export
```

### 4. Launch Web App
Open `app/index.html` in your browser.

## 📊 Features Used

| Feature | Type | Description |
|---|---|---|
| ProductType | Categorical | Equipment category (10 types) |
| Manufacturer | Categorical | Brand (10 manufacturers) |
| ModelSize | Categorical | Small / Medium / Large / Extra Large |
| YearMade | Numerical | Year of manufacture |
| MachineHoursCurrentMeter | Numerical | Total operating hours |
| EquipmentAge | Numerical | Years since manufacture |
| state | Categorical | US state of auction |
| Enclosure | Categorical | EROPS / OROPS / EROPS w AC |
| DriveSystem | Categorical | 2WD / 4WD |
| UsageBand | Categorical | Low / Medium / High |
| SaleYear/Month/Day | Numerical | Extracted from sale date |

## 🤖 Models

### Random Forest Regressor
- Ensemble of decision trees
- Handles mixed data types well
- Robust to outliers

### XGBoost Regressor
- Gradient boosting algorithm
- Often best for tabular data
- Fast training with GPU support

## 📈 Key Learnings

This project teaches:
1. **Exploratory Data Analysis** — Understanding your data before modeling
2. **Feature Engineering** — Creating useful features from raw data
3. **Handling Missing Values** — Strategies for incomplete data
4. **Model Training & Tuning** — Building and optimizing ML models
5. **Evaluation Metrics** — Measuring model performance
6. **Model Deployment** — Serving predictions via a web interface

## 📄 License

This project is for educational purposes. The dataset is synthetically generated.
