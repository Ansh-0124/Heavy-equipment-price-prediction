"""
Model training & tuning script.
Trains a median baseline, tuned Random Forest, and tuned XGBoost model.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

from src.data_loader import load_data
from src.preprocessor import EquipmentPreprocessor
from src.model import (
    train_baseline,
    train_random_forest,
    train_xgboost,
    get_feature_importance,
    save_model,
    evaluate_model,
    HAS_XGBOOST,
)

project_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(project_dir, "data")
models_dir = os.path.join(project_dir, "models")
plots_dir = os.path.join(project_dir, "plots")
processed_dir = os.path.join(data_dir, "processed")

if os.path.exists(os.path.join(processed_dir, "X_train.csv")):
    print("[train] loading preprocessed features...")
    X_train = pd.read_csv(os.path.join(processed_dir, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(processed_dir, "y_train.csv")).squeeze()
    X_valid = pd.read_csv(os.path.join(processed_dir, "X_valid.csv"))
    y_valid = pd.read_csv(os.path.join(processed_dir, "y_valid.csv")).squeeze()
else:
    print("[train] no cached processed data found, running pipeline...")
    train_df, valid_df = load_data(data_dir)
    preprocessor = EquipmentPreprocessor()
    X_train, y_train = preprocessor.fit_transform(train_df)
    X_valid, y_valid = preprocessor.transform(valid_df)

print(f"  train samples: {len(X_train):,}, validation samples: {len(X_valid):,}")

# 1. Baseline
print("\n[train] 1. baseline model (median)...")
baseline = train_baseline(y_train)
base_metrics = evaluate_model(baseline, X_valid, y_valid, "Baseline")

# 2. Random Forest
print("\n[train] 2. random forest regressor...")
rf_model, rf_metrics = train_random_forest(X_train, y_train, X_valid, y_valid, tune=True)

# 3. XGBoost (if available)
best_model = rf_model
best_name = "Random Forest"
best_metrics = rf_metrics

if HAS_XGBOOST:
    print("\n[train] 3. xgboost regressor...")
    xgb_model, xgb_metrics = train_xgboost(X_train, y_train, X_valid, y_valid, tune=True)
    if xgb_metrics["RMSLE"] < rf_metrics["RMSLE"]:
        best_model = xgb_model
        best_name = "XGBoost"
        best_metrics = xgb_metrics

print(f"\n[train] best performer: {best_name} (RMSLE: {best_metrics['RMSLE']:.4f}, R2: {best_metrics['R2']:.4f})")

# save best model
save_model(best_model, os.path.join(models_dir, "best_model.joblib"))
save_model(rf_model, os.path.join(models_dir, "random_forest.joblib"))

# feature importance plot
importances = get_feature_importance(rf_model, list(X_train.columns))
plt.figure(figsize=(10, 6))
plt.barh(importances["feature"].head(15), importances["importance"].head(15), color="#3b82f6")
plt.gca().invert_yaxis()
plt.title("Top Feature Importances (Random Forest)", fontsize=12, fontweight="bold")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "09_feature_importance.png"), dpi=120, bbox_inches="tight")
plt.close()

# save summary
results = {
    "baseline": base_metrics,
    "random_forest": rf_metrics,
    "best_model": best_name
}
with open(os.path.join(models_dir, "metrics.json"), "w") as f:
    json.dump(results, f, indent=2)

print(f"[train] done. saved model and metrics to {models_dir}/")
