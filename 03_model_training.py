"""
Step 3: Model Training & Hyperparameter Tuning
===============================================
This script trains multiple models and finds the best one:
1. Baseline model (always predicts median — our lower bound)
2. Random Forest Regressor (with hyperparameter tuning)
3. XGBoost Regressor (with hyperparameter tuning)

Run: python 03_model_training.py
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

# ============================================================
print("=" * 60)
print("  STEP 3: MODEL TRAINING & HYPERPARAMETER TUNING")
print("=" * 60)

project_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(project_dir, "data")
models_dir = os.path.join(project_dir, "models")
plots_dir = os.path.join(project_dir, "plots")

# ============================================================
# Load preprocessed data
# ============================================================
processed_dir = os.path.join(data_dir, "processed")

if os.path.exists(os.path.join(processed_dir, "X_train.csv")):
    print("\n📂 Loading preprocessed data...")
    X_train = pd.read_csv(os.path.join(processed_dir, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(processed_dir, "y_train.csv")).squeeze()
    X_valid = pd.read_csv(os.path.join(processed_dir, "X_valid.csv"))
    y_valid = pd.read_csv(os.path.join(processed_dir, "y_valid.csv")).squeeze()
else:
    print("\n📂 No preprocessed data found. Running preprocessing...")
    train_df, valid_df = load_data(data_dir)
    preprocessor = EquipmentPreprocessor()
    X_train, y_train = preprocessor.fit_transform(train_df)
    X_valid, y_valid = preprocessor.transform(valid_df)
    preprocessor.save(os.path.join(models_dir, "preprocessor.joblib"))

print(f"   Training:   {X_train.shape[0]:,} rows × {X_train.shape[1]} features")
print(f"   Validation: {X_valid.shape[0]:,} rows × {X_valid.shape[1]} features")

# ============================================================
# Model 1: Baseline
# ============================================================
print(f"\n{'='*60}")
print("  MODEL 1: BASELINE (Median Prediction)")
print(f"{'='*60}")

baseline_metrics = train_baseline(y_train, X_valid, y_valid)

# ============================================================
# Model 2: Random Forest
# ============================================================
print(f"\n{'='*60}")
print("  MODEL 2: RANDOM FOREST REGRESSOR")
print(f"{'='*60}")

rf_model, rf_metrics = train_random_forest(
    X_train, y_train, X_valid, y_valid, tune=True
)

# ============================================================
# Model 3: XGBoost
# ============================================================
print(f"\n{'='*60}")
print("  MODEL 3: XGBOOST REGRESSOR")
print(f"{'='*60}")

xgb_model, xgb_metrics = train_xgboost(
    X_train, y_train, X_valid, y_valid, tune=True
)

# ============================================================
# Compare Models
# ============================================================
print(f"\n{'='*60}")
print("  📊 MODEL COMPARISON")
print(f"{'='*60}")

results = {
    "Baseline": baseline_metrics,
    "Random Forest": rf_metrics,
}
if xgb_metrics:
    results["XGBoost"] = xgb_metrics

comparison = pd.DataFrame(results).T
print(comparison.to_string())

# Find best model
best_name = comparison["RMSLE"].idxmin()
best_rmsle = comparison.loc[best_name, "RMSLE"]
print(f"\n🏆 Best Model: {best_name} (RMSLE = {best_rmsle:.4f})")

# Select the best model object
if best_name == "XGBoost" and xgb_model is not None:
    best_model = xgb_model
else:
    best_model = rf_model

# ============================================================
# Feature Importance
# ============================================================
fi_df = get_feature_importance(best_model, X_train.columns.tolist(), top_n=20)

# Plot feature importance
fig, ax = plt.subplots(figsize=(12, 8))
top_fi = fi_df.head(15)
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_fi)))
ax.barh(range(len(top_fi)), top_fi["Importance"].values, color=colors, edgecolor="white")
ax.set_yticks(range(len(top_fi)))
ax.set_yticklabels(top_fi["Feature"].values)
ax.invert_yaxis()
ax.set_title(f"Top 15 Feature Importances ({best_name})", fontsize=14, fontweight="bold")
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "09_feature_importance.png"), dpi=150, bbox_inches="tight")
plt.close()
print("\n   ✅ Saved: 09_feature_importance.png")

# ============================================================
# Save Best Model
# ============================================================
save_model(best_model, os.path.join(models_dir, "best_model.joblib"))

# Also save Random Forest separately (always available)
save_model(rf_model, os.path.join(models_dir, "random_forest.joblib"))

if xgb_model:
    save_model(xgb_model, os.path.join(models_dir, "xgboost.joblib"))

# Save comparison results
comparison.to_csv(os.path.join(models_dir, "model_comparison.csv"))
print(f"\n💾 Model comparison saved to {os.path.join(models_dir, 'model_comparison.csv')}")

print(f"\n{'='*60}")
print("✅ Step 3 complete! Next: run 04_evaluation.py")
print(f"{'='*60}")
