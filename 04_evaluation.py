"""
Model evaluation & diagnostic visualizations.
Generates actual vs predicted scatter, residual plots, and exports models for web use.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from src.model import evaluate_model, rmsle
from src.predict import predict_single, export_model_for_web

project_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(project_dir, "data")
models_dir = os.path.join(project_dir, "models")
plots_dir = os.path.join(project_dir, "plots")

print("[eval] loading model and validation data...")
model = joblib.load(os.path.join(models_dir, "best_model.joblib"))
preprocessor = joblib.load(os.path.join(models_dir, "preprocessor.joblib"))

X_valid = pd.read_csv(os.path.join(data_dir, "processed", "X_valid.csv"))
y_valid = pd.read_csv(os.path.join(data_dir, "processed", "y_valid.csv")).squeeze()

y_pred = model.predict(X_valid)
metrics = evaluate_model(model, X_valid, y_valid, "Validation Model")

print(f"  R2: {metrics['R2']:.4f} | RMSLE: {metrics['RMSLE']:.4f} | MAE: ${metrics['MAE']:,.2f}")

# 1. Predicted vs actual
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

axes[0].scatter(y_valid, y_pred, alpha=0.25, color="#3b82f6", s=15)
max_val = max(y_valid.max(), y_pred.max())
axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=1.5)
axes[0].set_title(f"Predicted vs Actual (R² = {metrics['R2']:.3f})", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Actual Price ($)")
axes[0].set_ylabel("Predicted Price ($)")

# Log-scale
axes[1].scatter(np.log1p(y_valid), np.log1p(y_pred), alpha=0.25, color="#10b981", s=15)
max_log = max(np.log1p(y_valid).max(), np.log1p(y_pred).max())
axes[1].plot([0, max_log], [0, max_log], "r--", linewidth=1.5)
axes[1].set_title(f"Log Scale (RMSLE = {metrics['RMSLE']:.3f})", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Actual Log(Price + 1)")
axes[1].set_ylabel("Predicted Log(Price + 1)")

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "10_predicted_vs_actual.png"), dpi=120, bbox_inches="tight")
plt.close()

# 2. Residuals
residuals = y_valid - y_pred
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].scatter(y_pred, residuals, alpha=0.2, color="#f59e0b", s=15)
axes[0].axhline(0, color="red", linestyle="--", linewidth=1.5)
axes[0].set_title("Residual Plot", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Predicted Price ($)")
axes[0].set_ylabel("Residual (Actual - Predicted)")

axes[1].hist(residuals, bins=60, color="#6366f1", edgecolor="white", alpha=0.8)
axes[1].axvline(0, color="red", linestyle="--", linewidth=1.5)
axes[1].set_title("Residual Distribution", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Error ($)")

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "11_residual_analysis.png"), dpi=120, bbox_inches="tight")
plt.close()

# export web assets
app_dir = os.path.join(project_dir, "app")
os.makedirs(app_dir, exist_ok=True)
export_model_for_web(models_dir, app_dir)

print(f"[eval] evaluation complete. plots and web artifacts exported.")
