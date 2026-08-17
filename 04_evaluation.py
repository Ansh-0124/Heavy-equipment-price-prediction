"""
Step 4: Model Evaluation & Visualization
=========================================
This script creates detailed evaluation plots and tests predictions:
1. Predicted vs Actual scatter plot
2. Residual analysis
3. Error distribution
4. Sample predictions

Run: python 04_evaluation.py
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

# ============================================================
print("=" * 60)
print("  STEP 4: MODEL EVALUATION & VISUALIZATION")
print("=" * 60)

project_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(project_dir, "data")
models_dir = os.path.join(project_dir, "models")
plots_dir = os.path.join(project_dir, "plots")

# ============================================================
# Load model and data
# ============================================================
print("\n📂 Loading model and data...")
model = joblib.load(os.path.join(models_dir, "best_model.joblib"))
preprocessor = joblib.load(os.path.join(models_dir, "preprocessor.joblib"))

X_valid = pd.read_csv(os.path.join(data_dir, "processed", "X_valid.csv"))
y_valid = pd.read_csv(os.path.join(data_dir, "processed", "y_valid.csv")).squeeze()

# Generate predictions
y_pred = model.predict(X_valid)

# Overall metrics
metrics = evaluate_model(model, X_valid, y_valid, "Best Model (Validation)")

# ============================================================
# Plot 1: Predicted vs Actual
# ============================================================
print("\n📈 Creating evaluation plots...")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Scatter plot
sample_idx = np.random.choice(len(y_valid), min(5000, len(y_valid)), replace=False)
axes[0].scatter(y_valid.iloc[sample_idx], y_pred[sample_idx], alpha=0.3, s=10, 
                color="#4C72B0", edgecolors="none")
max_val = max(y_valid.max(), y_pred.max())
axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Perfect Prediction")
axes[0].set_title("Predicted vs Actual Sale Price", fontsize=14, fontweight="bold")
axes[0].set_xlabel("Actual Price ($)")
axes[0].set_ylabel("Predicted Price ($)")
axes[0].legend(fontsize=12)
axes[0].set_xlim(0, max_val * 1.05)
axes[0].set_ylim(0, max_val * 1.05)

# Hexbin density plot
hb = axes[1].hexbin(y_valid.iloc[sample_idx], y_pred[sample_idx], gridsize=40,
                     cmap="YlOrRd", mincnt=1)
axes[1].plot([0, max_val], [0, max_val], "k--", linewidth=2, alpha=0.5)
axes[1].set_title("Prediction Density", fontsize=14, fontweight="bold")
axes[1].set_xlabel("Actual Price ($)")
axes[1].set_ylabel("Predicted Price ($)")
plt.colorbar(hb, ax=axes[1], label="Count")

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "10_predicted_vs_actual.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   ✅ Saved: 10_predicted_vs_actual.png")

# ============================================================
# Plot 2: Residual Analysis
# ============================================================
residuals = y_valid - y_pred
pct_errors = (residuals / y_valid * 100)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Residuals vs predicted
axes[0, 0].scatter(y_pred[sample_idx], residuals.iloc[sample_idx], alpha=0.3, s=10,
                    color="#55A868", edgecolors="none")
axes[0, 0].axhline(y=0, color="red", linestyle="--", linewidth=2)
axes[0, 0].set_title("Residuals vs Predicted Price", fontsize=13, fontweight="bold")
axes[0, 0].set_xlabel("Predicted Price ($)")
axes[0, 0].set_ylabel("Residual ($)")

# Residual distribution
axes[0, 1].hist(residuals, bins=80, color="#DD8452", edgecolor="white", alpha=0.85)
axes[0, 1].axvline(x=0, color="red", linestyle="--", linewidth=2)
axes[0, 1].set_title("Residual Distribution", fontsize=13, fontweight="bold")
axes[0, 1].set_xlabel("Residual ($)")
axes[0, 1].set_ylabel("Frequency")

# Percentage error distribution
pct_clipped = pct_errors.clip(-100, 100)
axes[1, 0].hist(pct_clipped, bins=80, color="#C44E52", edgecolor="white", alpha=0.85)
axes[1, 0].axvline(x=0, color="red", linestyle="--", linewidth=2)
axes[1, 0].set_title("Percentage Error Distribution", fontsize=13, fontweight="bold")
axes[1, 0].set_xlabel("Error (%)")
axes[1, 0].set_ylabel("Frequency")

# QQ-plot style: sorted errors
sorted_abs_errors = np.sort(np.abs(pct_errors))
percentiles = np.arange(1, len(sorted_abs_errors) + 1) / len(sorted_abs_errors) * 100
axes[1, 1].plot(percentiles, sorted_abs_errors, color="#4C72B0", linewidth=2)
axes[1, 1].axhline(y=10, color="green", linestyle="--", alpha=0.7, label="10% error")
axes[1, 1].axhline(y=25, color="orange", linestyle="--", alpha=0.7, label="25% error")
axes[1, 1].set_title("Cumulative Error Distribution", fontsize=13, fontweight="bold")
axes[1, 1].set_xlabel("Percentile of Predictions")
axes[1, 1].set_ylabel("Absolute Error (%)")
axes[1, 1].set_ylim(0, 100)
axes[1, 1].legend()

plt.suptitle("Residual Analysis", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "11_residual_analysis.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   ✅ Saved: 11_residual_analysis.png")

# ============================================================
# Plot 3: Error by Equipment Type (from original data)
# ============================================================
valid_df = pd.read_csv(os.path.join(data_dir, "Valid.csv"), low_memory=False)

if "ProductType" in valid_df.columns:
    error_by_type = pd.DataFrame({
        "ProductType": valid_df["ProductType"],
        "Actual": y_valid,
        "Predicted": y_pred,
        "AbsError": np.abs(residuals),
        "PctError": np.abs(pct_errors),
    })
    
    fig, ax = plt.subplots(figsize=(14, 7))
    type_errors = error_by_type.groupby("ProductType")["PctError"].median().sort_values()
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(type_errors)))
    ax.barh(type_errors.index, type_errors.values, color=colors, edgecolor="white")
    ax.set_title("Median Prediction Error by Equipment Type", fontsize=14, fontweight="bold")
    ax.set_xlabel("Median Absolute % Error")
    for i, (idx, val) in enumerate(type_errors.items()):
        ax.text(val + 0.3, i, f"{val:.1f}%", va="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "12_error_by_equipment.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("   ✅ Saved: 12_error_by_equipment.png")

# ============================================================
# Sample Predictions
# ============================================================
print(f"\n{'='*60}")
print("  🔮 SAMPLE PREDICTIONS")
print(f"{'='*60}")

samples = [
    {
        "name": "New Caterpillar Excavator",
        "saledate": "06/15/2022",
        "YearMade": 2020,
        "MachineHoursCurrentMeter": 1200,
        "ProductType": "Hydraulic Excavator",
        "Manufacturer": "Caterpillar",
        "ModelSize": "Large",
        "state": "Texas",
        "Enclosure": "EROPS w AC",
        "DriveSystem": "Four Wheel Drive",
        "UsageBand": "Low",
        "BladeType": None,
        "Ripper": "None or Unspecified",
        "EquipmentAge": 2,
    },
    {
        "name": "Used John Deere Dozer",
        "saledate": "03/10/2022",
        "YearMade": 2010,
        "MachineHoursCurrentMeter": 8500,
        "ProductType": "Crawler Dozer",
        "Manufacturer": "John Deere",
        "ModelSize": "Medium",
        "state": "Ohio",
        "Enclosure": "EROPS",
        "DriveSystem": "Two Wheel Drive",
        "UsageBand": "High",
        "BladeType": "Semi U",
        "Ripper": "Single Shank",
        "EquipmentAge": 12,
    },
    {
        "name": "Old Small Skid Steer",
        "saledate": "09/20/2022",
        "YearMade": 2000,
        "MachineHoursCurrentMeter": 15000,
        "ProductType": "Skid Steer Loader",
        "Manufacturer": "Bobcat",
        "ModelSize": "Small",
        "state": "Florida",
        "Enclosure": "OROPS",
        "DriveSystem": "Four Wheel Drive",
        "UsageBand": "High",
        "BladeType": None,
        "Ripper": None,
        "EquipmentAge": 22,
    },
]

for sample in samples:
    name = sample.pop("name")
    result = predict_single(model, preprocessor, sample)
    print(f"\n  🚜 {name}")
    print(f"     Predicted Price: {result['formatted_price']}")

# ============================================================
# Export model data for web app
# ============================================================
print(f"\n{'='*60}")
print("  📤 EXPORTING FOR WEB APP")
print(f"{'='*60}")

export_model_for_web(
    model, preprocessor,
    output_path=os.path.join(project_dir, "app", "model_data.json")
)

# ============================================================
# Final Summary
# ============================================================
print(f"\n{'='*60}")
print("  📊 FINAL EVALUATION SUMMARY")
print(f"{'='*60}")
print(f"  Model:               {type(model).__name__}")
print(f"  RMSLE:               {metrics['RMSLE']:.4f}")
print(f"  R² Score:            {metrics['R2']:.4f} ({metrics['R2']*100:.1f}%)")
print(f"  MAE:                 ${metrics['MAE']:,.2f}")
print(f"  Median Error:        ${metrics['Median_AE']:,.2f}")
print(f"  Predictions within 10%: {(np.abs(pct_errors) < 10).mean()*100:.1f}%")
print(f"  Predictions within 25%: {(np.abs(pct_errors) < 25).mean()*100:.1f}%")
print(f"\n  Plots saved to:      {plots_dir}/")
print(f"  Model saved to:      {models_dir}/")
print(f"{'='*60}")
print("\n✅ Step 4 complete! The ML pipeline is finished!")
print("   Optional: Open app/index.html for the web prediction interface.")
