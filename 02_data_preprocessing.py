"""
Step 2: Data Preprocessing & Feature Engineering
=================================================
This script demonstrates the preprocessing pipeline:
- Handling missing values
- Extracting date features
- Encoding categorical variables
- Preparing data for model training

Run: python 02_data_preprocessing.py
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

from src.data_loader import load_data
from src.preprocessor import EquipmentPreprocessor

# ============================================================
print("=" * 60)
print("  STEP 2: DATA PREPROCESSING & FEATURE ENGINEERING")
print("=" * 60)

project_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(project_dir, "data")
models_dir = os.path.join(project_dir, "models")
plots_dir = os.path.join(project_dir, "plots")

# Load raw data
train_df, valid_df = load_data(data_dir)

# ============================================================
# Show raw data state
# ============================================================
print(f"\n📋 RAW DATA — Before Preprocessing:")
print(f"   Training set shape: {train_df.shape}")
print(f"   Validation set shape: {valid_df.shape}")

print(f"\n   Missing values in training set:")
missing = train_df.isnull().sum()
for col, count in missing[missing > 0].items():
    print(f"      {col}: {count:,} ({count/len(train_df)*100:.1f}%)")

print(f"\n   Data types:")
for dtype, count in train_df.dtypes.value_counts().items():
    print(f"      {dtype}: {count} columns")

# ============================================================
# Apply Preprocessing Pipeline
# ============================================================
print(f"\n{'='*60}")
print("  🔧 APPLYING PREPROCESSING PIPELINE")
print(f"{'='*60}")

preprocessor = EquipmentPreprocessor()

# fit_transform on training data (learns medians, encodings)
X_train, y_train = preprocessor.fit_transform(train_df)

# transform on validation data (uses learned values)
X_valid, y_valid = preprocessor.transform(valid_df)

# ============================================================
# Show processed data state
# ============================================================
print(f"\n📋 PROCESSED DATA — After Preprocessing:")
print(f"   Training features: {X_train.shape}")
print(f"   Validation features: {X_valid.shape}")
print(f"   Missing values remaining: {X_train.isnull().sum().sum()}")

print(f"\n   Feature names ({len(preprocessor.feature_names)}):")
for i, name in enumerate(preprocessor.feature_names):
    dtype = X_train[name].dtype
    print(f"      {i+1:2d}. {name:35s} ({dtype})")

print(f"\n   Categorical encodings:")
for col, le in preprocessor.label_encoders.items():
    print(f"      {col}: {len(le.classes_)} categories → {list(le.classes_[:5])}{'...' if len(le.classes_) > 5 else ''}")

print(f"\n   Numerical medians used for imputation:")
for col, median in preprocessor.numerical_medians.items():
    print(f"      {col}: {median:,.2f}")

# ============================================================
# Visualize processed features
# ============================================================
print(f"\n📈 Creating preprocessing visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Target variable distribution (before/after log)
axes[0, 0].hist(y_train, bins=60, color="#4C72B0", edgecolor="white", alpha=0.85)
axes[0, 0].set_title("Target: Sale Price Distribution", fontweight="bold")
axes[0, 0].set_xlabel("Sale Price ($)")

axes[0, 1].hist(np.log1p(y_train), bins=60, color="#55A868", edgecolor="white", alpha=0.85)
axes[0, 1].set_title("Target: Log(Sale Price) Distribution", fontweight="bold")
axes[0, 1].set_xlabel("Log(Sale Price + 1)")

# 2. Feature distributions (sample)
axes[1, 0].hist(X_train["EquipmentAge"], bins=40, color="#DD8452", edgecolor="white", alpha=0.85)
axes[1, 0].set_title("Feature: Equipment Age", fontweight="bold")
axes[1, 0].set_xlabel("Age (years)")

if "MachineHoursCurrentMeter" in X_train.columns:
    axes[1, 1].hist(X_train["MachineHoursCurrentMeter"], bins=50, 
                     color="#C44E52", edgecolor="white", alpha=0.85)
    axes[1, 1].set_title("Feature: Machine Hours", fontweight="bold")
    axes[1, 1].set_xlabel("Hours")

plt.suptitle("Preprocessed Data Distributions", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "08_preprocessed_distributions.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   ✅ Saved: 08_preprocessed_distributions.png")

# ============================================================
# Save preprocessor
# ============================================================
preprocessor.save(os.path.join(models_dir, "preprocessor.joblib"))

# Also save processed data for quick loading in next step
processed_dir = os.path.join(data_dir, "processed")
os.makedirs(processed_dir, exist_ok=True)

X_train.to_csv(os.path.join(processed_dir, "X_train.csv"), index=False)
y_train.to_csv(os.path.join(processed_dir, "y_train.csv"), index=False)
X_valid.to_csv(os.path.join(processed_dir, "X_valid.csv"), index=False)
y_valid.to_csv(os.path.join(processed_dir, "y_valid.csv"), index=False)

print(f"\n💾 Processed data saved to {processed_dir}/")

# ============================================================
# Sample of processed data
# ============================================================
print(f"\n📊 Sample of processed training data (first 5 rows):")
print(X_train.head().to_string())

print(f"\n{'='*60}")
print("✅ Step 2 complete! Next: run 03_model_training.py")
print(f"{'='*60}")
