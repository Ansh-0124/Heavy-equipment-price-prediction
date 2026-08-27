"""
Data preprocessing & feature engineering pipeline.
Handles missing values, encodes categories, parses dates, and saves processed CSVs.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import load_data
from src.preprocessor import EquipmentPreprocessor

project_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(project_dir, "data")
models_dir = os.path.join(project_dir, "models")
plots_dir = os.path.join(project_dir, "plots")

print("[preprocess] loading raw data...")
train_df, valid_df = load_data(data_dir)
print(f"  raw train shape: {train_df.shape}, valid shape: {valid_df.shape}")

print("[preprocess] fitting pipeline...")
preprocessor = EquipmentPreprocessor()
X_train, y_train = preprocessor.fit_transform(train_df)
X_valid, y_valid = preprocessor.transform(valid_df)

print(f"  processed train: {X_train.shape}, valid: {X_valid.shape}")
print(f"  remaining nulls: {X_train.isnull().sum().sum()}")

# save preprocessor model
preprocessor.save(os.path.join(models_dir, "preprocessor.joblib"))

# save processed splits for fast re-training
processed_dir = os.path.join(data_dir, "processed")
os.makedirs(processed_dir, exist_ok=True)

X_train.to_csv(os.path.join(processed_dir, "X_train.csv"), index=False)
y_train.to_csv(os.path.join(processed_dir, "y_train.csv"), index=False)
X_valid.to_csv(os.path.join(processed_dir, "X_valid.csv"), index=False)
y_valid.to_csv(os.path.join(processed_dir, "y_valid.csv"), index=False)

print(f"[preprocess] saved processed datasets to {processed_dir}/")
