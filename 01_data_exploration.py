"""
Exploratory Data Analysis (EDA) on heavy equipment auction data.
Plots distributions, price vs categorical features, and correlations.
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

from src.data_loader import load_data, inspect_data

plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("viridis")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["font.size"] = 11

data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
plots_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(plots_dir, exist_ok=True)

print("[eda] loading data...")
train_df, valid_df = load_data(data_dir)
df = pd.concat([train_df, valid_df], ignore_index=True)
print(f"[eda] total records: {len(df):,}")

# quick inspection
inspect_data(train_df, "Training Set")

print("[eda] generating plots...")

# 1. Price distribution (raw + log)
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].hist(df["SalePrice"], bins=70, color="#3b82f6", edgecolor="white", alpha=0.8)
axes[0].set_title("Sale Price Distribution", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Sale Price ($)")
axes[0].axvline(df["SalePrice"].median(), color="red", linestyle="--", label=f"Median: ${df['SalePrice'].median():,.0f}")
axes[0].legend()

axes[1].hist(np.log1p(df["SalePrice"]), bins=70, color="#10b981", edgecolor="white", alpha=0.8)
axes[1].set_title("Log(Sale Price) Distribution", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Log(Sale Price + 1)")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "01_price_distribution.png"), dpi=120, bbox_inches="tight")
plt.close()

# 2. Price by equipment type
fig, ax = plt.subplots(figsize=(13, 6))
order = df.groupby("ProductType")["SalePrice"].median().sort_values(ascending=True).index
sns.boxplot(data=df, x="SalePrice", y="ProductType", order=order, 
            hue="ProductType", palette="viridis", fliersize=1, ax=ax, legend=False)
ax.set_title("Price by Equipment Type", fontsize=12, fontweight="bold")
ax.set_xlabel("Sale Price ($)")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "02_price_by_equipment.png"), dpi=120, bbox_inches="tight")
plt.close()

# 3. Price by manufacturer
fig, ax = plt.subplots(figsize=(13, 6))
order = df.groupby("Manufacturer")["SalePrice"].median().sort_values(ascending=True).index
sns.boxplot(data=df, x="SalePrice", y="Manufacturer", order=order,
            hue="Manufacturer", palette="mako", fliersize=1, ax=ax, legend=False)
ax.set_title("Price by Manufacturer", fontsize=12, fontweight="bold")
ax.set_xlabel("Sale Price ($)")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "03_price_by_manufacturer.png"), dpi=120, bbox_inches="tight")
plt.close()

# 4. Year & Age vs Price
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
yearly_avg = df.groupby("YearMade")["SalePrice"].agg(["mean", "median", "count"])
yearly_avg = yearly_avg[yearly_avg["count"] >= 10]
axes[0].plot(yearly_avg.index, yearly_avg["median"], color="#3b82f6", linewidth=2)
axes[0].set_title("Median Price by Year Made", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Year")
axes[0].set_ylabel("Median Price ($)")

age_avg = df.groupby("EquipmentAge")["SalePrice"].median()
age_avg = age_avg[age_avg.index <= 40]
axes[1].bar(age_avg.index, age_avg.values, color="#f59e0b", alpha=0.85, edgecolor="white")
axes[1].set_title("Median Price by Age", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Age (years)")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "04_price_vs_age.png"), dpi=120, bbox_inches="tight")
plt.close()

# 5. Price trends over time
fig, ax = plt.subplots(figsize=(13, 5))
monthly = df.set_index("saledate").resample("QE")["SalePrice"].agg(["median", "count"])
monthly = monthly[monthly["count"] >= 20]
ax.plot(monthly.index, monthly["median"], color="#3b82f6", linewidth=2)
ax.set_title("Quarterly Median Sale Price", fontsize=12, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Median Price ($)")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "05_price_over_time.png"), dpi=120, bbox_inches="tight")
plt.close()

# 6. Correlation matrix
fig, ax = plt.subplots(figsize=(9, 7))
num_cols = df.select_dtypes(include=[np.number]).columns
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, square=True, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlations", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "07_correlation_matrix.png"), dpi=120, bbox_inches="tight")
plt.close()

print(f"[eda] done. plots saved to {plots_dir}/")
