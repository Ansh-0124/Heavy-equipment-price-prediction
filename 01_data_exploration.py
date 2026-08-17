"""
Step 1: Data Exploration (EDA)
==============================
This script explores the heavy equipment auction dataset to understand:
- What the data looks like
- Distribution of prices
- Key relationships between features and price
- Missing values

Run: python 01_data_exploration.py
"""

import sys
import os

# Add project root to path so we can import from src/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_data, inspect_data

# Set visual style
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("viridis")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["font.size"] = 12

# ============================================================
# Load Data
# ============================================================
print("=" * 60)
print("  STEP 1: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
plots_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(plots_dir, exist_ok=True)

train_df, valid_df = load_data(data_dir)

# Combine for full analysis
df = pd.concat([train_df, valid_df], ignore_index=True)
print(f"\n📊 Total records: {len(df):,}")

# Detailed inspection
inspect_data(train_df, "Training Set")

# ============================================================
# Plot 1: Sale Price Distribution
# ============================================================
print("\n📈 Creating visualizations...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Raw distribution
axes[0].hist(df["SalePrice"], bins=80, color="#4C72B0", edgecolor="white", alpha=0.85)
axes[0].set_title("Distribution of Sale Prices", fontsize=14, fontweight="bold")
axes[0].set_xlabel("Sale Price ($)")
axes[0].set_ylabel("Frequency")
axes[0].axvline(df["SalePrice"].median(), color="red", linestyle="--", label=f"Median: ${df['SalePrice'].median():,.0f}")
axes[0].legend()

# Log-transformed distribution (often more useful for prices)
axes[1].hist(np.log1p(df["SalePrice"]), bins=80, color="#55A868", edgecolor="white", alpha=0.85)
axes[1].set_title("Distribution of Log(Sale Prices)", fontsize=14, fontweight="bold")
axes[1].set_xlabel("Log(Sale Price + 1)")
axes[1].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "01_price_distribution.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   ✅ Saved: 01_price_distribution.png")

# ============================================================
# Plot 2: Price by Equipment Type
# ============================================================
fig, ax = plt.subplots(figsize=(14, 7))
order = df.groupby("ProductType")["SalePrice"].median().sort_values(ascending=True).index
sns.boxplot(data=df, x="SalePrice", y="ProductType", order=order, 
            hue="ProductType", palette="viridis", fliersize=1, ax=ax, legend=False)
ax.set_title("Sale Price by Equipment Type", fontsize=14, fontweight="bold")
ax.set_xlabel("Sale Price ($)")
ax.set_ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "02_price_by_equipment.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   ✅ Saved: 02_price_by_equipment.png")

# ============================================================
# Plot 3: Price by Manufacturer
# ============================================================
fig, ax = plt.subplots(figsize=(14, 7))
order = df.groupby("Manufacturer")["SalePrice"].median().sort_values(ascending=True).index
sns.boxplot(data=df, x="SalePrice", y="Manufacturer", order=order,
            hue="Manufacturer", palette="mako", fliersize=1, ax=ax, legend=False)
ax.set_title("Sale Price by Manufacturer", fontsize=14, fontweight="bold")
ax.set_xlabel("Sale Price ($)")
ax.set_ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "03_price_by_manufacturer.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   ✅ Saved: 03_price_by_manufacturer.png")

# ============================================================
# Plot 4: Price vs Year Made (Age Effect)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Average price by year made
yearly_avg = df.groupby("YearMade")["SalePrice"].agg(["mean", "median", "count"])
yearly_avg = yearly_avg[yearly_avg["count"] >= 10]  # filter sparse years

axes[0].plot(yearly_avg.index, yearly_avg["median"], color="#4C72B0", linewidth=2)
axes[0].fill_between(yearly_avg.index, yearly_avg["median"] * 0.8, yearly_avg["median"] * 1.2,
                      alpha=0.15, color="#4C72B0")
axes[0].set_title("Median Sale Price by Year Made", fontsize=14, fontweight="bold")
axes[0].set_xlabel("Year Manufactured")
axes[0].set_ylabel("Median Sale Price ($)")

# Equipment age vs price
age_avg = df.groupby("EquipmentAge")["SalePrice"].median()
age_avg = age_avg[age_avg.index <= 40]  # filter extreme ages
axes[1].bar(age_avg.index, age_avg.values, color="#DD8452", alpha=0.85, edgecolor="white")
axes[1].set_title("Median Sale Price by Equipment Age", fontsize=14, fontweight="bold")
axes[1].set_xlabel("Equipment Age (years)")
axes[1].set_ylabel("Median Sale Price ($)")

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "04_price_vs_age.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   ✅ Saved: 04_price_vs_age.png")

# ============================================================
# Plot 5: Price Trends Over Time
# ============================================================
fig, ax = plt.subplots(figsize=(14, 6))
monthly = df.set_index("saledate").resample("QE")["SalePrice"].agg(["median", "count"])
monthly = monthly[monthly["count"] >= 20]
ax.plot(monthly.index, monthly["median"], color="#4C72B0", linewidth=2)
ax.fill_between(monthly.index, monthly["median"] * 0.9, monthly["median"] * 1.1,
                alpha=0.15, color="#4C72B0")
ax.set_title("Quarterly Median Sale Price Over Time", fontsize=14, fontweight="bold")
ax.set_xlabel("Sale Date")
ax.set_ylabel("Median Sale Price ($)")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "05_price_over_time.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   ✅ Saved: 05_price_over_time.png")

# ============================================================
# Plot 6: Missing Values Heatmap
# ============================================================
fig, ax = plt.subplots(figsize=(12, 6))
missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
missing_pct = missing_pct[missing_pct > 0]

if len(missing_pct) > 0:
    colors = ["#E74C3C" if v > 20 else "#F39C12" if v > 10 else "#27AE60" for v in missing_pct.values]
    bars = ax.barh(missing_pct.index, missing_pct.values, color=colors, edgecolor="white")
    ax.set_title("Missing Values by Column (%)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Missing %")
    for bar, val in zip(bars, missing_pct.values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=10)
else:
    ax.text(0.5, 0.5, "No missing values! ✅", ha="center", va="center",
            fontsize=18, transform=ax.transAxes)

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "06_missing_values.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   ✅ Saved: 06_missing_values.png")

# ============================================================
# Plot 7: Correlation Matrix (Numerical Features)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 8))
num_cols = df.select_dtypes(include=[np.number]).columns
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, square=True, linewidths=0.5, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "07_correlation_matrix.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   ✅ Saved: 07_correlation_matrix.png")

# ============================================================
# Summary
# ============================================================
print(f"\n{'='*60}")
print("  📊 EDA SUMMARY")
print(f"{'='*60}")
print(f"  Total records:      {len(df):,}")
print(f"  Features:           {len(df.columns)}")
print(f"  Price range:        ${df['SalePrice'].min():,.2f} — ${df['SalePrice'].max():,.2f}")
print(f"  Median price:       ${df['SalePrice'].median():,.2f}")
print(f"  Equipment types:    {df['ProductType'].nunique()}")
print(f"  Manufacturers:      {df['Manufacturer'].nunique()}")
print(f"  Year range:         {df['YearMade'].min()} — {df['YearMade'].max()}")
print(f"  Missing values:     {df.isnull().sum().sum():,} total cells")
print(f"\n  All plots saved to: {plots_dir}/")
print(f"{'='*60}")
print("\n✅ Step 1 complete! Next: run 02_data_preprocessing.py")
