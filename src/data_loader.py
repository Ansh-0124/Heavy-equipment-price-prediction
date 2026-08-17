"""
Data Loader Module
==================
Handles loading, basic validation, and initial inspection of the dataset.
"""

import pandas as pd
import numpy as np
import os


def load_data(data_dir="data"):
    """
    Load training and validation datasets from CSV files.
    
    Parameters
    ----------
    data_dir : str
        Path to the directory containing Train.csv and Valid.csv
        
    Returns
    -------
    tuple : (train_df, valid_df)
        DataFrames for training and validation sets
    """
    train_path = os.path.join(data_dir, "Train.csv")
    valid_path = os.path.join(data_dir, "Valid.csv")
    
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Training data not found at {train_path}.\n"
            f"Run 'python generate_dataset.py' first to create the dataset."
        )
    
    print("📂 Loading datasets...")
    
    # Load with low_memory=False to avoid dtype warnings on mixed columns
    train_df = pd.read_csv(train_path, low_memory=False)
    valid_df = pd.read_csv(valid_path, low_memory=False)
    
    # Parse sale dates
    train_df["saledate"] = pd.to_datetime(train_df["saledate"], format="%m/%d/%Y")
    valid_df["saledate"] = pd.to_datetime(valid_df["saledate"], format="%m/%d/%Y")
    
    print(f"   ✅ Training set:   {train_df.shape[0]:,} rows × {train_df.shape[1]} columns")
    print(f"   ✅ Validation set: {valid_df.shape[0]:,} rows × {valid_df.shape[1]} columns")
    
    return train_df, valid_df


def inspect_data(df, name="Dataset"):
    """
    Print a comprehensive summary of the dataset.
    
    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to inspect
    name : str
        Name to display in the summary header
    """
    print(f"\n{'='*60}")
    print(f"  📊 {name} Summary")
    print(f"{'='*60}")
    
    print(f"\n📐 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    # Column types
    print(f"\n📋 Column Types:")
    dtype_counts = df.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        print(f"   {dtype}: {count} columns")
    
    # Missing values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(1)
    missing_df = pd.DataFrame({
        "Missing Count": missing,
        "Missing %": missing_pct
    })
    missing_cols = missing_df[missing_df["Missing Count"] > 0].sort_values(
        "Missing Count", ascending=False
    )
    
    if len(missing_cols) > 0:
        print(f"\n⚠️  Columns with Missing Values ({len(missing_cols)}):")
        for col, row in missing_cols.iterrows():
            print(f"   {col:35s} → {int(row['Missing Count']):>6,} ({row['Missing %']:.1f}%)")
    else:
        print(f"\n✅ No missing values!")
    
    # Numerical summary
    print(f"\n📈 Numerical Columns Summary:")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        print(df[num_cols].describe().round(2).to_string())
    
    # Categorical summary
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        print(f"\n📝 Categorical Columns ({len(cat_cols)}):")
        for col in cat_cols:
            n_unique = df[col].nunique()
            top_val = df[col].mode().iloc[0] if not df[col].mode().empty else "N/A"
            print(f"   {col:35s} → {n_unique:>4} unique values (top: '{top_val}')")
    
    return missing_df


if __name__ == "__main__":
    # Quick test
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, "data")
    
    train_df, valid_df = load_data(data_dir)
    inspect_data(train_df, "Training Set")
    inspect_data(valid_df, "Validation Set")
