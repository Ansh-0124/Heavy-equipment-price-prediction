"""
Preprocessor Module
===================
Handles all data cleaning, feature engineering, and encoding.
Designed to be reusable for both training and prediction pipelines.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
import os


class EquipmentPreprocessor:
    """
    Preprocessing pipeline for heavy equipment auction data.
    
    This class handles:
    1. Date feature extraction
    2. Missing value imputation
    3. Categorical encoding
    4. Feature selection
    
    Usage:
        preprocessor = EquipmentPreprocessor()
        X_train, y_train = preprocessor.fit_transform(train_df)
        X_valid, y_valid = preprocessor.transform(valid_df)
        preprocessor.save("models/preprocessor.joblib")
    """
    
    # Columns to drop (IDs and redundant features)
    DROP_COLUMNS = ["SalesID", "MachineID"]
    
    # Target column
    TARGET = "SalePrice"
    
    # Categorical columns to encode
    CATEGORICAL_COLUMNS = [
        "ProductType", "Manufacturer", "ModelSize", "state",
        "Enclosure", "DriveSystem", "UsageBand", "BladeType", "Ripper"
    ]
    
    # Numerical columns to impute
    NUMERICAL_COLUMNS = [
        "YearMade", "MachineHoursCurrentMeter", "EquipmentAge"
    ]
    
    def __init__(self):
        self.label_encoders = {}
        self.numerical_medians = {}
        self.is_fitted = False
        self.feature_names = None
    
    def _extract_date_features(self, df):
        """
        Extract useful features from the saledate column.
        
        From a single date, we can derive many useful features:
        - Year, Month, Day → seasonal patterns
        - Day of week → weekday vs weekend effects
        - Quarter → quarterly trends
        """
        df = df.copy()
        
        if not pd.api.types.is_datetime64_any_dtype(df["saledate"]):
            df["saledate"] = pd.to_datetime(df["saledate"], format="%m/%d/%Y")
        
        df["SaleYear"] = df["saledate"].dt.year
        df["SaleMonth"] = df["saledate"].dt.month
        df["SaleDay"] = df["saledate"].dt.day
        df["SaleDayOfWeek"] = df["saledate"].dt.dayofweek  # Monday=0, Sunday=6
        df["SaleQuarter"] = df["saledate"].dt.quarter
        
        # Drop the original date column (models can't use raw dates)
        df = df.drop(columns=["saledate"])
        
        return df
    
    def _handle_missing_values(self, df, fit=False):
        """
        Handle missing values in the dataset.
        
        Strategy:
        - Numerical columns: Fill with median (robust to outliers)
        - Categorical columns: Fill with "Unknown" (preserves information)
        
        Parameters
        ----------
        df : pd.DataFrame
        fit : bool
            If True, compute and store medians from this data.
            If False, use previously stored medians.
        """
        df = df.copy()
        
        # Handle numerical columns
        for col in self.NUMERICAL_COLUMNS:
            if col in df.columns:
                if fit:
                    self.numerical_medians[col] = df[col].median()
                df[col] = df[col].fillna(self.numerical_medians.get(col, 0))
        
        # Handle categorical columns
        for col in self.CATEGORICAL_COLUMNS:
            if col in df.columns:
                df[col] = df[col].fillna("Unknown")
        
        return df
    
    def _encode_categoricals(self, df, fit=False):
        """
        Encode categorical variables as numerical values.
        
        We use Label Encoding (assigning a number to each category).
        This works well with tree-based models (Random Forest, XGBoost).
        
        For example:
            "Caterpillar" → 0
            "John Deere"  → 1
            "Komatsu"     → 2
        """
        df = df.copy()
        
        for col in self.CATEGORICAL_COLUMNS:
            if col not in df.columns:
                continue
                
            # Ensure all values are strings
            df[col] = df[col].astype(str)
            
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le is not None:
                    # Handle unseen categories: assign -1
                    known_classes = set(le.classes_)
                    df[col] = df[col].apply(
                        lambda x: le.transform([x])[0] if x in known_classes else -1
                    )
                    
        return df
    
    def fit_transform(self, df):
        """
        Fit the preprocessor on training data and transform it.
        
        Parameters
        ----------
        df : pd.DataFrame
            Training DataFrame with SalePrice column
            
        Returns
        -------
        tuple : (X, y)
            X: Feature matrix (pd.DataFrame)
            y: Target values (pd.Series)
        """
        print("🔧 Preprocessing training data...")
        
        # 1. Extract target variable
        y = df[self.TARGET].copy()
        
        # 2. Drop ID columns
        df = df.drop(columns=[c for c in self.DROP_COLUMNS if c in df.columns], errors="ignore")
        df = df.drop(columns=[self.TARGET], errors="ignore")
        
        # 3. Extract date features
        df = self._extract_date_features(df)
        
        # 4. Handle missing values (fit=True to learn medians)
        df = self._handle_missing_values(df, fit=True)
        
        # 5. Encode categoricals (fit=True to learn encodings)
        df = self._encode_categoricals(df, fit=True)
        
        self.feature_names = df.columns.tolist()
        self.is_fitted = True
        
        print(f"   ✅ Features created: {len(self.feature_names)}")
        print(f"   ✅ Missing values handled")
        print(f"   ✅ Categorical columns encoded: {len(self.label_encoders)}")
        
        return df, y
    
    def transform(self, df):
        """
        Transform new data using the fitted preprocessor.
        
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame to transform (may or may not have SalePrice)
            
        Returns
        -------
        tuple : (X, y) or just X
            X: Feature matrix
            y: Target values (if SalePrice exists in df)
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor not fitted! Call fit_transform() first.")
        
        print("🔧 Preprocessing data...")
        
        has_target = self.TARGET in df.columns
        y = df[self.TARGET].copy() if has_target else None
        
        df = df.drop(columns=[c for c in self.DROP_COLUMNS if c in df.columns], errors="ignore")
        df = df.drop(columns=[self.TARGET], errors="ignore")
        
        df = self._extract_date_features(df)
        df = self._handle_missing_values(df, fit=False)
        df = self._encode_categoricals(df, fit=False)
        
        # Ensure same columns as training
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_names]
        
        print(f"   ✅ Transformed: {df.shape[0]:,} rows × {df.shape[1]} features")
        
        if has_target:
            return df, y
        return df
    
    def save(self, filepath):
        """Save the fitted preprocessor to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        print(f"💾 Preprocessor saved to {filepath}")
    
    @staticmethod
    def load(filepath):
        """Load a fitted preprocessor from disk."""
        preprocessor = joblib.load(filepath)
        print(f"📂 Preprocessor loaded from {filepath}")
        return preprocessor


if __name__ == "__main__":
    # Quick test
    from data_loader import load_data
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, "data")
    
    train_df, valid_df = load_data(data_dir)
    
    preprocessor = EquipmentPreprocessor()
    X_train, y_train = preprocessor.fit_transform(train_df)
    X_valid, y_valid = preprocessor.transform(valid_df)
    
    print(f"\n📐 Training features shape: {X_train.shape}")
    print(f"📐 Validation features shape: {X_valid.shape}")
    print(f"\nFirst 5 rows of processed training data:")
    print(X_train.head())
