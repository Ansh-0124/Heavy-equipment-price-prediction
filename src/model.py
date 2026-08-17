"""
Model Training Module
=====================
Trains, tunes, and evaluates machine learning models for price prediction.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
import joblib
import os
import time

# Try importing xgboost (optional — requires libomp on macOS)
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False
    print("⚠️  XGBoost not available (may need libomp: brew install libomp). Using Random Forest only.")


def rmsle(y_true, y_pred):
    """
    Root Mean Squared Logarithmic Error (RMSLE).
    
    This is the standard evaluation metric for price prediction.
    It penalizes underestimation more than overestimation,
    which makes sense for pricing (better to overestimate than underestimate).
    
    Formula: sqrt(mean((log(y_pred + 1) - log(y_true + 1))^2))
    """
    # Clip predictions to avoid log(negative)
    y_pred = np.clip(y_pred, 0, None)
    return np.sqrt(mean_squared_error(
        np.log1p(y_true),
        np.log1p(y_pred)
    ))


def evaluate_model(model, X, y, name="Model"):
    """
    Evaluate a model and print comprehensive metrics.
    
    Parameters
    ----------
    model : sklearn estimator
        Trained model
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        True target values
    name : str
        Model name for display
        
    Returns
    -------
    dict : Dictionary of evaluation metrics
    """
    y_pred = model.predict(X)
    
    metrics = {
        "RMSLE": rmsle(y, y_pred),
        "MAE": mean_absolute_error(y, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y, y_pred)),
        "R2": r2_score(y, y_pred),
        "Median_AE": np.median(np.abs(y - y_pred)),
    }
    
    print(f"\n{'='*50}")
    print(f"  📊 {name} — Evaluation Results")
    print(f"{'='*50}")
    print(f"  RMSLE:                {metrics['RMSLE']:.4f}")
    print(f"  MAE:         ${metrics['MAE']:>12,.2f}")
    print(f"  RMSE:        ${metrics['RMSE']:>12,.2f}")
    print(f"  Median AE:   ${metrics['Median_AE']:>12,.2f}")
    print(f"  R² Score:             {metrics['R2']:.4f} ({metrics['R2']*100:.1f}%)")
    print(f"{'='*50}")
    
    return metrics


def train_baseline(y_train, X_valid, y_valid):
    """
    Create a baseline model that always predicts the median price.
    This gives us a lower bound to beat.
    """
    median_price = np.median(y_train)
    y_pred = np.full(len(y_valid), median_price)
    
    metrics = {
        "RMSLE": rmsle(y_valid, y_pred),
        "MAE": mean_absolute_error(y_valid, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_valid, y_pred)),
        "R2": r2_score(y_valid, y_pred),
    }
    
    print(f"\n📏 Baseline Model (Median = ${median_price:,.2f})")
    print(f"   RMSLE: {metrics['RMSLE']:.4f}")
    print(f"   MAE:   ${metrics['MAE']:,.2f}")
    print(f"   R²:    {metrics['R2']:.4f}")
    
    return metrics


def train_random_forest(X_train, y_train, X_valid, y_valid, tune=True):
    """
    Train a Random Forest Regressor.
    
    Random Forest works by:
    1. Building many decision trees on random subsets of data
    2. Each tree makes a prediction
    3. Final prediction = average of all trees
    
    This reduces overfitting and handles messy data well.
    
    Parameters
    ----------
    X_train, y_train : Training data
    X_valid, y_valid : Validation data
    tune : bool
        Whether to do hyperparameter tuning (slower but better)
        
    Returns
    -------
    tuple : (model, metrics_dict)
    """
    print("\n🌲 Training Random Forest Regressor...")
    
    if tune:
        print("   🔍 Running hyperparameter search (this may take a few minutes)...")
        
        # Define hyperparameter search space
        param_distributions = {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [10, 15, 20, 25, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", 0.5],
        }
        
        rf = RandomForestRegressor(random_state=42, n_jobs=-1)
        
        search = RandomizedSearchCV(
            rf,
            param_distributions=param_distributions,
            n_iter=20,          # Try 20 random combinations
            cv=3,               # 3-fold cross-validation
            scoring="neg_mean_squared_error",
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )
        
        start = time.time()
        search.fit(X_train, y_train)
        elapsed = time.time() - start
        
        model = search.best_estimator_
        print(f"   ⏱️  Training time: {elapsed:.1f}s")
        print(f"   🏆 Best parameters: {search.best_params_}")
    else:
        # Quick training without tuning
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        )
        
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start
        print(f"   ⏱️  Training time: {elapsed:.1f}s")
    
    # Evaluate
    train_metrics = evaluate_model(model, X_train, y_train, "Random Forest (Train)")
    valid_metrics = evaluate_model(model, X_valid, y_valid, "Random Forest (Validation)")
    
    return model, valid_metrics


def train_xgboost(X_train, y_train, X_valid, y_valid, tune=True):
    """
    Train an XGBoost Regressor.
    
    XGBoost (eXtreme Gradient Boosting) works by:
    1. Building trees sequentially
    2. Each new tree corrects the errors of previous trees
    3. This "boosting" approach often gives better results
    
    Parameters
    ----------
    X_train, y_train : Training data
    X_valid, y_valid : Validation data
    tune : bool
        Whether to do hyperparameter tuning
        
    Returns
    -------
    tuple : (model, metrics_dict)
    """
    if not HAS_XGBOOST:
        print("⚠️  XGBoost not available. Install with: pip install xgboost")
        return None, None
    
    print("\n🚀 Training XGBoost Regressor...")
    
    if tune:
        print("   🔍 Running hyperparameter search...")
        
        param_distributions = {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [3, 5, 7, 10],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "min_child_weight": [1, 3, 5],
        }
        
        xgb = XGBRegressor(
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        
        search = RandomizedSearchCV(
            xgb,
            param_distributions=param_distributions,
            n_iter=20,
            cv=3,
            scoring="neg_mean_squared_error",
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )
        
        start = time.time()
        search.fit(X_train, y_train)
        elapsed = time.time() - start
        
        model = search.best_estimator_
        print(f"   ⏱️  Training time: {elapsed:.1f}s")
        print(f"   🏆 Best parameters: {search.best_params_}")
    else:
        model = XGBRegressor(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start
        print(f"   ⏱️  Training time: {elapsed:.1f}s")
    
    # Evaluate
    train_metrics = evaluate_model(model, X_train, y_train, "XGBoost (Train)")
    valid_metrics = evaluate_model(model, X_valid, y_valid, "XGBoost (Validation)")
    
    return model, valid_metrics


def get_feature_importance(model, feature_names, top_n=20):
    """
    Extract and display feature importances from a trained model.
    
    Parameters
    ----------
    model : sklearn estimator
        Trained model with feature_importances_ attribute
    feature_names : list
        List of feature names
    top_n : int
        Number of top features to display
        
    Returns
    -------
    pd.DataFrame : Feature importances sorted by importance
    """
    importances = model.feature_importances_
    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values("Importance", ascending=False)
    
    print(f"\n🏆 Top {top_n} Feature Importances:")
    print("-" * 45)
    for i, (_, row) in enumerate(fi_df.head(top_n).iterrows()):
        bar = "█" * int(row["Importance"] * 100)
        print(f"  {i+1:2d}. {row['Feature']:30s} {row['Importance']:.4f} {bar}")
    
    return fi_df


def save_model(model, filepath):
    """Save a trained model to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"💾 Model saved to {filepath}")


def load_model(filepath):
    """Load a trained model from disk."""
    model = joblib.load(filepath)
    print(f"📂 Model loaded from {filepath}")
    return model
