"""
Prediction Module
=================
Load a trained model + preprocessor and make predictions on new data.
"""

import pandas as pd
import numpy as np
import joblib
import os
import json


def load_pipeline(models_dir="models"):
    """
    Load the trained model and preprocessor.
    
    Returns
    -------
    tuple : (model, preprocessor)
    """
    model_path = os.path.join(models_dir, "best_model.joblib")
    prep_path = os.path.join(models_dir, "preprocessor.joblib")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No trained model found at {model_path}")
    if not os.path.exists(prep_path):
        raise FileNotFoundError(f"No preprocessor found at {prep_path}")
    
    model = joblib.load(model_path)
    preprocessor = joblib.load(prep_path)
    
    return model, preprocessor


def predict_single(model, preprocessor, equipment_data):
    """
    Predict the selling price of a single piece of equipment.
    
    Parameters
    ----------
    model : trained sklearn model
    preprocessor : EquipmentPreprocessor
    equipment_data : dict
        Dictionary with equipment features:
        {
            "saledate": "01/15/2023",
            "YearMade": 2015,
            "MachineHoursCurrentMeter": 3500,
            "ProductType": "Hydraulic Excavator",
            "Manufacturer": "Caterpillar",
            "ModelSize": "Large",
            "state": "Texas",
            "Enclosure": "EROPS w AC",
            "DriveSystem": "Four Wheel Drive",
            "UsageBand": "Medium",
            "BladeType": "PAT",
            "Ripper": "Single Shank",
            "EquipmentAge": 8,
        }
    
    Returns
    -------
    dict : Prediction results
    """
    # Create DataFrame from single record
    df = pd.DataFrame([equipment_data])
    
    # Add placeholder IDs
    df["SalesID"] = 0
    df["MachineID"] = 0
    
    # Parse date
    if "saledate" in df.columns:
        df["saledate"] = pd.to_datetime(df["saledate"], format="%m/%d/%Y")
    
    # Preprocess
    X = preprocessor.transform(df)
    
    # Predict
    predicted_price = model.predict(X)[0]
    
    return {
        "predicted_price": round(float(predicted_price), 2),
        "formatted_price": f"${predicted_price:,.2f}",
    }


def predict_batch(model, preprocessor, csv_path):
    """
    Predict selling prices for a batch of equipment from a CSV file.
    
    Parameters
    ----------
    model : trained sklearn model
    preprocessor : EquipmentPreprocessor
    csv_path : str
        Path to CSV file with equipment data
        
    Returns
    -------
    pd.DataFrame : Original data with added 'PredictedPrice' column
    """
    df = pd.read_csv(csv_path, low_memory=False)
    
    # Parse dates
    if "saledate" in df.columns:
        df["saledate"] = pd.to_datetime(df["saledate"], format="%m/%d/%Y")
    
    # Add placeholder IDs if missing
    if "SalesID" not in df.columns:
        df["SalesID"] = range(len(df))
    if "MachineID" not in df.columns:
        df["MachineID"] = range(len(df))
    
    # Preprocess and predict
    X = preprocessor.transform(df)
    predictions = model.predict(X)
    
    df["PredictedPrice"] = predictions.round(2)
    
    print(f"\n✅ Predicted prices for {len(df):,} records")
    print(f"   Mean predicted price: ${predictions.mean():,.2f}")
    print(f"   Min:  ${predictions.min():,.2f}")
    print(f"   Max:  ${predictions.max():,.2f}")
    
    return df


def export_model_for_web(model, preprocessor, output_path="app/model_data.json"):
    """
    Export model metadata and feature info for the web interface.
    
    Since we can't run sklearn in the browser, we export:
    - Feature names and their types
    - Categorical encoding maps
    - Basic model stats for display
    """
    # Get label encoder mappings
    encoding_maps = {}
    for col, le in preprocessor.label_encoders.items():
        encoding_maps[col] = {
            label: int(code) for code, label in enumerate(le.classes_)
        }
    
    # Get feature importances if available
    feature_importance = {}
    if hasattr(model, "feature_importances_"):
        for name, imp in zip(preprocessor.feature_names, model.feature_importances_):
            feature_importance[name] = round(float(imp), 6)
    
    model_data = {
        "feature_names": preprocessor.feature_names,
        "categorical_columns": preprocessor.CATEGORICAL_COLUMNS,
        "encoding_maps": encoding_maps,
        "numerical_medians": {k: float(v) for k, v in preprocessor.numerical_medians.items()},
        "feature_importance": feature_importance,
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(model_data, f, indent=2)
    
    print(f"📤 Model data exported to {output_path}")
    return model_data


if __name__ == "__main__":
    # Demo: predict price for a single piece of equipment
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    models_dir = os.path.join(project_dir, "models")
    
    try:
        model, preprocessor = load_pipeline(models_dir)
        
        # Example prediction
        sample = {
            "saledate": "06/15/2022",
            "YearMade": 2018,
            "MachineHoursCurrentMeter": 2500,
            "ProductType": "Hydraulic Excavator",
            "Manufacturer": "Caterpillar",
            "ModelSize": "Large",
            "state": "Texas",
            "Enclosure": "EROPS w AC",
            "DriveSystem": "Four Wheel Drive",
            "UsageBand": "Medium",
            "BladeType": None,
            "Ripper": "None or Unspecified",
            "EquipmentAge": 4,
        }
        
        result = predict_single(model, preprocessor, sample)
        print(f"\n🚜 Predicted Selling Price: {result['formatted_price']}")
        
    except FileNotFoundError as e:
        print(f"⚠️  {e}")
        print("Run the training pipeline first (03_model_training.py)")
