"""
Generate Synthetic Heavy Equipment Auction Dataset
===================================================
Creates a realistic dataset mimicking the Blue Book for Bulldozers Kaggle dataset.
The data simulates heavy equipment auctions with realistic price distributions.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

# ============================================================
# Configuration
# ============================================================
N_RECORDS = 50_000  # Number of auction records to generate

# Equipment categories with realistic base prices
EQUIPMENT = {
    "Backhoe Loader": {"base_price": 45_000, "std": 12_000},
    "Hydraulic Excavator": {"base_price": 85_000, "std": 25_000},
    "Crawler Dozer": {"base_price": 95_000, "std": 30_000},
    "Wheel Loader": {"base_price": 70_000, "std": 20_000},
    "Motor Grader": {"base_price": 110_000, "std": 35_000},
    "Skid Steer Loader": {"base_price": 28_000, "std": 8_000},
    "Mini Excavator": {"base_price": 35_000, "std": 10_000},
    "Articulated Dump Truck": {"base_price": 150_000, "std": 45_000},
    "Telescopic Handler": {"base_price": 55_000, "std": 15_000},
    "Compact Track Loader": {"base_price": 42_000, "std": 12_000},
}

MANUFACTURERS = {
    "Caterpillar": 0.28,
    "John Deere": 0.20,
    "Komatsu": 0.15,
    "Volvo": 0.10,
    "Case": 0.08,
    "Hitachi": 0.06,
    "Kubota": 0.05,
    "Liebherr": 0.03,
    "JCB": 0.03,
    "Bobcat": 0.02,
}

STATES = [
    "Alabama", "Arizona", "California", "Colorado", "Florida",
    "Georgia", "Idaho", "Illinois", "Indiana", "Iowa",
    "Kansas", "Maryland", "Michigan", "Minnesota", "Mississippi",
    "Missouri", "Montana", "Nebraska", "New Jersey", "New York",
    "North Carolina", "Ohio", "Oregon", "Pennsylvania", "South Carolina",
    "Tennessee", "Texas", "Utah", "Virginia", "Washington",
    "Wisconsin", "Wyoming",
]

ENCLOSURE_TYPES = ["EROPS", "OROPS", "EROPS w AC", "NO ROPS", None]
DRIVE_SYSTEMS = ["Two Wheel Drive", "Four Wheel Drive", "No", None]
USAGE_BANDS = ["Low", "Medium", "High", None]
BLADE_TYPES = ["PAT", "Semi U", "Straight", "VPAT", None]
RIPPER_TYPES = ["Single Shank", "Multi Shank", "Yes", "None or Unspecified", None]


def generate_dataset():
    """Generate a realistic synthetic heavy equipment auction dataset."""
    print("🚜 Generating synthetic heavy equipment dataset...")
    print(f"   Records: {N_RECORDS:,}")

    records = []
    
    # Generate sale dates from 2000 to 2023
    start_date = datetime(2000, 1, 1)
    end_date = datetime(2023, 12, 31)
    days_range = (end_date - start_date).days

    for i in range(N_RECORDS):
        # ----- Equipment type -----
        equip_type = np.random.choice(list(EQUIPMENT.keys()))
        equip_info = EQUIPMENT[equip_type]
        
        # ----- Manufacturer (weighted) -----
        manufacturer = np.random.choice(
            list(MANUFACTURERS.keys()),
            p=list(MANUFACTURERS.values())
        )
        
        # ----- Year made (1970-2023, skewed toward newer) -----
        year_made = int(np.clip(
            np.random.normal(2005, 10),
            1970, 2023
        ))
        
        # ----- Sale date -----
        sale_date = start_date + timedelta(days=np.random.randint(0, days_range))
        sale_year = sale_date.year
        
        # Equipment can't be sold before it was made
        if sale_year < year_made:
            year_made = sale_year - np.random.randint(0, 5)
            year_made = max(year_made, 1970)
        
        equipment_age = sale_year - year_made
        
        # ----- Usage hours -----
        # Roughly 500-1500 hours/year of usage
        avg_hours_per_year = np.random.uniform(400, 1200)
        machine_hours = max(0, int(avg_hours_per_year * equipment_age + np.random.normal(0, 500)))
        # Some records have missing hours (~30%)
        if np.random.random() < 0.30:
            machine_hours = np.nan
        
        # ----- State -----
        state = np.random.choice(STATES)
        
        # ----- Configuration -----
        enclosure = np.random.choice(ENCLOSURE_TYPES, p=[0.35, 0.25, 0.20, 0.05, 0.15])
        drive_system = np.random.choice(DRIVE_SYSTEMS, p=[0.30, 0.40, 0.10, 0.20])
        usage_band = np.random.choice(USAGE_BANDS, p=[0.25, 0.35, 0.20, 0.20])
        blade_type = np.random.choice(BLADE_TYPES, p=[0.20, 0.15, 0.20, 0.15, 0.30])
        ripper = np.random.choice(RIPPER_TYPES, p=[0.15, 0.10, 0.15, 0.30, 0.30])

        # ----- Model size (affects price) -----
        model_size = np.random.choice(["Small", "Medium", "Large", "Extra Large"],
                                      p=[0.20, 0.35, 0.30, 0.15])
        size_multiplier = {"Small": 0.6, "Medium": 1.0, "Large": 1.5, "Extra Large": 2.2}[model_size]

        # ====================================
        # PRICE CALCULATION (realistic formula)
        # ====================================
        base = equip_info["base_price"] * size_multiplier
        
        # Age depreciation: ~5-8% per year, diminishing
        depreciation_rate = np.random.uniform(0.05, 0.08)
        age_factor = max(0.15, (1 - depreciation_rate) ** equipment_age)
        
        # Manufacturer premium
        mfr_premium = {
            "Caterpillar": 1.15, "John Deere": 1.10, "Komatsu": 1.05,
            "Volvo": 1.08, "Case": 0.95, "Hitachi": 1.02,
            "Kubota": 0.90, "Liebherr": 1.20, "JCB": 0.92, "Bobcat": 0.88,
        }[manufacturer]
        
        # Enclosure affects price
        enclosure_factor = {
            "EROPS": 1.05, "OROPS": 0.95, "EROPS w AC": 1.12,
            "NO ROPS": 0.85, None: 1.0
        }[enclosure]
        
        # Drive system
        drive_factor = {
            "Two Wheel Drive": 0.90, "Four Wheel Drive": 1.10,
            "No": 0.85, None: 1.0
        }[drive_system]
        
        # Time trend: prices generally increased over time
        year_trend = 1 + (sale_year - 2000) * 0.015
        
        # Calculate final price
        price = (base * age_factor * mfr_premium * enclosure_factor 
                 * drive_factor * year_trend)
        
        # Add random noise
        noise = np.random.normal(1.0, 0.12)
        price = max(1000, price * noise)
        
        # ----- Build record -----
        records.append({
            "SalesID": 1000000 + i,
            "MachineID": np.random.randint(100000, 999999),
            "SalePrice": round(price, 2),
            "saledate": sale_date.strftime("%m/%d/%Y"),
            "YearMade": year_made,
            "MachineHoursCurrentMeter": machine_hours,
            "ProductType": equip_type,
            "Manufacturer": manufacturer,
            "ModelSize": model_size,
            "state": state,
            "Enclosure": enclosure,
            "DriveSystem": drive_system,
            "UsageBand": usage_band,
            "BladeType": blade_type,
            "Ripper": ripper,
            "EquipmentAge": equipment_age,
        })

    df = pd.DataFrame(records)
    
    # ----- Save to CSV -----
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    # Split into train (before 2020) and validation (2020+)
    df["saledate_parsed"] = pd.to_datetime(df["saledate"], format="%m/%d/%Y")
    
    train = df[df["saledate_parsed"] < "2020-01-01"].drop(columns=["saledate_parsed"])
    valid = df[df["saledate_parsed"] >= "2020-01-01"].drop(columns=["saledate_parsed"])
    
    train_path = os.path.join(data_dir, "Train.csv")
    valid_path = os.path.join(data_dir, "Valid.csv")
    
    train.to_csv(train_path, index=False)
    valid.to_csv(valid_path, index=False)
    
    print(f"\n✅ Dataset generated successfully!")
    print(f"   Training set:   {len(train):>6,} records → {train_path}")
    print(f"   Validation set: {len(valid):>6,} records → {valid_path}")
    print(f"\n📊 Price Statistics:")
    print(f"   Mean:   ${df['SalePrice'].mean():>12,.2f}")
    print(f"   Median: ${df['SalePrice'].median():>12,.2f}")
    print(f"   Min:    ${df['SalePrice'].min():>12,.2f}")
    print(f"   Max:    ${df['SalePrice'].max():>12,.2f}")
    print(f"\n📋 Columns ({len(df.columns)}): {', '.join(df.columns.tolist())}")
    
    return df


if __name__ == "__main__":
    generate_dataset()
