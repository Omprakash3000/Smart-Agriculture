"""
Smart Agriculture ML System — Exploratory Data Analysis
Run: python utils/eda.py
"""

import os
import pandas as pd
import numpy as np

DATA_PATH = "data/smart_agriculture_dataset.csv"


def run_eda():
    df = pd.read_csv(DATA_PATH)

    print("=" * 60)
    print("  SMART AGRICULTURE DATASET — EDA REPORT")
    print("=" * 60)

    print(f"\n[Shape]   {df.shape[0]} rows  ×  {df.shape[1]} columns")

    print("\n[Columns & Types]")
    for col in df.columns:
        print(f"  {col:<25} {str(df[col].dtype):<10} "
              f"  nulls: {df[col].isnull().sum()}")

    print("\n[Numeric Summary]")
    print(df.describe().round(2).to_string())

    print("\n[Crop Distribution]")
    vc = df["crop"].value_counts()
    for crop, count in vc.items():
        bar = "█" * int(count / 10)
        print(f"  {crop:<12} {count:>4}  {bar}")

    print("\n[Disease Risk Distribution]")
    print(df["disease_risk"].value_counts().to_string())

    print("\n[Irrigation Needed]")
    v = df["irrigation_needed"].value_counts()
    print(f"  Needed (1)    : {v.get(1, 0)}")
    print(f"  Not needed (0): {v.get(0, 0)}")

    print("\n[Yield Stats by Crop (tons/ha)]")
    ys = df.groupby("crop")["yield_tons_ha"].agg(["mean", "min", "max"]).round(2)
    print(ys.to_string())

    print("\n[Average NPK by Soil Type]")
    npk = df.groupby("soil_type")[
        ["nitrogen_kg_ha", "phosphorus_kg_ha", "potassium_kg_ha"]
    ].mean().round(1)
    print(npk.to_string())

    print("\n[Disease Risk vs Temperature/Humidity (means)]")
    dr = df.groupby("disease_risk")[["temperature_c", "humidity_pct"]].mean().round(1)
    print(dr.to_string())

    print("\n[Irrigation Needed vs Soil Moisture / Rainfall (means)]")
    irr = df.groupby("irrigation_needed")[
        ["soil_moisture_pct", "rainfall_mm", "humidity_pct"]
    ].mean().round(1)
    print(irr.to_string())

    print("\n[Correlations with yield_tons_ha (top 8)]")
    num_df = df.select_dtypes(include=np.number)
    corr   = num_df.corr()["yield_tons_ha"].drop("yield_tons_ha").abs().sort_values(ascending=False)
    print(corr.head(8).round(3).to_string())

    print("\n" + "=" * 60)


if __name__ == "__main__":
    run_eda()
