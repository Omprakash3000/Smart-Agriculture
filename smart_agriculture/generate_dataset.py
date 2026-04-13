"""
Smart Agriculture ML System — Dataset Generator
Generates a realistic synthetic agricultural dataset with 2000 records.
18 features covering crop, soil, weather, and field parameters.

Run:  python generate_dataset.py
"""

import os
import numpy as np
import pandas as pd

np.random.seed(42)
OUTPUT_PATH = "data/smart_agriculture_dataset.csv"
N = 2000


# ── Crop assignment rule (deterministic by agro-conditions) ──────────────────
def assign_crop(temp: float, rain: float, ph: float,
                nitrogen: float, moisture: float) -> str:
    if rain > 1500 and temp > 25:             return "Rice"
    elif rain < 600 and temp < 28:            return "Wheat"
    elif temp > 30 and nitrogen > 80:         return "Maize"
    elif temp > 28 and moisture < 35:         return "Cotton"
    elif rain > 1200 and ph < 7.0:            return "Sugarcane"
    elif temp > 20 and ph > 6.0 and nitrogen > 60: return "Tomato"
    elif temp < 25 and moisture > 50:         return "Potato"
    elif rain > 700 and nitrogen < 60:        return "Soybean"
    elif temp > 25 and rain < 800:            return "Groundnut"
    else:                                     return "Barley"


def fertilizer_recommendation(n: float, p: float, k: float) -> str:
    recs = []
    if n < 40: recs.append("Urea")
    if p < 20: recs.append("DAP")
    if k < 20: recs.append("MOP")
    return ", ".join(recs) if recs else "Balanced NPK"


def generate() -> pd.DataFrame:
    # ── Continuous sensor / field features ───────────────────────────────────
    temperature   = np.round(np.random.uniform(15, 45, N), 1)
    humidity      = np.round(np.random.uniform(30, 95, N), 1)
    rainfall_mm   = np.round(np.random.uniform(200, 2500, N), 1)
    soil_ph       = np.round(np.random.uniform(4.5, 8.5, N), 2)
    nitrogen_kg   = np.round(np.random.uniform(10, 140, N), 1)
    phosphorus_kg = np.round(np.random.uniform(5, 80, N), 1)
    potassium_kg  = np.round(np.random.uniform(5, 80, N), 1)
    soil_moisture = np.round(np.random.uniform(10, 80, N), 1)
    solar_rad     = np.round(np.random.uniform(10, 30, N), 1)   # MJ/m²/day
    wind_speed    = np.round(np.random.uniform(0, 25, N), 1)    # km/h
    field_area    = np.round(np.random.uniform(0.5, 50, N), 2)  # hectares

    # ── Categorical features ──────────────────────────────────────────────────
    soil_types = ["Alluvial", "Black", "Red", "Laterite", "Sandy Loam", "Clay"]
    seasons    = ["Kharif", "Rabi", "Zaid"]
    soil_arr   = np.random.choice(soil_types, N)
    season_arr = np.random.choice(seasons, N)

    # ── Target: Crop (determined by agronomic conditions) ────────────────────
    crop_arr = np.array([
        assign_crop(temperature[i], rainfall_mm[i], soil_ph[i],
                    nitrogen_kg[i], soil_moisture[i])
        for i in range(N)
    ])

    # ── Target: Irrigation needed (binary) ───────────────────────────────────
    irr_score = (
        (humidity < 50).astype(float) * 0.30 +
        (soil_moisture < 30).astype(float) * 0.40 +
        (rainfall_mm < 600).astype(float) * 0.30 +
        np.random.normal(0, 0.05, N)
    )
    irrigation_needed = (irr_score > 0.45).astype(int)

    # ── Target: Crop yield (regression) ──────────────────────────────────────
    BASE_YIELD = {
        "Rice": 4.5, "Wheat": 3.2, "Maize": 5.0, "Cotton": 1.8,
        "Sugarcane": 70.0, "Tomato": 25.0, "Potato": 20.0,
        "Soybean": 2.5, "Groundnut": 2.0, "Barley": 2.8,
    }
    yield_vals = np.array([BASE_YIELD[c] for c in crop_arr], dtype=float)
    yield_vals *= (1 + 0.01 * (nitrogen_kg - 75) / 65)
    yield_vals *= (1 - 0.005 * np.abs(soil_ph - 6.5))
    yield_vals *= (1 + 0.0002 * (rainfall_mm - 1000) / 1300)
    yield_vals += np.random.normal(0, 0.3, N)
    yield_vals  = np.round(np.clip(yield_vals, 0.5, None), 2)

    # ── Target: Disease risk (3-class) ────────────────────────────────────────
    disease_score = (
        (humidity > 70).astype(float) * 0.35 +
        (temperature > 30).astype(float) * 0.25 +
        (rainfall_mm > 1500).astype(float) * 0.20 +
        np.random.uniform(0, 0.20, N)
    )
    disease_risk = pd.cut(
        disease_score,
        bins=[0, 0.25, 0.55, 1.5],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    # ── Fertilizer recommendation ─────────────────────────────────────────────
    fertilizer = [
        fertilizer_recommendation(n, p, k)
        for n, p, k in zip(nitrogen_kg, phosphorus_kg, potassium_kg)
    ]

    # ── Assemble ──────────────────────────────────────────────────────────────
    df = pd.DataFrame({
        "crop":               crop_arr,
        "soil_type":          soil_arr,
        "season":             season_arr,
        "temperature_c":      temperature,
        "humidity_pct":       humidity,
        "rainfall_mm":        rainfall_mm,
        "soil_ph":            soil_ph,
        "nitrogen_kg_ha":     nitrogen_kg,
        "phosphorus_kg_ha":   phosphorus_kg,
        "potassium_kg_ha":    potassium_kg,
        "soil_moisture_pct":  soil_moisture,
        "solar_radiation":    solar_rad,
        "wind_speed_kmh":     wind_speed,
        "field_area_ha":      field_area,
        "irrigation_needed":  irrigation_needed,
        "disease_risk":       disease_risk,
        "fertilizer_rec":     fertilizer,
        "yield_tons_ha":      yield_vals,
    })

    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate()
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"[✓] Dataset saved to {OUTPUT_PATH}")
    print(f"    Rows    : {len(df)}")
    print(f"    Columns : {len(df.columns)}")
    print(f"\nColumn list: {list(df.columns)}")
    print(f"\nCrop distribution:\n{df['crop'].value_counts().to_string()}")
    print(f"\nDisease risk:\n{df['disease_risk'].value_counts().to_string()}")
    print(f"\nIrrigation needed:\n{df['irrigation_needed'].value_counts().to_string()}")
    print(f"\nNumeric summary:\n{df.describe().round(2).to_string()}")
