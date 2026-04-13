"""
Smart Agriculture ML System — Model Training
Trains 4 models:
  1. Crop Recommendation     (Random Forest Classifier)
  2. Irrigation Prediction   (Random Forest Classifier)
  3. Disease Risk Detection  (Gradient Boosting Classifier)
  4. Yield Prediction        (Random Forest Regressor)

Run:  python train.py
"""

import os, json, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report,
    mean_squared_error, r2_score,
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH   = "data/smart_agriculture_dataset.csv"
MODELS_DIR  = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Feature columns ──────────────────────────────────────────────────────────
NUM_FEATURES = [
    "temperature_c", "humidity_pct", "rainfall_mm", "soil_ph",
    "nitrogen_kg_ha", "phosphorus_kg_ha", "potassium_kg_ha",
    "soil_moisture_pct", "solar_radiation", "wind_speed_kmh", "field_area_ha",
]


def load_data():
    print(f"[*] Loading dataset from {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"    Shape: {df.shape}")
    return df


def encode_features(df):
    """Encode categorical columns and return feature matrix + encoders."""
    le_soil   = LabelEncoder().fit(df["soil_type"])
    le_season = LabelEncoder().fit(df["season"])
    X = df[NUM_FEATURES].copy()
    X["soil_enc"]   = le_soil.transform(df["soil_type"])
    X["season_enc"] = le_season.transform(df["season"])
    return X, {"soil": le_soil, "season": le_season}


def train_crop_model(df, X):
    print("\n[1] Training Crop Recommendation model...")
    le = LabelEncoder().fit(df["crop"])
    y  = le.transform(df["crop"])
    Xf = X.drop(columns=["soil_enc", "season_enc"])  # use numeric only
    Xtr, Xte, ytr, yte = train_test_split(Xf, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=150, max_depth=20, random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)
    acc = accuracy_score(yte, model.predict(Xte))
    print(f"    Accuracy : {acc:.3f}")
    print(classification_report(yte, model.predict(Xte), target_names=le.classes_, zero_division=0))
    joblib.dump(model, f"{MODELS_DIR}/crop_model.pkl")
    joblib.dump(le,    f"{MODELS_DIR}/crop_encoder.pkl")
    return model, le, acc


def train_irrigation_model(df, X):
    print("\n[2] Training Irrigation Prediction model...")
    y = df["irrigation_needed"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)
    acc = accuracy_score(yte, model.predict(Xte))
    print(f"    Accuracy : {acc:.3f}")
    joblib.dump(model, f"{MODELS_DIR}/irrigation_model.pkl")
    return model, acc


def train_disease_model(df, X):
    print("\n[3] Training Disease Risk Detection model...")
    le = LabelEncoder().fit(df["disease_risk"])
    y  = le.transform(df["disease_risk"])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GradientBoostingClassifier(n_estimators=120, learning_rate=0.1, random_state=42)
    model.fit(Xtr, ytr)
    acc = accuracy_score(yte, model.predict(Xte))
    print(f"    Accuracy : {acc:.3f}")
    print(classification_report(yte, model.predict(Xte), target_names=le.classes_, zero_division=0))
    joblib.dump(model, f"{MODELS_DIR}/disease_model.pkl")
    joblib.dump(le,    f"{MODELS_DIR}/disease_encoder.pkl")
    return model, le, acc


def train_yield_model(df, X):
    print("\n[4] Training Yield Prediction model...")
    y = df["yield_tons_ha"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=150, max_depth=25, random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)
    preds = model.predict(Xte)
    r2   = r2_score(yte, preds)
    rmse = mean_squared_error(yte, preds) ** 0.5
    print(f"    R² Score : {r2:.4f}")
    print(f"    RMSE     : {rmse:.4f} tons/ha")
    joblib.dump(model, f"{MODELS_DIR}/yield_model.pkl")
    return model, r2, rmse


def save_metrics(results: dict):
    with open(f"{MODELS_DIR}/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[✓] Metrics saved to {MODELS_DIR}/metrics.json")


def main():
    df = load_data()
    X, encoders = encode_features(df)
    joblib.dump(encoders, f"{MODELS_DIR}/encoders.pkl")

    _, _, acc1  = train_crop_model(df, X)
    _,     acc2 = train_irrigation_model(df, X)
    _, _, acc3  = train_disease_model(df, X)
    _,  r2, rmse = train_yield_model(df, X)

    metrics = {
        "crop_recommendation_accuracy": round(acc1, 4),
        "irrigation_accuracy":          round(acc2, 4),
        "disease_risk_accuracy":        round(acc3, 4),
        "yield_r2":                     round(r2,   4),
        "yield_rmse_tons_ha":           round(rmse, 4),
    }
    save_metrics(metrics)

    print("\n" + "="*50)
    print("  SMART AGRICULTURE ML — TRAINING COMPLETE")
    print("="*50)
    for k, v in metrics.items():
        print(f"  {k:<40} {v}")
    print("="*50)
    print("  Models saved in:", MODELS_DIR)
    print("  Run 'python predict.py' to make predictions.")


if __name__ == "__main__":
    main()
