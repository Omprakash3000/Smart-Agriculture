"""
Smart Agriculture ML System — Web Dashboard
Flask app serving the interactive dashboard.

Run: python dashboard/app.py
Open: http://localhost:5000
"""

import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
from flask import Flask, render_template, jsonify, request

app = Flask(__name__, template_folder="templates", static_folder="static")

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "smart_agriculture_dataset.csv")


def get_stats():
    df = pd.read_csv(DATA_PATH)
    crop_dist    = df["crop"].value_counts().to_dict()
    disease_dist = df["disease_risk"].value_counts().to_dict()
    irr_dist     = df["irrigation_needed"].value_counts().to_dict()
    yield_by_crop = df.groupby("crop")["yield_tons_ha"].mean().round(2).to_dict()
    npk_avg      = df[["nitrogen_kg_ha","phosphorus_kg_ha","potassium_kg_ha"]].mean().round(1).to_dict()
    temp_avg     = round(float(df["temperature_c"].mean()), 1)
    hum_avg      = round(float(df["humidity_pct"].mean()), 1)
    rain_avg     = round(float(df["rainfall_mm"].mean()), 1)
    return {
        "total_records":  len(df),
        "crop_dist":      crop_dist,
        "disease_dist":   disease_dist,
        "irr_dist":       {str(k): v for k, v in irr_dist.items()},
        "yield_by_crop":  yield_by_crop,
        "npk_avg":        npk_avg,
        "temp_avg":       temp_avg,
        "hum_avg":        hum_avg,
        "rain_avg":       rain_avg,
    }


@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/api/stats")
def api_stats():
    return jsonify(get_stats())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.json
    try:
        import joblib, numpy as np
        models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
        crop_model    = joblib.load(f"{models_dir}/crop_model.pkl")
        irr_model     = joblib.load(f"{models_dir}/irrigation_model.pkl")
        disease_model = joblib.load(f"{models_dir}/disease_model.pkl")
        yield_model   = joblib.load(f"{models_dir}/yield_model.pkl")
        crop_enc      = joblib.load(f"{models_dir}/crop_encoder.pkl")
        disease_enc   = joblib.load(f"{models_dir}/disease_encoder.pkl")
        encoders      = joblib.load(f"{models_dir}/encoders.pkl")

        NUM_FEATURES = ["temperature_c","humidity_pct","rainfall_mm","soil_ph",
                        "nitrogen_kg_ha","phosphorus_kg_ha","potassium_kg_ha",
                        "soil_moisture_pct","solar_radiation","wind_speed_kmh","field_area_ha"]
        X_num = np.array([[data.get(f, 0) for f in NUM_FEATURES]])
        soil_enc   = encoders["soil"].transform([data.get("soil_type","Alluvial")])[0]
        season_enc = encoders["season"].transform([data.get("season","Kharif")])[0]
        X_full = np.hstack([X_num, [[soil_enc, season_enc]]])

        crop_proba  = crop_model.predict_proba(X_num)[0]
        crop_name   = crop_enc.inverse_transform([int(np.argmax(crop_proba))])[0]
        irr_needed  = bool(int(np.argmax(irr_model.predict_proba(X_full)[0])))
        dis_proba   = disease_model.predict_proba(X_full)[0]
        dis_risk    = disease_enc.inverse_transform([int(np.argmax(dis_proba))])[0]
        yield_pred  = round(float(yield_model.predict(X_full)[0]), 2)

        return jsonify({
            "crop": crop_name,
            "crop_confidence": round(float(np.max(crop_proba))*100, 1),
            "irrigation": irr_needed,
            "disease_risk": dis_risk,
            "yield": yield_pred,
        })
    except Exception as e:
        return jsonify({"error": str(e), "note": "Run train.py first to generate models"}), 400


if __name__ == "__main__":
    print("[Dashboard] Starting at http://localhost:5000")
    app.run(debug=True, port=5000)
