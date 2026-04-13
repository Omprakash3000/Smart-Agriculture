"""
Smart Agriculture ML System — Prediction Interface
Loads trained models and makes predictions on new field data.

Run:  python predict.py
"""

import json
import joblib
import numpy as np
import pandas as pd

MODELS_DIR = "models"

NUM_FEATURES = [
    "temperature_c", "humidity_pct", "rainfall_mm", "soil_ph",
    "nitrogen_kg_ha", "phosphorus_kg_ha", "potassium_kg_ha",
    "soil_moisture_pct", "solar_radiation", "wind_speed_kmh", "field_area_ha",
]


class SmartAgriculturePredictor:
    """
    Unified predictor that wraps all 4 trained models.

    Usage
    -----
    predictor = SmartAgriculturePredictor()
    result    = predictor.predict(field_data)
    """

    def __init__(self, models_dir: str = MODELS_DIR):
        print("[*] Loading trained models...")
        self.crop_model      = joblib.load(f"{models_dir}/crop_model.pkl")
        self.irr_model       = joblib.load(f"{models_dir}/irrigation_model.pkl")
        self.disease_model   = joblib.load(f"{models_dir}/disease_model.pkl")
        self.yield_model     = joblib.load(f"{models_dir}/yield_model.pkl")
        self.crop_enc        = joblib.load(f"{models_dir}/crop_encoder.pkl")
        self.disease_enc     = joblib.load(f"{models_dir}/disease_encoder.pkl")
        self.encoders        = joblib.load(f"{models_dir}/encoders.pkl")
        print("[✓] All models loaded.\n")

    def predict(self, field_data: dict) -> dict:
        """
        Make all predictions for a single field.

        Parameters
        ----------
        field_data : dict with keys matching NUM_FEATURES
                     plus optionally 'soil_type' and 'season'

        Returns
        -------
        dict with all predictions + confidence + recommendations
        """
        X_num = np.array([[field_data.get(f, 0) for f in NUM_FEATURES]], dtype=float)

        # For models that need all features (numeric only — crop & yield)
        X_crop = X_num  # crop model trained on numeric only

        # Extended feature set (num + encoded categoricals)
        soil_enc   = self.encoders["soil"].transform([field_data.get("soil_type", "Alluvial")])[0]
        season_enc = self.encoders["season"].transform([field_data.get("season", "Kharif")])[0]
        X_full = np.hstack([X_num, [[soil_enc, season_enc]]])

        # ── Predictions ──────────────────────────────────────────────────────
        crop_proba  = self.crop_model.predict_proba(X_crop)[0]
        crop_idx    = int(np.argmax(crop_proba))
        crop_name   = self.crop_enc.inverse_transform([crop_idx])[0]
        crop_conf   = round(float(crop_proba[crop_idx]) * 100, 1)

        irr_proba   = self.irr_model.predict_proba(X_full)[0]
        irr_needed  = bool(int(np.argmax(irr_proba)))
        irr_conf    = round(float(np.max(irr_proba)) * 100, 1)

        dis_proba   = self.disease_model.predict_proba(X_full)[0]
        dis_idx     = int(np.argmax(dis_proba))
        dis_risk    = self.disease_enc.inverse_transform([dis_idx])[0]
        dis_conf    = round(float(dis_proba[dis_idx]) * 100, 1)

        yield_pred  = round(float(self.yield_model.predict(X_full)[0]), 2)

        fert_rec    = self._fertilizer_rec(
            field_data.get("nitrogen_kg_ha", 50),
            field_data.get("phosphorus_kg_ha", 30),
            field_data.get("potassium_kg_ha", 30),
        )

        result = {
            "recommended_crop":    crop_name,
            "crop_confidence_pct": crop_conf,
            "irrigation_needed":   irr_needed,
            "irrigation_confidence_pct": irr_conf,
            "disease_risk":        dis_risk,
            "disease_confidence_pct": dis_conf,
            "predicted_yield_tons_ha": yield_pred,
            "fertilizer_recommendation": fert_rec,
            "advice": self._generate_advice(crop_name, irr_needed, dis_risk, yield_pred),
        }
        return result

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict for an entire DataFrame; returns results DataFrame."""
        records = df.to_dict("records")
        results = [self.predict(r) for r in records]
        return pd.DataFrame(results)

    # ── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _fertilizer_rec(n: float, p: float, k: float) -> str:
        recs = []
        if n < 40:  recs.append("Urea (nitrogen deficiency)")
        if p < 20:  recs.append("DAP (phosphorus deficiency)")
        if k < 20:  recs.append("MOP (potassium deficiency)")
        return "; ".join(recs) if recs else "Balanced NPK — soil nutrients are adequate"

    @staticmethod
    def _generate_advice(crop: str, irrigation: bool, disease: str, yld: float) -> list:
        tips = []
        if irrigation:
            tips.append("Irrigation required — soil moisture or rainfall levels are below optimal.")
        else:
            tips.append("No immediate irrigation needed — moisture levels are adequate.")
        if disease == "High":
            tips.append("HIGH disease risk — apply fungicide/pesticide preventively and monitor daily.")
        elif disease == "Medium":
            tips.append("MEDIUM disease risk — inspect crop weekly for early symptoms.")
        else:
            tips.append("LOW disease risk — standard monitoring schedule is sufficient.")
        tips.append(f"Expected yield for {crop}: {yld} tons/ha. Optimize NPK for higher output.")
        return tips


def print_result(result: dict):
    print("\n" + "="*55)
    print("  SMART AGRICULTURE — PREDICTION RESULTS")
    print("="*55)
    print(f"  Recommended Crop    : {result['recommended_crop']} ({result['crop_confidence_pct']}% confidence)")
    print(f"  Irrigation Needed   : {'YES' if result['irrigation_needed'] else 'NO'} ({result['irrigation_confidence_pct']}%)")
    print(f"  Disease Risk        : {result['disease_risk']} ({result['disease_confidence_pct']}%)")
    print(f"  Predicted Yield     : {result['predicted_yield_tons_ha']} tons/ha")
    print(f"  Fertilizer Rec      : {result['fertilizer_recommendation']}")
    print("\n  Advice:")
    for tip in result["advice"]:
        print(f"    • {tip}")
    print("="*55)


# ── Demo ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    predictor = SmartAgriculturePredictor()

    sample_field = {
        "temperature_c":     28.5,
        "humidity_pct":      72.0,
        "rainfall_mm":       1600.0,
        "soil_ph":           6.8,
        "nitrogen_kg_ha":    95.0,
        "phosphorus_kg_ha":  45.0,
        "potassium_kg_ha":   38.0,
        "soil_moisture_pct": 45.0,
        "solar_radiation":   22.0,
        "wind_speed_kmh":    12.0,
        "field_area_ha":     5.0,
        "soil_type":         "Alluvial",
        "season":            "Kharif",
    }

    print("Input field data:")
    for k, v in sample_field.items():
        print(f"  {k:<25} {v}")

    result = predictor.predict(sample_field)
    print_result(result)
