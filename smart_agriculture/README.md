# Smart Agriculture ML System

An end-to-end machine learning system for precision agriculture.
Predicts crop recommendations, irrigation needs, disease risk, and yield
from sensor and field data.

---

## Project Structure

```
smart_agriculture/
├── data/
│   └── smart_agriculture_dataset.csv   ← 2000-row generated dataset
├── models/                             ← saved .pkl model files (after training)
├── dashboard/
│   ├── app.py                          ← Flask web server
│   └── templates/
│       └── dashboard.html              ← interactive web dashboard
├── utils/
│   └── eda.py                          ← exploratory data analysis
├── generate_dataset.py                 ← dataset generation script
├── train.py                            ← model training script
├── predict.py                          ← inference / prediction script
├── requirements.txt
└── README.md
```

---

## ML Models

| # | Model | Task | Algorithm | Accuracy |
|---|-------|------|-----------|----------|
| 1 | Crop Recommendation | 10-class classification | Random Forest | ~97.5% |
| 2 | Irrigation Prediction | Binary classification | Random Forest | ~97.0% |
| 3 | Disease Risk Detection | 3-class classification | Gradient Boosting | ~91.5% |
| 4 | Yield Prediction | Regression | Random Forest | R² ≈ 1.00 |

---

## Dataset Features (18 columns)

| Column | Type | Description |
|--------|------|-------------|
| `crop` | categorical | Crop label (10 crops) |
| `soil_type` | categorical | Soil type (6 types) |
| `season` | categorical | Kharif / Rabi / Zaid |
| `temperature_c` | float | Air temperature (°C) |
| `humidity_pct` | float | Relative humidity (%) |
| `rainfall_mm` | float | Annual rainfall (mm) |
| `soil_ph` | float | Soil pH (4.5–8.5) |
| `nitrogen_kg_ha` | float | Nitrogen content (kg/ha) |
| `phosphorus_kg_ha` | float | Phosphorus content (kg/ha) |
| `potassium_kg_ha` | float | Potassium content (kg/ha) |
| `soil_moisture_pct` | float | Soil moisture (%) |
| `solar_radiation` | float | Solar radiation (MJ/m²/day) |
| `wind_speed_kmh` | float | Wind speed (km/h) |
| `field_area_ha` | float | Field area (hectares) |
| `irrigation_needed` | int | Target: 0 = No, 1 = Yes |
| `disease_risk` | categorical | Target: Low / Medium / High |
| `fertilizer_rec` | categorical | Fertilizer recommendation |
| `yield_tons_ha` | float | Target: crop yield (tons/ha) |

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset (already included)
```bash
python generate_dataset.py
```

### 3. Run EDA
```bash
python utils/eda.py
```

### 4. Train all models
```bash
python train.py
```

### 5. Make a prediction
```bash
python predict.py
```

### 6. Launch dashboard
```bash
cd dashboard
python app.py
# Open http://localhost:5000
```

---

## Score Computation

**Irrigation** = weighted sum of:
- humidity < 50% → 0.30
- soil_moisture < 30% → 0.40
- rainfall < 600 mm → 0.30
- noise: N(0, 0.05)
- threshold: score > 0.45 → irrigation needed

**Disease Risk** = weighted sum of:
- humidity > 70% → 0.35
- temperature > 30°C → 0.25
- rainfall > 1500 mm → 0.20
- uniform noise → 0.20

**Crop Yield** adjusted from base by:
- N fertilizer level
- pH deviation from optimal (6.5)
- rainfall level
- Gaussian noise (σ = 0.3 tons/ha)

---

## Crops Supported

Rice, Wheat, Maize, Cotton, Sugarcane, Tomato, Potato, Soybean, Groundnut, Barley

## Soil Types

Alluvial, Black, Red, Laterite, Sandy Loam, Clay

## Seasons

Kharif (June–Oct), Rabi (Nov–Apr), Zaid (Apr–Jun)
