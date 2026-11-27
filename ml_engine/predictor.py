"""
Modul Inferensi Random Forest (Predictor)
=========================================
Sumber Dataset:
- Kaggle Crop Recommendation Dataset
  https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
  (2.200 sampel, 7 fitur agroklimat: N, P, K, temperature, humidity, ph, rainfall, 22 kelas tanaman)

Modul ini dipanggil oleh views.py untuk:
1. Memuat model Random Forest tersimpan (.joblib) dan laporan evaluasi (.json).
2. Melakukan prediksi probabilitas Top-3 komoditas dalam Bahasa Indonesia.
3. Memberikan catatan agroklimat curah hujan serta status pH tanah.
"""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from ml_engine.train_evaluate import CROP_LABELS_ID, FEATURE_COLUMNS

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "rf_crop_model.joblib"
REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"


@lru_cache(maxsize=1)
def load_model():
    """Memuat model Random Forest dari artefak .joblib (di-cache di memori)."""
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_evaluation_report() -> dict:
    """Memuat laporan evaluasi 70:30 dan profil statistik dataset dari .json."""
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def classify_rainfall(rainfall: float) -> dict:
    """Memberikan catatan agroklimat curah hujan berdasarkan standar meteorologi umum."""
    if rainfall > 200:
        return {
            "category": "Kategori Curah Hujan Tinggi (Musim Hujan)",
            "level": "warning",
            "advice": (
                "Curah hujan melebihi 200 mm/bulan. Pastikan sistem drainase lahan dan parit "
                "pembuangan air berfungsi baik untuk mencegah genangan berlebih dan pembusukan akar."
            ),
        }
    if rainfall < 100:
        return {
            "category": "Kategori Curah Hujan Rendah (Musim Kemarau)",
            "level": "warning",
            "advice": (
                "Curah hujan berada di bawah 100 mm/bulan. Siapkan jadwal irigasi tambahan atau "
                "mulsa organik untuk menjaga kelembapan tanah tetap optimal bagi pertumbuhan tanaman."
            ),
        }
    return {
        "category": "Kategori Curah Hujan Sedang (Masa Peralihan)",
        "level": "normal",
        "advice": (
            "Curah hujan berada pada rentang seimbang (100-200 mm/bulan). Kondisi ini mendukung "
            "penyerapan hara secara stabil dengan pemantauan drainase berkala."
        ),
    }


def classify_ph(ph: float) -> dict:
    """Mengklasifikasikan tingkat keasaman tanah (pH) untuk indikator status UI."""
    if ph < 6.0:
        return {"label": "Asam (< 6.0)", "status": "danger"}
    if ph <= 7.2:
        return {"label": "Netral (6.0 - 7.2)", "status": "primary"}
    return {"label": "Basa (> 7.2)", "status": "warning"}


def predict_crop(features: dict) -> dict:
    """
    Melakukan inferensi Random Forest untuk 7 parameter tanah & iklim
    serta mengembalikan Top-3 probabilitas, catatan curah hujan, dan status pH.
    """
    model = load_model()
    input_df = pd.DataFrame([{col: float(features[col]) for col in FEATURE_COLUMNS}])

    probabilities = model.predict_proba(input_df)[0]
    classes = list(model.classes_)

    ranked = sorted(
        zip(classes, probabilities),
        key=lambda item: item[1],
        reverse=True,
    )
    top3 = [
        {
            "label": cls_name,
            "label_id": CROP_LABELS_ID.get(cls_name, cls_name.title()),
            "probability": round(float(prob) * 100, 2),
        }
        for cls_name, prob in ranked[:3]
    ]

    top_crop = top3[0]
    confidence = top_crop["probability"]
    if confidence >= 75:
        confidence_level = "Tinggi"
    elif confidence >= 45:
        confidence_level = "Sedang"
    else:
        confidence_level = "Rendah"

    rainfall_note = classify_rainfall(float(features["rainfall"]))
    ph_status = classify_ph(float(features["ph"]))

    return {
        "top_crop": top_crop,
        "confidence_level": confidence_level,
        "top3": top3,
        "rainfall_note": rainfall_note,
        "ph_status": ph_status,
    }
