"""
Skrip Pelatihan dan Evaluasi Model Random Forest (Mandiri)
=========================================================
Sumber Dataset:
- Kaggle Crop Recommendation Dataset
  https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
  (2.200 sampel, 7 fitur agroklimat: N, P, K, temperature, humidity, ph, rainfall, 22 kelas tanaman)

Tugas skrip:
1. Membaca dataset dan membagi data 70% latih : 30% uji (stratified).
2. Melatih model RandomForestClassifier (scikit-learn).
3. Menghitung metrik evaluasi lengkap (Accuracy, Precision, Recall, F1-Score Macro & Weighted),
   Feature Importance, Confusion Matrix 22x22, serta nilai TP, TN, FP, FN per kelas.
4. Menghitung profil statistik (kuartil & median) setiap komoditas untuk kebutuhan preset UI.
5. Menyimpan artefak model (.joblib) dan laporan evaluasi + statistik (.json).
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

# Daftar fitur agroklimat yang digunakan sebagai input model
FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Pemetaan nama kelas bahasa Inggris ke Bahasa Indonesia
CROP_LABELS_ID = {
    "apple": "Apel",
    "banana": "Pisang",
    "blackgram": "Kacang Urad",
    "chickpea": "Kacang Arab",
    "coconut": "Kelapa",
    "coffee": "Kopi",
    "cotton": "Kapas",
    "grapes": "Anggur",
    "jute": "Rami / Goni",
    "kidneybeans": "Kacang Merah",
    "lentil": "Kacang Lentil",
    "maize": "Jagung",
    "mango": "Mangga",
    "mothbeans": "Kacang Ngengat",
    "mungbean": "Kacang Hijau",
    "muskmelon": "Melon",
    "orange": "Jeruk",
    "papaya": "Pepaya",
    "pigeonpeas": "Kacang Gude",
    "pomegranate": "Delima",
    "rice": "Padi",
    "watermelon": "Semangka",
}

# Jalur direktori proyek dan artefak
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "Crop_recommendation.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "rf_crop_model.joblib"
REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"


def compute_commodity_profiles(df: pd.DataFrame) -> dict:
    """Menghitung statistik median dan kuartil (Q25, Q50, Q75, min, max) tiap komoditas."""
    profiles = {}
    for label, group in df.groupby("label"):
        stats = {}
        for col in FEATURE_COLUMNS:
            stats[col] = {
                "min": round(float(group[col].min()), 2),
                "q25": round(float(group[col].quantile(0.25)), 2),
                "median": round(float(group[col].median()), 2),
                "q75": round(float(group[col].quantile(0.75)), 2),
                "max": round(float(group[col].max()), 2),
            }
        profiles[label] = {
            "label_id": CROP_LABELS_ID.get(label, label.title()),
            "count": int(len(group)),
            "features": stats,
        }
    return profiles


def compute_parameter_quartiles(df: pd.DataFrame) -> dict:
    """Menghitung kuartil global parameter tanah dan iklim sebagai acuan kategori UI."""
    quartiles = {}
    for col in FEATURE_COLUMNS:
        quartiles[col] = {
            "min": round(float(df[col].min()), 2),
            "q25": round(float(df[col].quantile(0.25)), 2),
            "median": round(float(df[col].median()), 2),
            "q75": round(float(df[col].quantile(0.75)), 2),
            "max": round(float(df[col].max()), 2),
        }
    return quartiles


def extract_clean_samples(df: pd.DataFrame, n_samples: int = 15) -> list:
    """Mengambil 15 baris sampel representatif lintas komoditas untuk ditampilkan di halaman evaluasi."""
    # Ambil 1 baris dari 15 komoditas berbeda agar bervariasi dan informatif
    sampled = df.groupby("label", group_keys=False).first().reset_index().head(n_samples)
    records = []
    for _, row in sampled.iterrows():
        records.append({
            "N": int(row["N"]),
            "P": int(row["P"]),
            "K": int(row["K"]),
            "temperature": round(float(row["temperature"]), 2),
            "humidity": round(float(row["humidity"]), 2),
            "ph": round(float(row["ph"]), 2),
            "rainfall": round(float(row["rainfall"]), 2),
            "label": row["label"],
            "label_id": CROP_LABELS_ID.get(row["label"], row["label"].title()),
        })
    return records


def train_and_evaluate() -> None:
    """Menjalankan pipeline pelatihan Random Forest 70:30 dan menyimpan artefak."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Muat dataset primer
    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["label"]

    # 2. Pembagian data 70% latih : 30% uji secara stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # 3. Pelatihan model Random Forest Classifier
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # 4. Evaluasi pada data uji 30%
    y_pred = model.predict(X_test)
    classes = list(model.classes_)

    accuracy = float(accuracy_score(y_test, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    # Laporan klasifikasi per kelas
    cls_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    total_samples_test = int(cm.sum())

    per_class_metrics = []
    for idx, cls_name in enumerate(classes):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = int(total_samples_test - (tp + fp + fn))
        metrics_row = cls_report.get(cls_name, {})
        per_class_metrics.append({
            "label": cls_name,
            "label_id": CROP_LABELS_ID.get(cls_name, cls_name.title()),
            "precision": round(float(metrics_row.get("precision", 0.0)) * 100, 2),
            "recall": round(float(metrics_row.get("recall", 0.0)) * 100, 2),
            "f1_score": round(float(metrics_row.get("f1-score", 0.0)) * 100, 2),
            "support": int(metrics_row.get("support", 0)),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        })

    # Feature importance terurut menurun
    feature_importances = sorted(
        [
            {"feature": feat, "importance": round(float(imp) * 100, 2)}
            for feat, imp in zip(FEATURE_COLUMNS, model.feature_importances_)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    # 5. Profil statistik untuk preset dan acuan UI
    commodity_profiles = compute_commodity_profiles(df)
    parameter_quartiles = compute_parameter_quartiles(df)
    sample_rows = extract_clean_samples(df, n_samples=15)

    # 6. Simpan model dan laporan JSON
    joblib.dump(model, MODEL_PATH)

    report_payload = {
        "dataset_info": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "num_features": len(FEATURE_COLUMNS),
            "num_classes": len(classes),
            "split_ratio": "70:30",
        },
        "summary_metrics": {
            "accuracy": round(accuracy * 100, 2),
            "precision_macro": round(float(prec_macro) * 100, 2),
            "precision_weighted": round(float(prec_weighted) * 100, 2),
            "recall_macro": round(float(rec_macro) * 100, 2),
            "recall_weighted": round(float(rec_weighted) * 100, 2),
            "f1_macro": round(float(f1_macro) * 100, 2),
            "f1_weighted": round(float(f1_weighted) * 100, 2),
        },
        "feature_importances": feature_importances,
        "classes": [
            {"label": c, "label_id": CROP_LABELS_ID.get(c, c.title())} for c in classes
        ],
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": per_class_metrics,
        "commodity_profiles": commodity_profiles,
        "parameter_quartiles": parameter_quartiles,
        "sample_rows": sample_rows,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, ensure_ascii=False, indent=2)

    print(f"Model tersimpan di: {MODEL_PATH}")
    print(f"Laporan evaluasi tersimpan di: {REPORT_PATH}")
    print(f"Akurasi Uji (70:30): {report_payload['summary_metrics']['accuracy']}%")


if __name__ == "__main__":
    train_and_evaluate()
