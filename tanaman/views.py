"""
Views Aplikasi Django (Arsitektur MVT)
======================================
Menangani 2 menu utama:
1. Rekomendasi Tanaman (/)
2. Evaluasi Model (70:30) (/evaluasi/)
"""

import json

from django.shortcuts import render

from ml_engine.predictor import (
    load_evaluation_report,
    predict_crop,
)
from tanaman.forms import AnalisisLahanForm


def _build_preset_profiles(report: dict) -> dict:
    """Mengambil nilai median aktual dataset Kaggle untuk 3 tombol Preset Profil Lahan."""
    profiles = report.get("commodity_profiles", {})
    preset_keys = {
        "rice": "Profil Lahan Padi",
        "maize": "Profil Lahan Jagung",
        "mungbean": "Profil Lahan Kacang Hijau",
    }
    result = {}
    for key, label in preset_keys.items():
        feats = profiles.get(key, {}).get("features", {})
        if feats:
            result[key] = {
                "label": label,
                "N": round(feats["N"]["median"], 1),
                "P": round(feats["P"]["median"], 1),
                "K": round(feats["K"]["median"], 1),
                "temperature": round(feats["temperature"]["median"], 1),
                "humidity": round(feats["humidity"]["median"], 1),
                "ph": round(feats["ph"]["median"], 1),
                "rainfall": round(feats["rainfall"]["median"], 1),
            }
    return result


def rekomendasi_view(request):
    """Menangani input parameter tanah/iklim, preset, dan inferensi Random Forest."""
    report = load_evaluation_report()
    presets = _build_preset_profiles(report)
    prediction_result = None
    submitted_features = None

    if request.method == "POST":
        form = AnalisisLahanForm(request.POST)
        if form.is_valid():
            cleaned = form.cleaned_data
            features = {
                "N": cleaned["nitrogen"],
                "P": cleaned["fosfor"],
                "K": cleaned["kalium"],
                "temperature": cleaned["suhu"],
                "humidity": cleaned["kelembapan"],
                "ph": cleaned["ph"],
                "curah_hujan": cleaned["curah_hujan"],
                "rainfall": cleaned["curah_hujan"],
            }
            prediction_result = predict_crop(features)
            submitted_features = features
    else:
        form = AnalisisLahanForm()

    top3_labels = [item["label_id"] for item in prediction_result["top3"]] if prediction_result else []
    top3_probs = [item["probability"] for item in prediction_result["top3"]] if prediction_result else []

    context = {
        "active_menu": "rekomendasi",
        "form": form,
        "presets_json": json.dumps(presets),
        "presets": presets,
        "prediction": prediction_result,
        "submitted_features": submitted_features,
        "top3_labels_json": json.dumps(top3_labels),
        "top3_probs_json": json.dumps(top3_probs),
    }
    return render(request, "tanaman/rekomendasi.html", context)


def evaluasi_view(request):
    """Menampilkan metrik evaluasi 70:30, Feature Importance, Confusion Matrix 22x22, dan sampel dataset."""
    report = load_evaluation_report()
    active_tab = request.GET.get("tab", "metrik")
    if active_tab not in {"metrik", "confusion", "dataset"}:
        active_tab = "metrik"

    # Siapkan data matriks 22x22 dengan nilai maksimum untuk pewarnaan intensitas diagonal
    cm_matrix = report["confusion_matrix"]
    cm_max = max((max(row) for row in cm_matrix), default=1)
    cm_rows = []
    for idx, cls_info in enumerate(report["classes"]):
        cells = []
        for col_idx, val in enumerate(cm_matrix[idx]):
            intensity = round(val / cm_max, 2) if cm_max > 0 else 0
            cells.append({
                "val": val,
                "is_diag": idx == col_idx,
                "intensity": intensity,
            })
        cm_rows.append({
            "label_id": cls_info["label_id"],
            "label": cls_info["label"],
            "cells": cells,
        })

    fi_labels = [item["feature"] for item in report["feature_importances"]]
    fi_values = [item["importance"] for item in report["feature_importances"]]

    context = {
        "active_menu": "evaluasi",
        "active_tab": active_tab,
        "report": report,
        "cm_rows": cm_rows,
        "fi_labels_json": json.dumps(fi_labels),
        "fi_values_json": json.dumps(fi_values),
    }
    return render(request, "tanaman/evaluasi.html", context)
