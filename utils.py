"""
evaluate_model.py

Evaluasi final model terbaik pada data TEST (belum pernah dilihat model
sama sekali), plus visualisasi (confusion matrix, ROC curve) dan analisis
feature importance sederhana (koefisien / feature_importances_).

Untuk interpretasi lebih dalam (SHAP/LIME per-prediksi), lihat
notebooks/03_interpretation.ipynb — memerlukan library `shap` / `lime`
yang sudah dicantumkan di requirements.txt.

Jalankan dari root repo:
    python src/evaluate_model.py
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

MODELS_DIR = "models"
PROCESSED_DIR = "data/processed"
REPORTS_DIR = "reports"


def main():
    print("[1/3] Memuat model & data test ...")
    model = joblib.load(f"{MODELS_DIR}/best_model.pkl")
    vectorizer = joblib.load(f"{MODELS_DIR}/preprocessing.pkl")
    test_df = pd.read_csv(f"{PROCESSED_DIR}/test.csv")
    test_df["ulasan_bersih"] = test_df["ulasan_bersih"].fillna("")

    X_test = vectorizer.transform(test_df["ulasan_bersih"])
    y_test = test_df["label_encoded"]
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("[2/3] Menghitung metrik pada data TEST ...")
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    print(json.dumps(metrics, indent=2))
    print("\n", classification_report(y_test, y_pred, target_names=["negatif", "positif"]))

    with open(f"{REPORTS_DIR}/test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("[3/3] Membuat visualisasi (confusion matrix & ROC curve) ...")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["negatif", "positif"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["negatif", "positif"])
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    ax.set_title("Confusion Matrix (Test Set)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}/confusion_matrix.png", dpi=150)
    plt.close()

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Test Set)"); plt.legend()
    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}/roc_curve.png", dpi=150)
    plt.close()

    print(f"\nGrafik disimpan di '{REPORTS_DIR}/confusion_matrix.png' & 'roc_curve.png'")
    print(f"Metrik test disimpan di '{REPORTS_DIR}/test_metrics.json'")


if __name__ == "__main__":
    main()
